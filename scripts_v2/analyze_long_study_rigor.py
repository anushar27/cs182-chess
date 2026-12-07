"""Rescore saved canonical long-study predictions and estimate paired uncertainty.

This command never loads a neural checkpoint or draws new rollouts. Its R256
scores reuse the *full-test* prompts, swapping only the empirical targets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import digamma, xlogy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_icl_v2.eval.baselines import QueryMaterialBaseline
from chess_icl_v2.variants import TEST_VARIANTS, TRAIN_VARIANTS

SNAPSHOT = Path("data_v2_2026112501/snapshots/snap_v3")
EVAL = Path("runs_v2/long_study/eval")
R256 = SNAPSHOT.parent.parent / "r256_subset"
OUT = Path("results/long-study-rigor")
GROUPS = {
    "familiar_adaptation": tuple(TRAIN_VARIANTS),
    "nine_variant_group": tuple(TEST_VARIANTS),
    "standard_control": ("standard",),
    "nine_variant_group_excluding_antichess_and_knight_army_post_hoc": tuple(
        v for v in TEST_VARIANTS if v not in ("antichess", "knight_army")
    ),
}
CONTROLS = {
    "relevance_advantage": "token_matched_foreign",
    "inverted_outcome_delta": "corrupted_outcomes",
    "shuffled_trajectory_delta": "corrupted_trajectories",
}


def load_json(path):
    with path.open() as file:
        return json.load(file)


def load_split(path, filename):
    for file in sorted(path.glob(f"*/{filename}")):
        with file.open() as stream:
            for line in stream:
                yield json.loads(line)


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index_panel(records, expected_r):
    panel = {}
    for row in records:
        key = row["root_id"]
        counts = np.asarray(row["counts"])
        target = np.asarray(row["y_true"])
        if key in panel or row["R"] != expected_r or row["n_unresolved"] != 0:
            raise ValueError(f"Invalid or duplicated R{expected_r} position {key}")
        if counts.shape != (3,) or np.any(counts < 0) or np.any(counts != np.floor(counts)):
            raise ValueError(f"Invalid W/D/L counts for {key}")
        if counts.sum() != expected_r or not np.array_equal(target, counts / expected_r):
            raise ValueError(f"Inconsistent R{expected_r} W/D/L counts for {key}")
        panel[key] = row
    return panel


def align_panels(test, high, manifest):
    roots = {r for variant in manifest["variants"].values() for r in variant["selected_root_ids"]}
    if set(high) != roots or len(high) != manifest["total_selected_roots"]:
        raise ValueError("R256 rows do not match the R256 manifest")
    if len({r["family_id"] for r in high.values()}) != manifest["total_selected_families"]:
        raise ValueError("R256 family count does not match the R256 manifest")
    for key, row in high.items():
        original = test[key]
        rule_manifest = manifest["variants"][row["variant"]]
        if key not in rule_manifest["selected_root_ids"] or row["family_id"] not in rule_manifest["selected_family_ids"]:
            raise ValueError(f"Unexpected R256 root or family for {key}")
        for field in ("variant", "family_id", "fen", "side_to_move", "rules_version", "policy", "blocked_squares"):
            if original[field] != row[field]:
                raise ValueError(f"R256/R32 mismatch for {key}: {field}")


def entropy_estimates(counts):
    """Return plug-in, Miller–Madow and Grassberger (2003), in nats."""
    total = counts.sum(-1)
    freq = counts / total[:, None]
    plugin = -xlogy(freq, freq).sum(-1)
    mm = plugin + (np.count_nonzero(counts, axis=-1) - 1) / (2 * total)
    n = np.maximum(counts, 1)
    g = digamma(n) + (-1.0) ** n * (digamma((n + 1) / 2) - digamma(n / 2)) / 2
    grassberger = np.log(total) - (freq * g).sum(-1)
    return plugin, mm, grassberger


def soft_nll(probabilities, truth):
    # Match the canonical evaluator's probability floor.
    return -(np.log(np.clip(probabilities, 1e-7, 1.0)) * truth).sum(-1)


@dataclass
class Slot:
    seed: int
    checkpoint: str
    fields: dict[tuple[str, int], np.ndarray]
    inputs: dict[tuple[str, int], str]
    official_r256: dict[int, dict[str, float]]


def load_slots(eval_dir, test, snapshot_hash):
    """Compact each frozen file to draw × root × outcome, checking every row."""
    slots = {}
    root_index = {root: i for i, root in enumerate(test)}
    truth = np.asarray([row["y_true"] for row in test.values()])
    for path in sorted(eval_dir.glob("eval_test_*slot*.json")):
        match = re.fullmatch(r"eval_test_(?:k(?:8|16)_)?slot(\d+)\.json", path.name)
        if match is None:
            continue
        slot_id = int(match.group(1))
        payload = load_json(path)
        metadata = payload["metadata"]
        seed = metadata["model_seed"]
        checkpoint = metadata["selected_checkpoint_sha256"]
        draws = metadata["num_draws"]
        if (
            metadata["snapshot_sha256"] != snapshot_hash
            or metadata["split"] != "test"
            or metadata["inference_mode"] != "canonical_unpadded_batch_size_1"
            or metadata["notation"] != "san"
        ):
            raise ValueError(f"Unexpected evaluation provenance in {path}")
        keys = {("clean", k) for k in metadata["k_values"]}
        keys |= {(c, k) for c in metadata["controls"] for k in metadata["k_values"] if k}
        fields = {key: np.full((draws, len(test), 3), np.nan) for key in keys}
        # Hash pairs by position, not JSON traversal order.
        inputs = {key: np.empty((draws, len(test)), dtype="S64") for key in keys}
        for row in payload["per_root_predictions"]:
            i = root_index[row["root_id"]]
            draw = row["demo_draw"]
            key = (row["condition"], row["k"])
            if (
                not row["feasible"]
                or row["num_demos_dropped"]
                or row["R"] != 32
                or row["model_seed"] != seed
                or row["family_id"] != test[row["root_id"]]["family_id"]
                or row["variant"] != test[row["root_id"]]["variant"]
                or not np.array_equal(row["y_true"], truth[i])
                or not np.isnan(fields[key][draw, i, 0])
            ):
                raise ValueError(f"Invalid or duplicated test prediction in {path}: {row['root_id']}")
            fields[key][draw, i] = row["p_pred"]
            inputs[key][draw, i] = row["input_ids_sha256"].encode("ascii")
        slot = slots.setdefault(slot_id, Slot(seed, checkpoint, {}, {}, {}))
        if (slot.seed, slot.checkpoint) != (seed, checkpoint):
            raise ValueError(f"Checkpoint identity mismatch across files for slot {slot_id}")
        for key, values in fields.items():
            if not np.all(np.isfinite(values)) or np.any(values < 0) or not np.allclose(values.sum(-1), 1):
                raise ValueError(f"Incomplete or invalid prediction matrix in {path}: {key}")
            input_hash = hashlib.sha256(inputs[key].tobytes()).hexdigest()
            if key in slot.fields and (
                input_hash != slot.inputs[key]
                or not np.allclose(slot.fields[key], values, rtol=0, atol=1e-5)
            ):
                raise ValueError(f"Duplicate evaluation drift in {path}: {key}")
            slot.fields[key] = values
            slot.inputs[key] = input_hash
        official = payload["r256_reestimation"]["summary"]["common_cohort"]
        for group in official.values():
            for k, row in group["clean"].items():
                for variant, stat in row["nll"]["per_variant"].items():
                    slot.official_r256.setdefault(int(k), {})[variant] = stat["mean"]
        print(f"Verified {path.name}: {len(payload['per_root_predictions']):,} predictions", flush=True)
    if set(slots) != set(range(10)):
        raise ValueError(f"Expected slots 0–9, found {sorted(slots)}")
    return slots


@dataclass
class Bootstrap:
    """Resample seed/draw IDs jointly across rules, source-game families within rule."""

    by_rule: dict[str, np.ndarray]
    counts: dict[str, np.ndarray]
    members: dict[str, np.ndarray]
    seed_weights: np.ndarray
    draw_weights: np.ndarray

    @classmethod
    def make(cls, rows, n_boot, seed, n_seeds, draws):
        rng = np.random.default_rng(seed)
        rules = np.asarray([row["variant"] for row in rows])
        families = np.asarray([row["family_id"] for row in rows])
        by_rule = {rule: np.flatnonzero(rules == rule) for rule in sorted(set(rules))}
        counts, members = {}, {}
        for rule, ids in by_rule.items():
            unique, index, sizes = np.unique(families[ids], return_inverse=True, return_counts=True)
            n = len(unique)
            sampled = rng.multinomial(n, np.full(n, 1 / n), n_boot)
            counts[rule] = sampled @ sizes
            members[rule] = sampled[:, index]
        return cls(
            by_rule, counts, members,
            rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), n_boot) / n_seeds,
            rng.multinomial(draws, np.full(draws, 1 / draws), n_boot) / draws,
        )

    def stats(self, left, right, *, groups=None):
        delta = left - right
        means_left, means_right, samples, seed_delta = {}, {}, {}, {}
        for rule, ids in self.by_rule.items():
            means_left[rule] = left[..., ids].mean()
            means_right[rule] = right[..., ids].mean()
            values = delta[..., ids]
            seed_delta[rule] = values.mean(axis=(1, 2))
            family_means = (self.members[rule] @ values.reshape(-1, len(ids)).T).reshape(
                -1, *values.shape[:2]
            ) / self.counts[rule][:, None, None]
            samples[rule] = np.einsum(
                "bsd,bs,bd->b", family_means, self.seed_weights, self.draw_weights
            )

        scopes = [("rule", rule, (rule,)) for rule in self.by_rule]
        scopes.extend(("group", name, rules) for name, rules in (GROUPS if groups is None else groups).items())
        for level, name, rules in scopes:
            if not all(rule in means_left for rule in rules):
                continue
            estimate_left = float(np.mean([means_left[rule] for rule in rules]))
            estimate_right = float(np.mean([means_right[rule] for rule in rules]))
            distribution = np.mean([samples[rule] for rule in rules], axis=0)
            low, high = np.quantile(distribution, (0.025, 0.975))
            yield {
                "level": level,
                "scope": name,
                "n_rules": len(rules),
                "n_roots": sum(len(self.by_rule[rule]) for rule in rules),
                "left_nll": estimate_left,
                "right_nll": estimate_right,
                "delta": estimate_left - estimate_right,
                "ci_low": float(low),
                "ci_high": float(high),
                "per_seed_delta": json.dumps(np.mean([seed_delta[rule] for rule in rules], axis=0).tolist()),
            }


def fit_material(snapshot, test, baseline_path):
    def rows():
        for row in load_split(snapshot, "positions_train.jsonl"):
            yield {"query_fen": row["fen"], "side_to_move": row["side_to_move"], "y_true": row["y_true"]}

    model = QueryMaterialBaseline().fit(list(rows()))
    p_pred = model.predict_proba(
        [{"query_fen": row["fen"], "side_to_move": row["side_to_move"]} for row in test.values()]
    )
    nll = soft_nll(p_pred, np.array([row["y_true"] for row in test.values()]))
    official = load_json(baseline_path)["baselines"]["query_material"]["common_cohort"]
    rules = np.array([row["variant"] for row in test.values()])
    for group in official.values():
        for rule, expected in group["clean"]["0"]["nll"]["per_variant"].items():
            if not np.isclose(nll[rules == rule].mean(), expected["mean"], atol=1e-9, rtol=0):
                raise ValueError(f"Material baseline did not reproduce saved {rule} score")
    return p_pred


def run(snapshot, eval_dir, r256_dir, out, n_boot, seed):
    if n_boot < 2:
        raise ValueError("At least two bootstrap replicates are required")
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_json(r256_dir / "r256_subset_manifest_eval.json")
    test = index_panel(load_split(snapshot, "positions_test.jsonl"), expected_r=32)
    high = index_panel(load_split(r256_dir, "positions_test_r256_subset.jsonl"), expected_r=256)
    align_panels(test, high, manifest)
    slots = load_slots(eval_dir, test, manifest["snapshot_sha256"])
    material = fit_material(snapshot, test, eval_dir / "baselines_test.json")

    families = {
        "familiar_qwen_3seeds": (0, 1, 2),
        "familiar_scratch_3seeds": (3, 4, 5),
        **{f"slot{index}": (index,) for index in slots},
    }
    paired, floors = [], []
    root_index = {root: i for i, root in enumerate(test)}
    for label, panel in (("R32_full", test), ("R256_same_prompts", high)):
        rows = list(panel.values())
        indices = np.array([root_index[root] for root in panel])
        truth = np.asarray([row["y_true"] for row in rows])
        counts = np.asarray([row["counts"] for row in rows])
        h_plugin, h_mm, h_grassberger = entropy_estimates(counts)
        material_nll = soft_nll(material[indices], truth)
        n_draws = next(iter(slots[0].fields.values())).shape[0]
        boot = {
            n: Bootstrap.make(rows, n_boot, seed, n, n_draws)
            for n in {len(slot_ids) for slot_ids in families.values()}
        }

        def stats(group, slot_ids, contrast, k, lhs, rhs, left, right, paired_slot=None):
            if left.shape != right.shape:
                raise ValueError("Expected paired contrast with identical seed, draw, root shape")
            for result in boot[len(slot_ids)].stats(left, right):
                paired.append({
                    "panel": label, "model": group, "slots": ";".join(map(str, slot_ids)),
                    "paired_slot": paired_slot,
                    "contrast": contrast, "k": k, "left": lhs, "right": rhs,
                    "n_seeds": len(slot_ids), "n_draws": n_draws,
                    "n_families": len({row["family_id"] for row in rows if row["variant"] in GROUPS.get(result["scope"], (result["scope"],))}),
                    **result,
                })

        for name, slot_ids in sorted(families.items()):
            keys = set.intersection(*(set(slots[i].fields) for i in slot_ids))
            nll = {
                key: np.stack([soft_nll(slots[i].fields[key][:, indices], truth) for i in slot_ids])
                for key in sorted(keys)
            }
            k_values = sorted(k for condition, k in keys if condition == "clean")
            zero = nll[("clean", 0)]
            for k in k_values:
                clean = nll[("clean", k)]
                material_nll_full = np.broadcast_to(material_nll, clean.shape)
                stats(name, slot_ids, "material_advantage", k, "query_material", f"clean_k{k}", material_nll_full, clean)
                if k:
                    stats(name, slot_ids, "context_gain", k, "clean_k0", f"clean_k{k}", zero, clean)
                for contrast, condition in CONTROLS.items():
                    if (condition, k) in keys:
                        stats(name, slot_ids, contrast, k, condition, f"clean_k{k}", nll[(condition, k)], clean)
                if label != "R256_same_prompts":
                    continue
                by_rule = boot[len(slot_ids)].by_rule
                scopes = [("rule", rule, (rule,)) for rule in by_rule]
                scopes.extend(("group", group, rule_list) for group, rule_list in GROUPS.items())
                for level, scope, rules in scopes:
                    rule_ids = [by_rule[r] for r in rules]

                    def macro(x):
                        return float(np.mean([x[..., ids].mean() for ids in rule_ids]))

                    floor = macro(h_mm)
                    excess_zero = macro(zero) - floor
                    excess_k = macro(clean) - floor
                    official = float(np.mean([
                        slots[i].official_r256[k][rule] for i in slot_ids for rule in rules
                    ]))
                    if k == 0 and not np.isclose(official, macro(clean), atol=0.001, rtol=0):
                        raise ValueError(f"Unexplained original R256 K=0 score drift for {name} {scope}")
                    floors.append({
                        "model": name, "level": level, "scope": scope, "k": k,
                        "n_roots": sum(len(ids) for ids in rule_ids),
                        "H_plugin": macro(h_plugin), "H_miller_madow": floor,
                        "H_grassberger_2003": macro(h_grassberger),
                        "nll": macro(clean), "estimated_excess_nll": excess_k,
                        "material_nll": macro(material_nll),
                        "material_estimated_excess_nll": macro(material_nll) - floor,
                        "fraction_baseline_excess_closed": (excess_zero - excess_k) / excess_zero if excess_zero > 0 else None,
                        "original_r256_summary_nll": official,
                        "same_prompt_minus_original_nll": macro(clean) - official,
                    })
            for prev, k in zip(k_values, k_values[1:]):
                if k in (8, 16):
                    stats(name, slot_ids, "adjacent_context_gain", k, f"clean_k{prev}", f"clean_k{k}", nll[("clean", prev)], nll[("clean", k)])

        for left_slot, right_slot, name in [
            (0, 6, "qwen_same_seed_all_rule_minus_familiar"),
            (3, 7, "scratch_same_seed_all_rule_minus_familiar"),
            (6, 8, "qwen_max_k8_minus_max_k4_training"),
            (7, 9, "scratch_max_k8_minus_max_k4_training"),
        ]:
            left, right = slots[left_slot], slots[right_slot]
            for condition, k in sorted(left.fields.keys() & right.fields.keys()):
                if condition != "clean":
                    continue
                if left.seed != right.seed or left.inputs[(condition, k)] != right.inputs[(condition, k)]:
                    raise ValueError(f"Expected identical clean prompts for slot {left_slot} vs. slot {right_slot} at K={k}")
                old = soft_nll(left.fields[(condition, k)][:, indices], truth)[None]
                new = soft_nll(right.fields[(condition, k)][:, indices], truth)[None]
                stats(
                    name, (left_slot,), "cross_training_advantage", k,
                    f"slot{left_slot}", f"slot{right_slot}", old, new, paired_slot=right_slot,
                )

    write_csv(out / "paired_nll.csv", paired)
    write_csv(out / "entropy_excess_nll.csv", floors)
    (out / "paired_analysis_manifest.json").write_text(json.dumps({
        "snapshot": str(snapshot), "snapshot_sha256": manifest["snapshot_sha256"],
        "r256_manifest": str(r256_dir / "r256_subset_manifest_eval.json"),
        "n_r32_roots": len(test), "n_r256_roots": len(high),
        "r256_join_fields": ["root_id", "variant", "family_id", "fen", "side_to_move", "rules_version", "policy", "blocked_squares"],
        "r256_prompt_protocol": "Reuse original full-test probabilities, joining R256 targets by root ID. Original R256 evaluator separately redrew demos after filtering its cohort.",
        "seed": seed, "n_boot": n_boot, "groups": GROUPS,
        "paired_bootstrap": "Percentile interval over shared seed and draw IDs and independent source-family resampling within fixed rules. Equal rule weighting. Empirical rollout targets held fixed.",
        "interval_scope": "Pointwise exploratory intervals. Single-seed intervals condition on that model. The seven-rule slice is post hoc.",
        "grassberger_2003": "https://arxiv.org/abs/physics/0307138",
        "slot_checkpoints": {i: slot.checkpoint for i, slot in slots.items()},
    }, indent=2) + "\n")
    print(f"Wrote {len(paired):,} paired comparisons and {len(floors):,} R256 NLL/floor rows to {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--eval-dir", type=Path, default=EVAL)
    parser.add_argument("--r256-dir", type=Path, default=R256)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--n-boot", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    run(args.snapshot, args.eval_dir, args.r256_dir, args.out, args.n_boot, args.seed)
