"""Fit validation-only temperatures for the four-rule Scratch checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, xlogy

CONDITIONS = ("zero", "foreign", "clean")
FAMILIAR = frozenset({"diagonal_rook", "straight_bishop", "weakened_queen", "extended_pawn", "standard"})
SNAPSHOT = Path("data_v2_2026112501/snapshots/snap_v3")
EVAL = Path("runs_v2/long_study/eval")
OUTPUT = Path("results/long-study-rigor")


def manifest_for(slot: int) -> dict[str, Any]:
    summary = json.loads((EVAL / f"eval_summary_slot{slot}.json").read_text())
    return summary["metadata"]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def infer_validation(slot: int, gpu: int, families_per_rule: int, output: Path) -> None:
    import torch

    from scripts_v2.eval_long_study import (
        CanonicalQwenPredictor,
        _default_model_loader,
        build_long_study_episodes,
        compute_checkpoint_sha256,
        compute_snapshot_sha256,
        load_qwen_tokenizer,
        load_split_demos,
        load_split_positions,
        make_token_matched_foreign_episodes,
        prepare_demo_for_notation,
        resolve_qwen_model_path,
    )

    meta = manifest_for(slot)
    if compute_snapshot_sha256(SNAPSHOT) != meta["snapshot_sha256"]:
        raise ValueError("Validation snapshot hash mismatch")
    checkpoint = Path(meta["selected_checkpoint_path"])
    checksum = compute_checkpoint_sha256(checkpoint)
    if checksum != meta["selected_checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch for slot {slot}")
    device = torch.device(f"cuda:{gpu}")
    tokenizer = load_qwen_tokenizer(resolve_qwen_model_path(), local_files_only=True)
    model = _default_model_loader(checkpoint, tokenizer=tokenizer, model_path=None, device=device, arch="scratch")
    predictor = CanonicalQwenPredictor(model, tokenizer, model_sha256=checksum, notation="san", device=device)

    archive = json.loads((EVAL / f"eval_test_slot{slot}.json").read_text())
    reference = {
        row["root_id"]: row for row in archive["per_root_predictions"]
        if row["k"] == 0 and row["demo_draw"] == 0
    }
    del archive
    differences = []
    for rule in meta["variants"]:
        for episode in build_long_study_episodes(
            data_dir=SNAPSHOT, variant=rule, split="test", k=0, draw_seed=0,
            notation="san", max_roots=2,
        ):
            pred = predictor.predict_episode(episode)
            old = reference[episode["root_id"]]
            if pred["input_ids_sha256"] != old["input_ids_sha256"]:
                raise ValueError(f"Archived prompt replay mismatch for {episode['root_id']}")
            differences.extend(np.abs(pred["p_pred"] - old["p_pred"]))
    replay = {
        "prompts": len(differences) // 3,
        "max_abs_probability_diff": float(max(differences)),
        "mean_abs_probability_diff": float(np.mean(differences)),
    }
    print(f"Slot {slot} archived prompt replay: {replay}", flush=True)
    if replay["max_abs_probability_diff"] > 0.03:
        raise ValueError("Archived prompt replay exceeds the 0.03 probability tolerance")

    pools = {
        rule: [
            prepare_demo_for_notation(demo, variant=rule, notation="san")
            for demo in load_split_demos(SNAPSHOT, rule, "val")
        ]
        for rule in meta["variants"]
    }
    allowed = {}
    for rule in meta["variants"]:
        family_ids = {row["family_id"] for row in load_split_positions(SNAPSHOT, rule, "val")}
        allowed[rule] = sorted(family_ids, key=lambda family: hashlib.sha256(
            f"calibration-v1:{family}".encode()
        ).digest())[:families_per_rule]

    def episodes(k, draw):
        return [
            episode
            for rule, families in allowed.items()
            for episode in build_long_study_episodes(
                data_dir=SNAPSHOT, variant=rule, split="val", k=k, draw_seed=draw,
                notation="san", allowed_family_ids=set(families)
            )
        ]

    records = []
    matched = {}
    for draw in range(meta["num_draws"]):
        clean = episodes(4, draw)
        foreign, search = make_token_matched_foreign_episodes(
            clean, pools, tokenizer=tokenizer, notation="san",
            tolerance=0.10, max_search_attempts=200, seed=meta["seed"] + 4000 + draw
        )
        matched[draw] = search["n_matched"]
        batches = [("clean", clean), ("foreign", foreign)]
        if draw == 0:
            batches.append(("zero", episodes(0, 0)))
        for condition, batch in batches:
            for episode in batch:
                if not episode.get("match_found", True):
                    continue
                prediction = predictor.predict_episode(episode)
                if prediction["num_demos_dropped"] or prediction["num_demos_kept"] != episode["k"]:
                    raise ValueError(f"Incomplete context for {episode['root_id']}")
                records.append({
                    **{key: episode[key] for key in ("variant", "root_id", "family_id", "y_true")},
                    "p_pred": prediction["p_pred"].tolist(), "condition": condition, "demo_draw": draw,
                })
        print(f"slot {slot}, draw {draw}: {len(records)} validation predictions", flush=True)
    write_json(output, {
        "slot": slot, "model_seed": meta["model_seed"], "split": "val",
        "snapshot_sha256": meta["snapshot_sha256"], "checkpoint_sha256": checksum,
        "environment": {"torch": torch.__version__, "inference": "unpadded batch=1; CUDA BF16 autocast"},
        "archived_k0_replay": replay,
        "families_per_rule": families_per_rule, "selected_families": allowed,
        "foreign_matched_by_draw": matched, "records": records,
    })


def unpack(rows):
    p = np.asarray([row["p_pred"] for row in rows], dtype=float)
    y = np.asarray([row["y_true"] for row in rows], dtype=float)
    logp = np.log(np.maximum(p, 1e-15))
    return logp - logp.mean(axis=-1, keepdims=True), y


def temperature(rows) -> float:
    logits, y = unpack(rows)
    strata = [f"{row['variant']}:{row['condition']}" for row in rows]
    _, inverse, counts = np.unique(strata, return_inverse=True, return_counts=True)
    weights = 1 / (len(counts) * counts[inverse])

    def loss(log_t):
        return float(np.dot(weights, -np.sum(y * log_softmax(logits / np.exp(log_t), axis=1), axis=1)))

    result = minimize_scalar(loss, bounds=(np.log(0.05), np.log(20)), method="bounded")
    if not result.success:
        raise RuntimeError(result.message)
    return float(np.exp(result.x))


def score(rows, fitted_temperature):
    logits, y = unpack(rows)
    logp = log_softmax(logits / fitted_temperature, axis=1)
    p = np.exp(logp)
    peak = p.max(axis=1)
    observed = y[np.arange(len(y)), p.argmax(axis=1)]
    bins = np.minimum((peak * 10).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=peak - observed, minlength=10)).sum() / len(y)
    return {
        "nll": float((-y * logp).sum(axis=1).mean()),
        "predictive_entropy": float(-xlogy(p, p).sum(axis=1).mean()),
        "soft_ece": float(ece),
        "centered_logit_l2": float(np.linalg.norm(logits / fitted_temperature, axis=1).mean()),
    }


def condition_of(row):
    if row["condition"] == "clean" and row["k"] == 0:
        return "zero"
    if row["k"] == 4:
        return {"clean": "clean", "token_matched_foreign": "foreign"}.get(row["condition"])
    return None


def summarize(output: Path) -> None:
    from scripts_v2.analyze_long_study_rigor import Bootstrap

    result = []
    paired_losses = {}
    reference_rows = None
    for slot in (3, 4, 5):
        val = json.loads((output / f"calibration_val_slot{slot}.json").read_text())
        if "archived_k0_replay" not in val:
            raise ValueError(f"Validation predictions for slot {slot} predate the archived-prompt replay check")
        meta = manifest_for(slot)
        if (val["split"], val["checkpoint_sha256"], val["snapshot_sha256"]) != (
            "val", meta["selected_checkpoint_sha256"], meta["snapshot_sha256"]
        ):
            raise ValueError(f"Validation identity mismatch for slot {slot}")
        # Require the full draw set in both K=4 conditions for every fitted root.
        coverage = {}
        for row in val["records"]:
            if row["condition"] != "zero":
                coverage.setdefault((row["root_id"], row["condition"]), set()).add(row["demo_draw"])
        kept = {
            root for root, condition in coverage if condition == "clean"
            and all(len(coverage.get((root, c), set())) == meta["num_draws"] for c in ("clean", "foreign"))
        }
        val_rows = [row for row in val["records"] if row["root_id"] in kept]
        test = json.loads((EVAL / f"eval_test_slot{slot}.json").read_text())["per_root_predictions"]
        by_rule = {}
        for row in test:
            condition = condition_of(row)
            rule = row["variant"]
            if condition and rule not in FAMILIAR and row["feasible"]:
                by_rule.setdefault((rule, condition), []).append(row)
        for rule in {rule for rule, _ in by_rule}:
            keys = [
                {(r["root_id"], r["demo_draw"]) for r in by_rule[rule, condition]}
                for condition in CONDITIONS
            ]
            if keys[0] != keys[1] or keys[0] != keys[2]:
                raise ValueError(f"Incomplete paired test coverage for slot {slot}, {rule}")
        ordered = {
            condition: sorted(
                (r for (rule, c), rs in by_rule.items() if c == condition for r in rs),
                key=lambda r: (r["demo_draw"], r["root_id"]),
            )
            for condition in CONDITIONS
        }
        anchor = [
            {key: r[key] for key in ("root_id", "variant", "family_id", "y_true")}
            for r in ordered["zero"] if r["demo_draw"] == 0
        ]
        if reference_rows is not None and reference_rows != anchor:
            raise ValueError(f"Paired calibration targets differ for slot {slot}")
        reference_rows = anchor
        for scope, exposure in (("exposed_validation", True), ("transfer_validation", False)):
            fitting = [row for row in val_rows if (row["variant"] in FAMILIAR) == exposure]
            fits = {"shared": temperature(fitting)}
            fits.update({c: temperature([r for r in fitting if r["condition"] == c]) for c in CONDITIONS})
            for condition, rows in ordered.items():
                logits, truth = unpack(rows)
                for method, t in (("raw", 1.0), ("shared", fits["shared"]), ("per_condition", fits[condition])):
                    losses = -np.sum(truth * log_softmax(logits / t, axis=1), axis=1)
                    paired_losses.setdefault((scope, method, condition), []).append(
                        losses.reshape(meta["num_draws"], len(anchor))
                    )
            for (rule, condition), rows in sorted(by_rule.items()):
                for method, t in (("raw", 1.0), ("shared", fits["shared"]), ("per_condition", fits[condition])):
                    result.append({
                        "slot": slot, "seed": meta["model_seed"], "fit_scope": scope, "rule": rule,
                        "condition": condition, "method": method, "temperature": t,
                        "validation_roots": len({row["root_id"] for row in fitting}),
                        "test_roots": len({row["root_id"] for row in rows}), **score(rows, t)
                    })

    for filename, keys in (
        ("calibration_by_rule.csv", ("slot", "seed", "fit_scope", "rule", "condition", "method")),
        ("calibration_macro.csv", ("fit_scope", "condition", "method")),
    ):
        groups = {}
        for row in result:
            groups.setdefault(tuple(row[key] for key in keys), []).append(row)
        fields = ("temperature", "nll", "predictive_entropy", "soft_ece", "centered_logit_l2")
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*keys, *fields])
            writer.writeheader()
            for key, rows in sorted(groups.items()):
                writer.writerow(dict(zip(keys, key)) | {f: float(np.mean([r[f] for r in rows])) for f in fields})

    rule_names = sorted({r["variant"] for r in reference_rows})
    bootstrap = Bootstrap.make(reference_rows, 4000, 20261206, 3, 5)
    contrasts = []
    for scope in ("exposed_validation", "transfer_validation"):
        for left, right, contrast in (
            ("zero", "clean", "context_gain"),
            ("zero", "foreign", "foreign_gain"),
            ("foreign", "clean", "relevance_advantage"),
        ):
            original = None
            for method in ("raw", "shared", "per_condition"):
                left_loss = np.stack(paired_losses[scope, method, left])
                right_loss = np.stack(paired_losses[scope, method, right])
                pairs = [(contrast, left_loss, right_loss)]
                if original is None:
                    original = left_loss - right_loss
                else:
                    pairs.append((f"{contrast}_removed", original, left_loss - right_loss))
                for name, a, b in pairs:
                    for row in bootstrap.stats(a, b, groups={"nine_variant_group": rule_names}):
                        contrasts.append({"fit_scope": scope, "method": method, "contrast": name, **row})
    with (output / "calibration_paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", type=int, choices=(3, 4, 5), help="Collect validation predictions for this slot")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--families-per-rule", type=int, default=12)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.slot is None:
        summarize(args.output)
    else:
        infer_validation(args.slot, args.gpu, args.families_per_rule, args.output / f"calibration_val_slot{args.slot}.json")


if __name__ == "__main__":
    main()
