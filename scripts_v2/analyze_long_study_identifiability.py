"""Probe visible K=0 rule cues and compare empirical W/D/L targets with material predictors."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import rel_entr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_icl_v2.eval.baselines import QueryMaterialBaseline
from chess_icl_v2.models.qwen_model import format_board_state
from chess_icl_v2.variants.specs import TEST_VARIANTS
from scripts_v2.analyze_long_study_rigor import Bootstrap
from scripts_v2.eval_long_study import compute_snapshot_sha256


PIECES = "PNBRQKpnbrqk"
SPLITS = ("train", "val", "test")
SLOT_GROUPS = {
    "four_rule_qwen": (0, 1, 2),
    "four_rule_scratch": (3, 4, 5),
    "all_rule_qwen_k4": (6,),
    "all_rule_scratch_k4": (7,),
    "all_rule_qwen_k8": (8,),
    "all_rule_scratch_k8": (9,),
}
RECALL_CUTOFF = 0.5


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def visible_features(root: dict) -> list[float]:
    """Count pieces and read only metadata that survives K=0 serialization."""
    state = format_board_state(root["fen"], root.get("blocked_squares")).splitlines()
    rows = [line.split("|", 1)[1].split() for line in state[:8]]
    cells = [cell for row in rows for cell in row]
    castling = state[10].split(": ", 1)[1]
    ep_square = state[11].split(": ", 1)[1]
    return [
        len(rows),
        len(rows[0]),
        *(cells.count(piece) for piece in PIECES),
        cells.count("X"),
        *(float(cell == "X") for cell in cells),
        float(state[9] == "Side to move: White"),
        *(float(right in castling) for right in "KQkq"),
        *(float(ep_square.startswith(file)) for file in "abcdefgh"),
        *(float(ep_square.endswith(rank)) for rank in "36"),
    ]


def run_classifier(
    splits: dict[str, list[dict]], labels: list[str], include_hidden_ply: bool
) -> tuple[dict, dict[str, np.ndarray]]:
    features = {}
    y = {}
    for split, roots in splits.items():
        features[split] = np.asarray([visible_features(root) for root in roots], dtype=float)
        if include_hidden_ply:
            ply = np.asarray([root["ply"] for root in roots], dtype=float)
            features[split] = np.column_stack((features[split], np.log1p(ply)))
        y[split] = np.asarray([root["variant"] for root in roots])

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1_000, C=1.0))
    model.fit(features["train"], y["train"])
    if model.classes_.tolist() != labels:
        raise ValueError("Unexpected classifier classes")

    metrics = {}
    probabilities = {}
    for split in ("val", "test"):
        probabilities[split] = model.predict_proba(features[split])
        pred = model.classes_[probabilities[split].argmax(axis=1)]
        counts = confusion_matrix(y[split], pred, labels=labels)
        recalls = np.diag(counts) / counts.sum(axis=1)
        metrics[split] = {
            "micro_accuracy": float(np.trace(counts) / counts.sum()),
            "macro_recall": float(recalls.mean()),
            "variant_log_loss": float(log_loss(y[split], probabilities[split], labels=labels)),
            "confusion_matrix": counts.tolist(),
            "recall_by_rule": dict(zip(labels, recalls.tolist())),
        }
    return metrics, probabilities


def frozen_scores(
    path: Path, roots: list[dict], expected_snapshot: str
) -> tuple[int, dict[str, str], np.ndarray, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data["metadata"]
    if (meta["snapshot_sha256"] != expected_snapshot or meta["split"] != "test"
            or meta["inference_mode"] != "canonical_unpadded_batch_size_1"):
        raise ValueError(f"Unexpected inference provenance in {path}")
    draws = meta["num_draws"]
    k0 = np.full((len(roots), draws), np.nan)
    k4 = np.full((len(roots), draws), np.nan)
    indices = {root["root_id"]: i for i, root in enumerate(roots)}
    for record in data["per_root_predictions"]:
        if record["condition"] != "clean" or record["k"] not in (0, 4):
            continue
        i = indices[record["root_id"]]
        root = roots[i]
        if (record["variant"] != root["variant"] or record["family_id"] != root["family_id"]
                or record["y_true"] != root["y_true"] or not record["feasible"]):
            raise ValueError(f"Saved prediction disagrees with root {root['root_id']}")
        matrix = k0 if record["k"] == 0 else k4
        draw = record["demo_draw"]
        if np.isfinite(matrix[i, draw]):
            raise ValueError(f"Duplicate prediction for {root['root_id']}, K={record['k']}, draw={draw}")
        matrix[i, draw] = record["nll"]
    if not np.allclose(k0, k0[:, :1]) or not np.isfinite(k4).all():
        raise ValueError(f"Unexpected K=0 draw mismatch or missing K=4 predictions in {path}")
    provenance = {
        "path": str(path),
        "checkpoint_sha256": meta["selected_checkpoint_sha256"],
        "checkpoint_path": meta["selected_checkpoint_path"],
    }
    return meta["model_seed"], provenance, k0.T, k4.T


def fit_material(roots: list[dict], test_roots: list[dict]) -> np.ndarray:
    model = QueryMaterialBaseline().fit(roots)
    return model.predict_proba(test_roots)


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    midpoint = (p + q) / 2
    return float((rel_entr(p, midpoint).sum() + rel_entr(q, midpoint).sum()) / 2)


def export_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data_v2_2026112501/snapshots/snap_v3"))
    parser.add_argument("--eval-dir", type=Path, default=Path("runs_v2/long_study/eval"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/long-study-rigor"))
    parser.add_argument("--stage0", type=Path, default=Path("runs_v2/stage0/stage0_metrics.json"))
    parser.add_argument("--n-boot", type=int, default=4_000)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if args.n_boot < 1:
        parser.error("--n-boot must be positive")

    labels = sorted(path.parent.name for path in args.data_dir.glob("*/positions_train.jsonl"))
    if "standard" not in labels or not set(TEST_VARIANTS).issubset(labels):
        raise ValueError("Expected standard and all nine comparison variants")
    splits = {
        split: [
            root
            for label in labels
            for root in read_jsonl(args.data_dir / label / f"positions_{split}.jsonl")
        ]
        for split in SPLITS
    }
    families = {}
    seen_families: set[tuple[str, str]] = set()
    for split, roots in splits.items():
        families[split] = {(root["variant"], root["family_id"]) for root in roots}
        if seen_families.intersection(families[split]):
            raise ValueError(f"Query-family overlap entering split {split}")
        if any(
            root["R"] != 32 or root["n_unresolved"]
            or sum(root["counts"]) != 32
            or not np.array_equal(np.asarray(root["counts"]) / 32, root["y_true"])
            for root in roots
        ):
            raise ValueError(f"Expected complete R32 labels in split {split}")
        seen_families.update(families[split])

    snapshot_sha256 = compute_snapshot_sha256(args.data_dir)
    visible, visible_probs = run_classifier(splits, labels, include_hidden_ply=False)
    with_ply, _ = run_classifier(splits, labels, include_hidden_ply=True)
    val_recall = visible["val"]["recall_by_rule"]
    test_recall = visible["test"]["recall_by_rule"]
    identifiability = {
        label: "higher_probe_recall" if val_recall[label] >= RECALL_CUTOFF else "lower_probe_recall"
        for label in labels
    }
    strata_rules = {
        (domain, stratum): tuple(label for label in rules if identifiability[label] == stratum)
        for domain, rules in (("all", labels), ("nine_variant", TEST_VARIANTS))
        for stratum in ("higher_probe_recall", "lower_probe_recall")
    }
    strata_groups = {
        f"{domain}_{stratum}": members
        for (domain, stratum), members in strata_rules.items()
        if members
    }

    test = splits["test"]
    test_variants = np.asarray([root["variant"] for root in test])
    empirical = np.asarray([root["y_true"] for root in test])
    material_probs = fit_material(splits["train"], test)
    std_train = [root for root in splits["train"] if root["variant"] == "standard"]
    standard_probs = fit_material(std_train, test)
    material_kld = rel_entr(empirical, material_probs).sum(axis=1)
    standard_kld = rel_entr(empirical, standard_probs).sum(axis=1)
    material_nll = -(empirical * np.log(material_probs)).sum(axis=1)
    standard_centroid = empirical[test_variants == "standard"].mean(axis=0)

    baseline_file = args.eval_dir / "baselines_test.json"
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    if baseline["metadata"]["snapshot_sha256"] != snapshot_sha256:
        raise ValueError("Saved material baseline uses a different snapshot")
    expected_nll = {}
    for group in baseline["baselines"]["query_material"]["common_cohort"].values():
        for label, values in group["clean"]["0"]["nll"]["per_variant"].items():
            expected_nll[label] = values["mean"]
    max_refit_error = max(
        abs(float(material_nll[test_variants == label].mean()) - expected_nll[label])
        for label in labels
    )
    if max_refit_error > 1e-6:
        raise ValueError(f"Material refit NLL disagrees with published baseline by {max_refit_error:.3g}")

    stages = json.loads(args.stage0.read_text(encoding="utf-8"))
    shared_ceiling = stages["policies"]["terminal_aware_v1"]["macro"]["shared_cohort_per_variant_ceiling_nats"]
    probe_rows = []
    root_rows = []
    for label in labels:
        mask = test_variants == label
        y_marginal = empirical[mask].mean(axis=0)
        probe_rows.append({
            "variant": label,
            "test_roots": int(mask.sum()),
            "test_families": len({root["family_id"] for root, use in zip(test, mask) if use}),
            "comparison_group": "nine_variant" if label in TEST_VARIANTS else "familiar_or_standard",
            "recall_stratum": identifiability[label],
            "val_visible_recall": val_recall[label],
            "test_visible_recall": test_recall[label],
            "test_visible_plus_hidden_ply_recall": with_ply["test"]["recall_by_rule"][label],
            "mean_w": y_marginal[0],
            "mean_d": y_marginal[1],
            "mean_l": y_marginal[2],
            "material_nll": float(material_nll[mask].mean()),
            "empirical_kl_to_material": float(material_kld[mask].mean()),
            "empirical_kl_to_standard_only_material_model": float(standard_kld[mask].mean()),
            "marginal_js_to_standard_test_centroid": jensen_shannon(y_marginal, standard_centroid),
            "stage0_r16_same_root_kl_to_all_rule_mixture": shared_ceiling[label],
        })
    predictions = np.asarray(labels)[visible_probs["test"].argmax(axis=1)]
    confidences = visible_probs["test"].max(axis=1)
    for i, root in enumerate(test):
        root_rows.append({
            "root_id": root["root_id"],
            "family_id": root["family_id"],
            "variant": root["variant"],
            "visible_prediction": predictions[i],
            "visible_prediction_confidence": confidences[i],
            "recall_stratum": identifiability[root["variant"]],
            "material_p_win": material_probs[i, 0],
            "material_p_draw": material_probs[i, 1],
            "material_p_loss": material_probs[i, 2],
            "material_nll": material_nll[i],
            "empirical_kl_to_standard_only_material_model": standard_kld[i],
        })

    provenance = {}
    gains = []
    strata = []
    for model_name, slots in SLOT_GROUPS.items():
        estimates = []
        provenance[model_name] = {}
        for slot in slots:
            run = f"eval_test_slot{slot}.json" if slot < 8 else f"eval_test_k8_slot{slot}.json"
            seed, origin, k0, k4 = frozen_scores(args.eval_dir / run, test, snapshot_sha256)
            estimates.append((k0, k4))
            provenance[model_name][str(seed)] = origin
        k0, k4 = np.moveaxis(np.asarray(estimates), 1, 0)
        boot = Bootstrap.make(test, args.n_boot, args.seed, len(slots), k4.shape[1])
        gain_ci = {
            (row["level"], row["scope"]): (row["ci_low"], row["ci_high"])
            for row in boot.stats(k0, k4, groups=strata_groups)
        }
        material_ci = {
            (row["level"], row["scope"]): (row["ci_low"], row["ci_high"])
            for row in boot.stats(np.broadcast_to(material_nll, k4.shape), k4, groups=strata_groups)
        }
        k0, k4 = k0.mean(axis=(0, 1)), k4.mean(axis=(0, 1))
        rule_rows = []
        for rule in probe_rows:
            label = rule["variant"]
            select = test_variants == label
            rule_rows.append({
                "model": model_name,
                "n_seeds": len(slots),
                "variant": label,
                "test_roots": rule["test_roots"],
                "recall_stratum": identifiability[label],
                "k0_nll": float(k0[select].mean()),
                "clean_k4_nll": float(k4[select].mean()),
                "context_gain": float((k0[select] - k4[select]).mean()),
                "context_gain_ci_low": gain_ci["rule", label][0],
                "context_gain_ci_high": gain_ci["rule", label][1],
                "material_nll": rule["material_nll"],
                "material_advantage_of_clean_k4": float((material_nll[select] - k4[select]).mean()),
                "material_advantage_ci_low": material_ci["rule", label][0],
                "material_advantage_ci_high": material_ci["rule", label][1],
            })
        gains.extend(rule_rows)
        for (domain, stratum), members in strata_rules.items():
            if not members:
                continue
            subset = [row for row in rule_rows if row["variant"] in members]
            scope = ("group", f"{domain}_{stratum}")
            strata.append({
                "model": model_name,
                "n_seeds": len(slots),
                "domain": domain,
                "recall_stratum": stratum,
                "rules": ",".join(row["variant"] for row in subset),
                "n_rules": len(subset),
                "test_roots": sum(row["test_roots"] for row in subset),
                **{metric: float(np.mean([row[metric] for row in subset])) for metric in (
                    "k0_nll", "clean_k4_nll", "context_gain", "material_nll",
                    "material_advantage_of_clean_k4",
                )},
                "context_gain_ci_low": gain_ci[scope][0],
                "context_gain_ci_high": gain_ci[scope][1],
                "material_advantage_ci_low": material_ci[scope][0],
                "material_advantage_ci_high": material_ci[scope][1],
            })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    export_csv(args.out_dir / "identifiability_rules.csv", probe_rows)
    export_csv(args.out_dir / "identifiability_roots.csv", root_rows)
    export_csv(args.out_dir / "identifiability_model_rule_gains.csv", gains)
    export_csv(args.out_dir / "identifiability_model_strata.csv", strata)
    metadata = {
        "snapshot_sha256": snapshot_sha256,
        "data_dir": str(args.data_dir),
        "labels": labels,
        "n_roots": {split: len(roots) for split, roots in splits.items()},
        "n_rule_family_pairs": {split: len(values) for split, values in families.items()},
        "rule_stratum_cutoff_on_validation_recall": RECALL_CUTOFF,
        "bootstrap_replicates": args.n_boot,
        "bootstrap_seed": args.seed,
        "inference_scope": (
            "Paired percentile intervals resample source families within fixed rules and "
            "resample paired draws and model seeds jointly across rules. They condition on "
            "observed outcome labels and validation probe strata, with no multiplicity correction."
        ),
        "classifier": "StandardScaler then multinomial L2 logistic regression, C=1, all rules, train fold only",
        "visible_features": (
            "Rendered board dimensions, per-color piece counts, blocked count and mask, "
            "side to move, castling bits, and en passant file and rank bits"
        ),
        "hidden_feature_ablation": "log1p(source ply), unavailable in the actual K=0 prompt",
        "stratum_scope": (
            "A descriptive fixed rule grouping defined by validation recall of this probe. "
            "It does not assert intrinsic identifiability or a causal effect of identifiability."
        ),
        "divergence_scope": (
            "Empirical KL uses the observed R32 target vector, so samples can inflate the estimates. "
            "The Standard-only model is a train-fitted material proxy evaluated on variant boards. "
            "Marginal JS compares separate test cohorts. Neither measures the causal effect "
            "of switching rules on exactly the same root. Historical Stage0 R16 KL uses common "
            "roots but compares with the all-rule mixture, under a different diagnostic protocol."
        ),
        "published_material_nll_max_abs_refit_error": max_refit_error,
        "published_material_file": str(baseline_file),
        "historical_stage0_file": str(args.stage0),
        "frozen_predictions": provenance,
        "visible": visible,
        "visible_plus_hidden_ply": with_ply,
    }
    path = args.out_dir / "identifiability_metadata.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote rule, root, and model-stratum outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
