"""Plan compositional checkpoint evaluation and score externally saved probabilities.

This CLI never loads checkpoint weights. The prediction writer supplies one row per
prepared prompt and records the plan hash, checkpoint hash, and canonical inference
metadata. Run the plan and score commands with the same frozen preparation directory.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from chess_icl_v2.eval.uncertainty import aggregate_evaluation_records
from chess_icl_v2.variants.specs import COMPOSITIONAL_VARIANT_SPECS
from scripts_v2 import eval_long_study as evaluation
from scripts_v2.prepare_compositional_long_study import (
    COMPOSITION_HASH,
    DESTINATION,
    SNAPSHOT_HASH,
    sha256,
)

PREPARED = DESTINATION.parent / "prepared"
SELECTION = Path("runs_v2/long_study/eval")
SLOT_MANIFESTS = {
    6: SELECTION / "val_select_slot6_qwen_s42.json",
    7: SELECTION / "val_select_slot7_scratch_s42.json",
    8: SELECTION / "val_select_slot8_qwen_k8_s42.json",
    9: SELECTION / "val_select_slot9_scratch_k8_s42.json",
}
KEY_FIELDS = ("variant", "root_id", "k", "demo_draw", "condition")


def read_json(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict, prepared: Path) -> None:
    if path.resolve().is_relative_to(prepared.resolve()):
        raise ValueError(f"Cannot write into the frozen preparation directory: {prepared}")
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(temporary, "wt", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"), allow_nan=False)
            handle.write("\n")
        os.link(temporary, path)
    finally:
        temporary.unlink()


def verify_prepared(prepared: Path) -> tuple[dict, str]:
    source = prepared / "manifest.json"
    manifest = read_json(source)
    if (
        manifest["single_rule_snapshot_sha256"] != SNAPSHOT_HASH
        or manifest["composition_split_sha256"] != COMPOSITION_HASH
    ):
        raise ValueError("Preparation manifest does not bind the pinned snapshot and composition data")
    for filename in ("prompts.jsonl.gz", "material_baseline.json"):
        if sha256(prepared / filename) != manifest["files"][filename]:
            raise ValueError(f"Frozen preparation artifact hash mismatch: {filename}")
    return manifest, sha256(source)


def evaluation_plan(prepared: Path, validation_manifest: Path, model_seed: int) -> dict:
    manifest, manifest_hash = verify_prepared(prepared)
    selected = read_json(validation_manifest)
    evaluation._validate_frozen_manifest(selected)
    eligible_components = {
        component
        for spec in COMPOSITIONAL_VARIANT_SPECS.values()
        for component in spec.components
    }
    selection_variants = set(selected.get("selection_variants", []))
    if (
        selected.get("frozen") is not True
        or selected["snapshot_sha256"] != SNAPSHOT_HASH
        or selected.get("selection_regime") != "all_single"
        or selected.get("arch") not in {"scratch", "qwen"}
        or not eligible_components.issubset(selection_variants)
        or selection_variants.intersection(COMPOSITIONAL_VARIANT_SPECS)
    ):
        raise ValueError("Checkpoint plan requires an all-single-rule checkpoint selected on the pinned snapshot")
    if int(selected["exclusions"]["max_seq_len"]) < max(
        variant["max_prepared_tokens"] for variant in manifest["variants"].values()
    ):
        raise ValueError("Checkpoint context limit is shorter than a frozen prompt")
    return {
        "plan_version": 1,
        "preparation_manifest_sha256": manifest_hash,
        "prompts_sha256": manifest["files"]["prompts.jsonl.gz"],
        "composition_split_sha256": COMPOSITION_HASH,
        "snapshot_sha256": SNAPSHOT_HASH,
        "manifest_path": str(validation_manifest),
        "validation_manifest_sha256": sha256(validation_manifest),
        "selected_checkpoint_path": selected["selected_checkpoint_path"],
        "selected_checkpoint_sha256": selected["selected_checkpoint_sha256"],
        "model_seed": model_seed,
        "arch": selected["arch"],
        "selection_regime": selected["selection_regime"],
        "inference_mode": evaluation.CANONICAL_INFERENCE_MODE,
        "inference_autocast_dtype": "bfloat16",
        "n_prompts": manifest["n_prompts"],
        "prediction_format": {
            "metadata": [
                "evaluation_plan_sha256", "preparation_manifest_sha256", "selected_checkpoint_sha256",
                "model_seed", "inference_mode", "inference_autocast_dtype", "inference_device",
            ],
            "per_root_predictions": [
                *KEY_FIELDS, "input_ids_sha256", "num_demos_kept", "num_demos_dropped", "p_pred",
            ],
            "k0_once_per_root": True,
            "p_pred_order": ["win", "draw", "loss"],
        },
    }


def validate_receipt(receipt: dict, plan: dict, plan_sha256: str) -> None:
    expected = {
        "evaluation_plan_sha256": plan_sha256,
        **{key: plan[key] for key in (
            "preparation_manifest_sha256", "selected_checkpoint_sha256", "model_seed",
            "inference_mode", "inference_autocast_dtype",
        )},
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f"Incompatible prediction receipt field: {key}")
    if not str(receipt.get("inference_device", "")).startswith("cuda"):
        raise ValueError("Canonical prediction receipt must report a CUDA device")


def prediction_key(row: dict) -> tuple:
    return tuple(row[key] for key in KEY_FIELDS)


def verify_probability_row(row: dict, prompt: dict) -> np.ndarray:
    if row["input_ids_sha256"] != prompt["input_ids_sha256"]:
        raise ValueError(f"Token ID hash mismatch for {prediction_key(row)}")
    if row["num_demos_kept"] != prompt["k"] or row["num_demos_dropped"] != 0:
        raise ValueError(f"Prediction changed the number of demonstrations: {prediction_key(row)}")
    probabilities = np.asarray(row["p_pred"], dtype=np.float64)
    if (
        probabilities.shape != (3,)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or not np.isclose(probabilities.sum(), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError(f"Invalid W/D/L distribution for {prediction_key(row)}")
    return probabilities


def score_prompt_records(prepared: Path, plan: dict, predictions: list[dict], draws: int) -> list[dict]:
    indexed = {}
    for row in predictions:
        key = prediction_key(row)
        if key in indexed:
            raise ValueError(f"Duplicate saved prediction: {key}")
        indexed[key] = row

    scored = []
    expected = set()
    with gzip.open(prepared / "prompts.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            prompt = json.loads(line)
            key = prediction_key(prompt)
            if key in expected:
                raise ValueError(f"Repeated key in prepared prompts: {key}")
            expected.add(key)
            if key not in indexed:
                raise ValueError(f"Missing saved prediction: {key}")
            probabilities = verify_probability_row(indexed.pop(key), prompt)
            record = evaluation._make_record(
                ep=prompt, p_pred=probabilities, condition=prompt["condition"], k=prompt["k"],
                demo_draw=prompt["demo_draw"], model_seed=plan["model_seed"],
                pred_meta={
                    "num_tokens": prompt["num_tokens"],
                    "num_demos_kept": prompt["k"],
                    "num_demos_dropped": 0,
                    "input_ids_sha256": prompt["input_ids_sha256"],
                },
            )
            if prompt["k"] == 0:
                # Match eval_long_study: replicate a single K=0 inference across draws.
                scored.extend({**record, "demo_draw": draw} for draw in range(draws))
            else:
                scored.append(record)
    if indexed or len(expected) != plan["n_prompts"]:
        raise ValueError("Prediction rows or prepared prompt count disagree with the frozen plan")
    return scored


def compare_material(scored: list[dict], prepared: Path, n_boot: int, seed: int) -> dict:
    material = read_json(prepared / "material_baseline.json")
    by_root = {row["root_id"]: row for row in material["records"]}
    grouped: dict[str, dict[str, list[dict]]] = {}
    for row in scored:
        baseline = by_root[row["root_id"]]
        if any(row[field] != baseline[field] for field in ("variant", "family_id", "y_true")):
            raise ValueError(f"Material pairing disagrees for {row['root_id']}")
        group = grouped.setdefault(row["condition"], {}).setdefault(str(row["k"]), [])
        group.append({**row, "nll_gain": baseline["nll"] - row["nll"]})
    return {
        condition: {
            k: aggregate_evaluation_records(
                group, value_key="nll_gain", game_key="family_id", n_boot=n_boot, seed=seed,
            )
            for k, group in by_k.items()
        }
        for condition, by_k in grouped.items()
    }


def score(prepared: Path, plan_path: Path, predictions_path: Path, n_boot: int) -> dict:
    plan = read_json(plan_path)
    manifest = read_json(prepared / "manifest.json")
    if plan != evaluation_plan(prepared, Path(plan["manifest_path"]), plan["model_seed"]):
        raise ValueError("Evaluation plan no longer matches frozen artifacts")
    supplied = read_json(predictions_path)
    receipt = supplied["metadata"]
    plan_hash = sha256(plan_path)
    validate_receipt(receipt, plan, plan_hash)
    records = score_prompt_records(prepared, plan, supplied["per_root_predictions"], manifest["draws_per_context_condition"])
    counts = {name: data["n_roots"] for name, data in manifest["variants"].items()}
    controls = list(manifest["conditions_for_k_positive"][1:])
    summary = evaluation._compute_cohort_summaries(
        records, variants=list(counts), k_values=manifest["k_values"],
        num_draws=manifest["draws_per_context_condition"], active_controls=controls,
        total_roots_by_variant=counts, n_boot=n_boot, seed=manifest["seed"],
    )
    expected_coverage = manifest["n_common_roots"]
    for by_k in summary["coverage"].values():
        if any(row["n_common_roots"] != expected_coverage for row in by_k.values()):
            raise ValueError("Scored common cohort differs from the frozen preparation manifest")
    return {
        "metadata": {
            **receipt,
            "manifest_path": plan["manifest_path"],
            "selected_checkpoint_path": plan["selected_checkpoint_path"],
            "snapshot_sha256": plan["snapshot_sha256"],
            "composition_split_sha256": plan["composition_split_sha256"],
            "prediction_artifact_sha256": sha256(predictions_path),
            "split": "test",
            "notation": manifest["notation"],
            "variants": list(counts),
            "k_values": manifest["k_values"],
            "num_draws": manifest["draws_per_context_condition"],
            "controls": controls,
            "determinism_check": receipt.get("determinism_check"),
            "exclusions": {
                "max_seq_len": manifest["max_tokens"],
                "require_zero_dropped_demos": True,
                "excluded_variants": [],
                "excluded_root_ids": [
                    root for data in manifest["variants"].values() for root in data["excluded_root_ids"]
                ],
            },
            "n_boot": n_boot,
            "seed": manifest["seed"],
            "scoring_mode": "offline_from_saved_predictions",
        },
        "foreign_control_search_reports": {
            f"{variant}|token_matched_foreign|K={item['k']}|draw={item['draw']}": item
            for variant, data in manifest["variants"].items() for item in data["match_reports"]
        },
        "summary": summary,
        "material_comparison": {
            "direction": "material NLL minus model NLL",
            "paired_nll_gain": compare_material(records, prepared, n_boot, manifest["seed"]),
        },
        "r256_reestimation": None,
        "per_root_predictions": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="Pin a checkpoint selection and declare the prediction receipt")
    chosen = plan.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--slot", type=int, choices=tuple(SLOT_MANIFESTS))
    chosen.add_argument("--validation-manifest", type=Path)
    plan.add_argument("--model-seed", type=int)
    plan.add_argument("--output", type=Path, required=True)

    scorer = commands.add_parser("score", help="Score complete JSON or gzipped JSON predictions on frozen prompts")
    scorer.add_argument("--plan", type=Path, required=True)
    scorer.add_argument("--predictions", type=Path, required=True)
    scorer.add_argument("--output", type=Path, required=True)
    scorer.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    if args.command == "plan":
        if args.slot is not None and args.model_seed not in (None, 42):
            parser.error("Archived slots 6 through 9 use model seed 42.")
        if args.validation_manifest is not None and args.model_seed is None:
            parser.error("Supply --model-seed for a custom validation manifest.")
        manifest = SLOT_MANIFESTS[args.slot] if args.slot is not None else args.validation_manifest
        payload = evaluation_plan(args.prepared, manifest, 42 if args.slot is not None else args.model_seed)
    else:
        if args.n_boot < 1:
            parser.error("--n-boot must be positive.")
        payload = score(args.prepared, args.plan, args.predictions, args.n_boot)
    write_json(args.output, payload, args.prepared)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
