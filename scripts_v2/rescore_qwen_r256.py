#!/usr/bin/env python3
"""Rescore saved Qwen predictions on the independent R256 panel without redrawing demos."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts_v2.analyze_long_study_rigor import (
    GROUPS, align_panels, entropy_estimates, index_panel, load_json, load_split, soft_nll,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--r256", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, nargs=3, required=True,
                        metavar=("SEED42", "SEED123", "SEED456"))
    args = parser.parse_args()
    test = index_panel(load_split(args.snapshot, "positions_test.jsonl"), 32)
    high = index_panel(load_split(args.r256, "positions_test_r256_subset.jsonl"), 256)
    align_panels(test, high, load_json(args.r256 / "r256_subset_manifest_eval.json"))
    draws = {0: (0,), 4: tuple(range(5)), 8: tuple(range(5))}
    rules = GROUPS["nine_variant_group"]
    by_rule = {rule: [root_id for root_id, row in high.items() if row["variant"] == rule]
               for rule in rules}
    expected = {(root_id, k, draw) for root_id in high for k, indices in draws.items()
                for draw in indices}
    floor = float(np.mean([
        np.mean(entropy_estimates(np.array([high[root]["counts"] for root in roots]))[1])
        for roots in by_rule.values()
    ]))
    runs = []
    reference_hashes = None
    for seed, path in zip((42, 123, 456), args.predictions):
        predictions = {}
        hashes = {}
        for row in load_json(path)["per_root_predictions"]:
            root = row["root_id"]
            key = (root, row["k"], row["demo_draw"])
            if row["condition"] != "clean" or key not in expected:
                continue
            if (key in predictions or not row["feasible"] or row["num_demos_dropped"]
                    or row["family_id"] != high[root]["family_id"]
                    or row["variant"] != high[root]["variant"]
                    or not np.array_equal(row["y_true"], test[root]["y_true"])):
                raise ValueError(f"Inconsistent prediction in {path}: {key}")
            predictions[key] = np.array(row["p_pred"])
            hashes[key] = row["input_ids_sha256"]
        if predictions.keys() != expected or (reference_hashes is not None and hashes != reference_hashes):
            raise ValueError(f"Incomplete cohort or mismatched prompts in {path}")
        reference_hashes = hashes
        scores = {
            k: float(np.mean([
                np.mean([soft_nll(predictions[root, k, draw], np.array(high[root]["y_true"]))
                         for root in roots for draw in indices])
                for roots in by_rule.values()
            ]))
            for k, indices in draws.items()
        }
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        runs.append({"seed": seed, "prediction_file": path.name, "sha256": digest.hexdigest(),
                     "macro_nll": scores, "gain_0_to_4": scores[0] - scores[4],
                     "gain_0_to_8": scores[0] - scores[8], "gain_4_to_8": scores[4] - scores[8]})
    mean = {k: float(np.mean([run["macro_nll"][k] for run in runs])) for k in draws}
    print(json.dumps({"rollouts_per_root": 256, "aligned_roots": len(high),
                      "aligned_prompt_keys": len(expected),
                      "scored_nine_rule_roots": sum(map(len, by_rule.values())),
                      "miller_madow_floor": floor, "macro_nll": mean,
                      "fraction_excess_closed_at_k8": (mean[0] - mean[8]) / (mean[0] - floor),
                      "seeds": runs}, indent=2))


if __name__ == "__main__":
    main()
