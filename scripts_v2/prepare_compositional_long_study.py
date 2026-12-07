"""Freeze CPU-prepared compositional test prompts and the train-only material baseline."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
from pathlib import Path
import json

import numpy as np

from chess_icl_v2.eval.baselines import QueryMaterialBaseline
from chess_icl_v2.eval.controls import (
    _TokenLengthMeasurer,
    _within_tolerance,
    make_corrupted_outcome_episodes,
    make_corrupted_trajectory_episodes,
    make_token_matched_foreign_episodes,
)
from chess_icl_v2.models.qwen_model import MODEL_ID, REVISION, QwenPromptFormatter
from chess_icl_v2.variants.specs import COMPOSITIONAL_VARIANT_SPECS
from scripts_v2 import eval_long_study as evaluation
from scripts_v2.build_compositional_long_study import DESTINATION, SNAPSHOT

SNAPSHOT_HASH = "04cccaeab8d005b2ca8128d75e96c9e41dde55005076e78439cb892f95548870"
COMPOSITION_HASH = "be5eb8323a6d0a82f460c3895f71db092b351eff43819a84357bd37b44e92582"
SEED = 42
DRAWS = 5
K_VALUES = (0, 4, 8)
MAX_TOKENS = 32768
TOLERANCE = 0.10
CONDITIONS = ("clean", "token_matched_foreign", "corrupted_outcomes", "corrupted_trajectories")


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def verify_inputs(snapshot: Path, composition: Path) -> str:
    for path, expected in ((snapshot, SNAPSHOT_HASH), (composition, COMPOSITION_HASH)):
        if evaluation.compute_snapshot_sha256(path) != expected:
            raise ValueError(f"Pinned dataset identity mismatch: {path}")

    manifest_path = composition / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not manifest["composition_radius_two_audit"]["passed"] or manifest["unresolved_continuations"] != 0:
        raise ValueError("Composition dataset did not pass the original audit")
    for relative, expected in manifest["files"].items():
        if sha256(composition / relative) != expected:
            raise ValueError(f"Composition dataset artifact changed: {relative}")
    return sha256(manifest_path)


def load_demo_pool(path: Path, variant: str) -> list[dict]:
    test_file = path / variant / "games_demo_test.jsonl"
    if not test_file.is_file():
        raise FileNotFoundError(f"Explicit test pools are required: {test_file}")
    demos = evaluation.load_split_demos(path, variant, "test")
    families = {demo["family_id"] for demo in demos}
    if len(families) != len(demos) or any(not demo["is_terminal"] for demo in demos):
        raise ValueError(f"Expected unique terminal demonstration families in {test_file}")
    return [evaluation.prepare_demo_for_notation(demo, variant, "san") for demo in demos]


def family_ids(episodes: list[dict]) -> set[str]:
    return {episode["family_id"] for episode in episodes}


def prompt_record(formatter: QwenPromptFormatter, condition: str, episode: dict, k: int, draw: int) -> dict:
    demos = episode["demos"]
    if len(demos) != k or len(family_ids(demos)) != k or episode["family_id"] in family_ids(demos):
        raise ValueError(f"Expected {k} distinct and disjoint demo families for {episode['root_id']}")
    prompt = formatter.format_prompt(
        demos, {"fen": episode["query_fen"], "blocked_squares": episode["blocked_squares"]},
    )
    ids = np.asarray(formatter.tokenizer.encode(prompt, add_special_tokens=True), dtype=np.int64)
    row = {
        "k": k, "demo_draw": draw, "condition": condition,
        **{key: episode[key] for key in (
            "variant", "root_id", "family_id", "source_game_id", "side_to_move",
            "equal_material", "R", "y_true",
        )},
        "prompt": prompt, "num_tokens": len(ids),
        "input_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "demo_family_ids": [demo["family_id"] for demo in demos],
        "demo_variants": [demo["variant"] for demo in demos],
    }
    if condition == "token_matched_foreign":
        for key in ("orig_demo_tokens", "matched_demo_tokens", "orig_context_tokens", "matched_context_tokens"):
            row[key] = episode[key]
        if not _within_tolerance(row["matched_context_tokens"], row["orig_context_tokens"], TOLERANCE):
            raise ValueError(f"Foreign context matching audit failed for {episode['root_id']}")
        if any(not _within_tolerance(b, a, TOLERANCE) for a, b in zip(
            row["orig_demo_tokens"], row["matched_demo_tokens"], strict=True,
        )):
            raise ValueError(f"Foreign demo matching audit failed for {episode['root_id']}")
    return row


def prepare_variant(composition: Path, snapshot: Path, variant: str, tokenizer) -> tuple[list[dict], list[dict], dict]:
    zero = evaluation.build_long_study_episodes(composition, variant, "test", 0)
    roots = {episode["root_id"] for episode in zero}
    if len(roots) != len(zero) or any(episode["R"] != 32 for episode in zero):
        raise ValueError(f"Expected distinct R32 roots for {variant}")
    components = COMPOSITIONAL_VARIANT_SPECS[variant].components
    relevant_pool = load_demo_pool(composition, variant)
    foreign_pools = {component: load_demo_pool(snapshot, component) for component in components}

    # Test pools are separate from their original train and validation families, and
    # all composition games use independent seed namespaces and family identifiers.
    foreign_families = [family_ids(pool) for pool in foreign_pools.values()]
    original_non_test = {
        row["family_id"]
        for component in components
        for split in ("train", "val")
        for row in (
            evaluation.load_split_demos(snapshot, component, split)
            + evaluation.load_split_positions(snapshot, component, split)
        )
    }
    if (
        sum(map(len, foreign_families)) != len(set.union(*foreign_families))
        or set.union(*foreign_families) & (family_ids(zero) | family_ids(relevant_pool) | original_non_test)
        or family_ids(zero) & family_ids(relevant_pool)
    ):
        raise ValueError(f"Source and demonstration family disjointness failed for {variant}")

    measurer = _TokenLengthMeasurer(tokenizer, notation="san")
    foreign_lengths = [
        measurer.demo_token_length(demo)
        for pool in foreign_pools.values() for demo in pool
    ]
    support = []
    unsupported = []
    for demo in relevant_pool:
        n_tokens = measurer.demo_token_length(demo)
        if any(_within_tolerance(n, n_tokens, TOLERANCE) for n in foreign_lengths):
            support.append(demo)
        else:
            unsupported.append({"family_id": demo["family_id"], "tokens": n_tokens})
    if len(support) < max(K_VALUES):
        raise ValueError(f"Insufficient relevant demo token support for {variant}")

    formatter = QwenPromptFormatter(tokenizer=tokenizer, notation="san", max_length=None)
    rows = [prompt_record(formatter, "clean", episode, 0, 0) for episode in zero]
    match_reports = []
    sampling_counts = Counter()
    for k in K_VALUES[1:]:
        for draw in range(DRAWS):
            rng = np.random.default_rng(evaluation._stable_seed("composition_support", variant, k, draw, SEED))
            episodes = [
                {**episode, "k": k, "draw_seed": draw,
                 "demos": [support[int(i)] for i in rng.choice(len(support), size=k, replace=False)]}
                for episode in zero
            ]
            control_seed = SEED + 1000 * k + draw
            matched, report = make_token_matched_foreign_episodes(
                episodes, foreign_pools, tokenizer=tokenizer, notation="san",
                tolerance=TOLERANCE, seed=control_seed,
            )
            inverted = make_corrupted_outcome_episodes(episodes, mode="inverted", seed=control_seed)
            shuffled = make_corrupted_trajectory_episodes(episodes, mode="shuffled", seed=control_seed)
            match_reports.append({"k": k, "draw": draw, **report})
            for condition, cases in zip(CONDITIONS, (episodes, matched, inverted, shuffled), strict=True):
                for episode in cases:
                    row = prompt_record(formatter, condition, episode, k, draw)
                    rows.append(row)
                    if condition == "token_matched_foreign":
                        sampling_counts[episode["control_source_variant"]] += 1

    # Retain each root only when it is feasible under every paired condition and draw.
    expected = 1 + len(K_VALUES[1:]) * DRAWS * len(CONDITIONS)
    keys = {(row["root_id"], row["k"], row["demo_draw"], row["condition"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError(f"Duplicate prepared prompt keys for {variant}")
    feasible = Counter(row["root_id"] for row in rows if row["num_tokens"] <= MAX_TOKENS)
    common = {root for root in roots if feasible[root] == expected}
    complete_families = Counter(ep["family_id"] for ep in zero if ep["root_id"] in common)
    all_families = Counter(ep["family_id"] for ep in zero)
    common = {
        ep["root_id"] for ep in zero if ep["root_id"] in common
        and complete_families[ep["family_id"]] == all_families[ep["family_id"]]
    }
    if not common:
        raise ValueError(f"No fully paired source families retained for {variant}")

    audit = {
        "components": list(components), "n_roots": len(roots), "n_common_roots": len(common),
        "n_source_families": len(all_families),
        "n_common_source_families": len({ep["family_id"] for ep in zero if ep["root_id"] in common}),
        "original_relevant_demos": len(relevant_pool), "support_relevant_demos": len(support),
        "foreign_demo_counts": {key: len(val) for key, val in foreign_pools.items()},
        "unsupported_relevant_demos": unsupported, "matched_source_counts": dict(sampling_counts),
        "n_far_over_context_limit": sum(row["num_tokens"] > MAX_TOKENS for row in rows),
        "max_prepared_tokens": max(row["num_tokens"] for row in rows),
        "common_root_ids": sorted(common), "excluded_root_ids": sorted(roots - common),
        "match_reports": match_reports,
    }
    return zero, [row for row in rows if row["root_id"] in common], audit


def fit_material(snapshot: Path, zero: list[dict], selected: set[str]) -> dict:
    train = evaluation.build_training_episodes_strict(snapshot, k_values=[0], seed=SEED)
    predictor = QueryMaterialBaseline().fit(train)
    scored = [
        evaluation._make_record(ep=ep, p_pred=pred, condition="clean", k=0, demo_draw=0, model_seed=SEED)
        for ep, pred in zip(zero, predictor.predict_proba(zero), strict=True)
    ]
    return {
        "model": "query_material",
        "training_root_counts": dict(sorted(Counter(ep["variant"] for ep in train).items())),
        "training_split": "original snap_v3 positions_train only",
        "all_roots": evaluation._summarize_record_group(scored, n_boot=1000, seed=SEED),
        "common_cohort": evaluation._summarize_record_group(
            [row for row in scored if row["root_id"] in selected], n_boot=1000, seed=SEED,
        ),
        "records": scored,
    }


def prepare(snapshot: Path, composition: Path, output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Preparation output must be empty: {output}")
    dataset_audit_hash = verify_inputs(snapshot, composition)
    tokenizer = evaluation.load_qwen_tokenizer(local_files_only=True)
    audit = {}
    selected = []
    zero = []
    for variant in COMPOSITIONAL_VARIANT_SPECS:
        k0, prompts, report = prepare_variant(composition, snapshot, variant, tokenizer)
        zero.extend(k0)
        selected.extend(prompts)
        audit[variant] = report
        print(f"{variant}: {report['n_common_roots']}/{report['n_roots']} common roots", flush=True)

    material = fit_material(snapshot, zero, {row["root_id"] for row in selected})
    output.mkdir(parents=True, exist_ok=True)
    prompt_path = output / "prompts.jsonl.gz"
    with gzip.GzipFile(filename=str(prompt_path), mode="wb", mtime=0) as handle:
        for row in selected:
            handle.write((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))
    material_path = output / "material_baseline.json"
    material_path.write_text(json.dumps(material, indent=2) + "\n")
    manifest = {
        "single_rule_snapshot_sha256": SNAPSHOT_HASH, "composition_split_sha256": COMPOSITION_HASH,
        "composition_audit_manifest_sha256": dataset_audit_hash,
        "tokenizer_model": MODEL_ID, "tokenizer_revision": REVISION, "notation": "san",
        "seed": SEED, "k_values": K_VALUES, "draws_per_context_condition": DRAWS,
        "conditions_for_k_positive": CONDITIONS, "k0_stored_once_per_root": True,
        "max_tokens": MAX_TOKENS, "matching_tolerance": TOLERANCE,
        "cohort_policy": "all K/draw/condition prompts feasible, then retain complete root families",
        "relevant_demo_policy": "terminal composition test demos on single-demo token support of the two components",
        "foreign_demo_policy": "two single-rule components only, imported from original snap_v3 test demonstration pools",
        "n_prompts": len(selected), "n_common_roots": len({row["root_id"] for row in selected}),
        "files": {path.name: sha256(path) for path in (prompt_path, material_path)},
        "variants": audit,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(selected)} prepared prompts in {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--composition", type=Path, default=DESTINATION)
    parser.add_argument("--output", type=Path, default=DESTINATION.parent / "prepared")
    args = parser.parse_args()
    prepare(args.snapshot, args.composition, args.output)


if __name__ == "__main__":
    main()
