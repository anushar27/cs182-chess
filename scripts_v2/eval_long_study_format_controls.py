"""Replay frozen long-study prompts with numbered and unnumbered SAN controls."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_icl_v2.eval.controls import make_corrupted_trajectory_episodes
from scripts_v2 import eval_long_study as evaluation

DATA = Path("data_v2_2026112501/snapshots/snap_v3")
EVAL = Path("runs_v2/long_study/eval")
OUTPUT = Path("results/long-study-rigor")
CONDITIONS = (
    "clean",
    "raw_shuffle",
    "numbered_clean",
    "numbered_shuffle",
    "numbered_within_turn",
    "numbered_cross_turn",
)
CONTRASTS = (
    ("raw_shuffle_minus_clean", "raw_shuffle", "clean"),
    ("numbered_shuffle_minus_numbered_clean", "numbered_shuffle", "numbered_clean"),
    ("numbering_main_effect", "numbered_clean", "clean"),
    ("numbered_within_turn_minus_numbered_clean", "numbered_within_turn", "numbered_clean"),
    ("numbered_cross_turn_minus_numbered_clean", "numbered_cross_turn", "numbered_clean"),
    ("cross_minus_within_turn", "numbered_cross_turn", "numbered_within_turn"),
)


def stable_hash(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def number_san(moves: list[str], initial_fen: str) -> list[str]:
    """Insert standard movenumber punctuation for White and an initial Black ply."""
    fields = initial_fen.split()
    black = fields[1] == "b"
    turn = int(fields[5])
    numbered = []
    for index, move in enumerate(moves):
        if not black:
            numbered.append(f"{turn}. {move}")
        elif index == 0:
            numbered.append(f"{turn}... {move}")
        else:
            numbered.append(move)
        turn += int(black)
        black = not black
    return numbered


def swap_pair(demo: dict, seed: int, cross_turn: bool) -> list[str]:
    """Swap one unlike pair. Cross-turn swaps use the same side on adjacent turns."""
    moves = list(demo["moves"])
    starts_black = demo["initial_fen"].split()[1] == "b"
    distance = 2 if cross_turn else 1
    pairs = [
        (i, i + distance)
        for i in range(len(moves) - distance)
        if (cross_turn or (i + starts_black) % 2 == 0)
        and moves[i] != moves[i + distance]
    ]
    if pairs:
        i, j = pairs[seed % len(pairs)]
        moves[i], moves[j] = moves[j], moves[i]
    return moves


def number_episode(ep: dict, condition: str, *, draw: int, k: int) -> dict:
    demos = []
    for index, demo in enumerate(ep["demos"]):
        moves = demo["moves"]
        if condition in {"numbered_within_turn", "numbered_cross_turn"}:
            seed = int(stable_hash("single_swap", k, draw, ep["root_id"], index), 16)
            moves = swap_pair(demo, seed, cross_turn=condition == "numbered_cross_turn")
        demos.append({**demo, "moves": number_san(moves, demo["initial_fen"])})
    return {**ep, "demos": demos}


def prepare_cases(data_dir: Path, families: int, draws: int, seed: int) -> dict:
    variants = evaluation.discover_variants(data_dir, split="test")
    family_ids = {}
    for variant in variants:
        positions = evaluation.load_split_positions(data_dir, variant=variant, split="test")
        members = {position["family_id"] for position in positions}
        family_ids[variant] = sorted(members, key=lambda f: stable_hash("format_pilot", f))[:families]
    keep = {variant: set(families) for variant, families in family_ids.items()}

    # Build in the original full-cohort order before filtering. This retains both
    # the clean draw RNG stream and the raw-shuffle RNG stream across all variants.
    cached_san = {}
    cases = []
    for k in (4, 8):
        for draw in range(draws):
            clean = []
            for variant in variants:
                episodes = evaluation.build_long_study_episodes(
                    data_dir=data_dir, variant=variant, split="test",
                    k=k, draw_seed=draw, notation="uci",
                )
                for ep in episodes:
                    san_demos = []
                    for demo in ep["demos"]:
                        key = (variant, demo["game_id"])
                        if key not in cached_san:
                            cached_san[key] = evaluation.prepare_demo_for_notation(
                                demo, variant, "san",
                            )
                        san_demos.append(cached_san[key])
                    clean.append({**ep, "demos": san_demos})
            shuffled = make_corrupted_trajectory_episodes(
                clean, seed=seed + k * 1000 + draw, mode="shuffled",
            )
            for original, raw in zip(clean, shuffled):
                if original["family_id"] not in keep[original["variant"]]:
                    continue
                cases.append({
                    "k": k, "draw": draw, "clean": original, "raw_shuffle": raw,
                })
    return {
        "snapshot_sha256": evaluation.compute_snapshot_sha256(data_dir),
        "family_ids": family_ids,
        "draws": draws,
        "seed": seed,
        "cases": cases,
    }


def archive_metadata(slot: int, k: int, requested: set[tuple]) -> tuple[dict, dict]:
    base = EVAL / f"eval_test_slot{slot}.json"
    archive = base if k == 4 and base.exists() else EVAL / f"eval_test_k8_slot{slot}.json"
    with archive.open() as file:
        payload = json.load(file)
    records = {}
    for row in payload["per_root_predictions"]:
        key = (row["root_id"], row["demo_draw"], row["condition"])
        if row["k"] == k and key in requested:
            records[key] = (row["input_ids_sha256"], row["p_pred"])
    if set(records) != requested:
        raise ValueError(f"Archive is missing selected rows in {archive}")
    return payload["metadata"], records


def summarize(rows: list[dict], draws: int, n_boot: int) -> list[dict]:
    grouped = defaultdict(list)
    regimes = evaluation._partition_variants_by_regime(sorted({r["variant"] for r in rows}))
    for row in rows:
        grouped[row["k"], row["variant"]].append(row)
    rng = np.random.default_rng(42)
    summary = []
    for k in sorted({row["k"] for row in rows}):
        draw_indices = rng.integers(draws, size=(n_boot, draws))
        conv = {}
        for (rk, variant), subset in grouped.items():
            if rk != k:
                continue
            roots = sorted({r["root_id"] for r in subset})
            root_index = {root: i for i, root in enumerate(roots)}
            families = defaultdict(set)
            values = np.full((len(CONDITIONS), draws, len(roots)), np.nan)
            for row in subset:
                i = root_index[row["root_id"]]
                families[row["family_id"]].add(i)
                values[CONDITIONS.index(row["condition"]), row["demo_draw"], i] = row["nll"]
            if not np.isfinite(values).all():
                raise ValueError(f"Incomplete paired data for {variant}, K={k}")
            family_roots = [sorted(families[key]) for key in sorted(families)]
            sampled = rng.integers(len(family_roots), size=(n_boot, len(family_roots)))
            weights = np.zeros((n_boot, len(roots)))
            for family, members in enumerate(family_roots):
                weights[:, members] = np.count_nonzero(sampled == family, axis=1)[:, None]
            weights /= weights.sum(axis=1, keepdims=True)
            boot_draw_mean = values[:, draw_indices, :].mean(axis=2)
            boot = np.einsum("cbr,br->cb", boot_draw_mean, weights)
            conv[variant] = (values.mean(axis=(1, 2)), boot, len(roots), len(family_roots))
        groups = {group: entry["variants"] for group, entry in regimes.items()}
        groups.update({variant: [variant] for variant in conv})
        for group, variants in groups.items():
            available = [conv[v] for v in variants if v in conv]
            if not available:
                continue
            point = np.mean([v[0] for v in available], axis=0)
            boot = np.mean([v[1] for v in available], axis=0)
            estimates = []
            contrasts = [
                (name, boot[CONDITIONS.index(a)] - boot[CONDITIONS.index(b)],
                 point[CONDITIONS.index(a)] - point[CONDITIONS.index(b)])
                for name, a, b in CONTRASTS
            ]
            raw = next(x for x in contrasts if x[0] == "raw_shuffle_minus_clean")
            numbered = next(x for x in contrasts if x[0] == "numbered_shuffle_minus_numbered_clean")
            contrasts.append(("numbering_by_shuffle_interaction", numbered[1] - raw[1], numbered[2] - raw[2]))
            for name, distribution, estimate in contrasts:
                estimates.append({
                    "contrast": name, "nll_delta": float(estimate),
                    "ci95": np.quantile(distribution, (0.025, 0.975)).tolist(),
                })
            summary.append({
                "k": k, "group": group,
                "roots": sum(v[2] for v in available), "families": sum(v[3] for v in available),
                "nll": dict(zip(CONDITIONS, point.tolist())), "contrasts": estimates,
            })
    return summary


def write_result(output: Path, payload: dict) -> None:
    temporary = output.with_suffix(".tmp.gz")
    with gzip.open(temporary, "wt") as file:
        json.dump(payload, file, separators=(",", ":"))
    temporary.replace(output)


def run_inference(
    panel: dict, slot: int, gpu: int, n_boot: int, output: Path, shard: int, shards: int,
) -> None:
    cases_by_k = {k: [case for case in panel["cases"] if case["k"] == k] for k in (4, 8)}
    archived = {}
    for k, cases in cases_by_k.items():
        requested = {
            (case["clean"]["root_id"], case["draw"], condition)
            for case in cases for condition in ("clean", "corrupted_trajectories")
        }
        metadata, archived[k] = archive_metadata(slot, k, requested)
        if panel["seed"] != metadata["seed"] or panel["snapshot_sha256"] != metadata["snapshot_sha256"]:
            raise ValueError("Panel snapshot/seed does not match frozen evidence")
        if k == 4:
            selected = metadata
        elif metadata["selected_checkpoint_sha256"] != selected["selected_checkpoint_sha256"]:
            raise ValueError("K4 and K8 archives selected different checkpoints")
    path = Path(selected["selected_checkpoint_path"])
    checkpoint_hash = evaluation.compute_checkpoint_sha256(path)
    if checkpoint_hash != selected["selected_checkpoint_sha256"]:
        raise ValueError(f"Frozen checkpoint hash mismatch at {path}")

    evaluation.set_global_seed(panel["seed"])
    device = evaluation.resolve_device(gpu)
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Canonical diagnostic requires a BF16-capable GPU")
    tokenizer = evaluation.load_qwen_tokenizer(local_files_only=True)
    model = evaluation._default_model_loader(path, tokenizer=tokenizer, model_path=None, device=device)
    predictor = evaluation.CanonicalQwenPredictor(
        model=model, tokenizer=tokenizer, model_sha256=checkpoint_hash,
        notation="san", max_seq_len=selected["exclusions"]["max_seq_len"], device=device,
    )
    predictor.formatter.strict_no_trim = True
    first = panel["cases"][0]["clean"]
    prompt = predictor.formatter.format_prompt(
        first["demos"], {"fen": first["query_fen"], "blocked_squares": first["blocked_squares"]},
    )
    determinism = predictor.verify_uncached_repeat_determinism([prompt])
    print(f"Slot {slot} loaded {path}; scoring {len(panel['cases']) * len(CONDITIONS)} prompts", flush=True)
    rows = []
    max_replay_difference = 0.0
    for index, case in enumerate(panel["cases"], 1):
        k, draw = case["k"], case["draw"]
        clean, raw = case["clean"], case["raw_shuffle"]
        variants = [clean, raw] + [
            number_episode(raw if condition == "numbered_shuffle" else clean, condition, draw=draw, k=k)
            for condition in CONDITIONS[2:]
        ]
        for condition, ep in zip(CONDITIONS, variants):
            pred = predictor.predict_episode(ep)
            record = evaluation._make_record(
                ep=ep, p_pred=pred["p_pred"], condition=condition, k=k,
                demo_draw=draw, model_seed=selected["model_seed"], pred_meta=pred,
            )
            old_condition = {"clean": "clean", "raw_shuffle": "corrupted_trajectories"}.get(condition)
            if old_condition is not None:
                old_hash, old_prob = archived[k][ep["root_id"], draw, old_condition]
                if pred["input_ids_sha256"] != old_hash:
                    raise RuntimeError(f"Input replay mismatch for slot {slot} {ep['root_id']} K={k} draw={draw} {condition}")
                max_replay_difference = max(
                    max_replay_difference, float(np.max(np.abs(pred["p_pred"] - old_prob))),
                )
            rows.append(record)
        if index % 25 == 0:
            print(f"Slot {slot}: {index}/{len(panel['cases'])} paired prompt sets", flush=True)

    result = {
        "metadata": {
            "slot": slot, "checkpoint_path": str(path), "checkpoint_sha256": checkpoint_hash,
            "snapshot_sha256": panel["snapshot_sha256"], "family_ids": panel["family_ids"],
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(device), "draws": panel["draws"],
            "inference_mode": "canonical unpadded batch size 1",
            "determinism": determinism, "max_archived_probability_difference": max_replay_difference,
            "archived_clean_and_raw_token_ids_verified": True, "bootstrap_replicates": n_boot,
            "shard": shard, "shards": shards,
        },
        "summary": summarize(rows, panel["draws"], n_boot) if shards == 1 else [],
        "per_root_predictions": rows,
    }
    write_result(output, result)


def merge_shards(output_dir: Path, slot: int, shards: int, n_boot: int, panel: dict) -> None:
    rows = []
    metadata = []
    for shard in range(shards):
        path = output_dir / f"format_slot{slot}_shard{shard}-of-{shards}.json.gz"
        with gzip.open(path, "rt") as file:
            result = json.load(file)
        meta = result["metadata"]
        if meta["shard"] != shard or meta["shards"] != shards or meta["slot"] != slot:
            raise ValueError(f"Mismatched shard metadata in {path}")
        metadata.append(meta)
        rows.extend(result["per_root_predictions"])
    for key in ("checkpoint_sha256", "snapshot_sha256", "family_ids", "torch", "transformers", "draws"):
        if any(meta[key] != metadata[0][key] for meta in metadata[1:]):
            raise ValueError(f"Shards disagree on {key}")
    actual = {
        (row["root_id"], row["k"], row["demo_draw"], row["condition"]) for row in rows
    }
    expected = {
        (case["clean"]["root_id"], case["k"], case["draw"], condition)
        for case in panel["cases"] for condition in CONDITIONS
    }
    if len(actual) != len(rows) or actual != expected:
        raise ValueError("Merged rows have duplicate keys or incomplete paired coverage")
    combined_metadata = {key: value for key, value in metadata[0].items() if key not in {"shard", "determinism"}}
    combined_metadata["determinism_by_shard"] = [meta["determinism"] for meta in metadata]
    combined_metadata["max_archived_probability_difference"] = max(
        meta["max_archived_probability_difference"] for meta in metadata
    )
    write_result(output_dir / f"format_slot{slot}.json.gz", {
        "metadata": combined_metadata,
        "summary": summarize(rows, metadata[0]["draws"], n_boot),
        "per_root_predictions": rows,
    })


def export_contrasts(output_dir: Path) -> None:
    columns = ("slot", "group", "k", "contrast", "nll_delta", "ci95_low", "ci95_high", "roots", "families")
    rows = []
    for slot in range(6, 10):
        with gzip.open(output_dir / f"format_slot{slot}.json.gz", "rt") as file:
            result = json.load(file)
        for group in result["summary"]:
            for contrast in group["contrasts"]:
                low, high = contrast["ci95"]
                rows.append((
                    slot, group["group"], group["k"], contrast["contrast"], contrast["nll_delta"],
                    low, high, group["roots"], group["families"],
                ))
    with (output_dir / "format_contrasts.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--families", type=int, default=4)
    parser.add_argument("--draws", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--slot", type=int, choices=range(6, 10))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--export-summary", action="store_true")
    args = parser.parse_args()
    if not args.prepare and args.slot is None and not args.export_summary:
        parser.error("Supply --prepare, --slot, or --export-summary.")
    if args.families < 1 or args.n_boot < 1:
        parser.error("Families and bootstrap replicates must be positive.")
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("Shard index must be within the specified shard count.")
    if args.merge and (args.slot is None or args.shards < 2):
        parser.error("Merging requires a slot and multiple shards.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel_path = args.output_dir / "format_control_panel.json.gz"
    if args.prepare:
        panel = prepare_cases(args.data, args.families, args.draws, seed=42)
        with gzip.open(panel_path.with_suffix(".tmp.gz"), "wt") as file:
            json.dump(panel, file, separators=(",", ":"))
        panel_path.with_suffix(".tmp.gz").replace(panel_path)
        print(f"Prepared {len(panel['cases'])} root/draw/K prompt sets in {panel_path}", flush=True)
    if args.slot is not None:
        with gzip.open(panel_path, "rt") as file:
            panel = json.load(file)
        if args.merge:
            merge_shards(args.output_dir, args.slot, args.shards, args.n_boot, panel)
        else:
            name = f"format_slot{args.slot}"
            if args.shards > 1:
                name += f"_shard{args.shard}-of-{args.shards}"
            panel["cases"] = panel["cases"][args.shard::args.shards]
            run_inference(
                panel, args.slot, args.gpu, args.n_boot,
                args.output_dir / f"{name}.json.gz", args.shard, args.shards,
            )

    if args.export_summary:
        export_contrasts(args.output_dir)


if __name__ == "__main__":
    main()
