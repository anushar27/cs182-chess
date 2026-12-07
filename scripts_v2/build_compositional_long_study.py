"""Build a held-out, R32 chess composition panel on the long-study protocol."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import chess

from chess_icl_v2.data.splits import (
    build_pilot_index,
    filter_roots_radius_two,
    radius_two_audit,
    sample_candidate_pairs_by_family,
)
from chess_icl_v2.rollouts.generator import RULES_VERSION
from chess_icl_v2.variants import COMPOSITIONAL_VARIANTS, get_board
from chess_icl_v2.variants.audit import run_reference_audit
from scripts_v2.build_long_study_data import (
    _sha256_file,
    _stable_int_seed,
    _worker_play_long_game,
    _worker_rollout_long_root,
    _write_jsonl,
)

SEED = 2026120701
POLICY = "terminal_aware_v1"
BUDGET = (2560, 2560, 10240, 3)
MIN_PLY = 8
R = 32
SNAPSHOT = Path("data_v2_2026112501/snapshots/snap_v3")
DESTINATION = Path("results/long-study-composition/data")


def _worker() -> None:
    """Run an isolated serial shard without multiprocessing semaphore allocation."""
    mode, tasks = json.load(sys.stdin)
    fn = {"game": _worker_play_long_game, "rollout": _worker_rollout_long_root}[mode]
    json.dump([fn(tuple(task)) for task in tasks], sys.stdout)


def parallel_map(mode: str, tasks: list[tuple], workers: int) -> list[dict]:
    """Use subprocess shards so the run also works on a host with full /dev/shm."""
    n = min(workers, len(tasks))

    def run_shard(index: int) -> list[dict]:
        result = subprocess.run(
            [sys.executable, "-m", "scripts_v2.build_compositional_long_study", "--worker"],
            input=json.dumps((mode, tasks[index::n])), text=True, capture_output=True,
            check=True,
        )
        return json.loads(result.stdout)

    with ThreadPoolExecutor(max_workers=n) as executor:
        shards = list(executor.map(run_shard, range(n)))
    return [shards[index % n][index // n] for index in range(len(tasks))]


def validate_game(game: dict) -> dict[int, str]:
    """Replay every recorded trajectory and check legal moves and terminal result."""
    board = get_board(game["variant"], fen=game["initial_fen"], seed=game["seed"], blocked=game["blocked_squares"])
    states = {}
    for ply, movestr in enumerate(game["moves"]):
        if board.outcome(claim_draw=True) is not None:
            raise ValueError(f"Continuation past terminal position in {game['game_id']} at ply {ply}")
        states[ply] = board.fen()
        move = chess.Move.from_uci(movestr)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move in {game['game_id']} at ply {ply}: {movestr}")
        board.push(move)
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        raise ValueError(f"No terminal outcome in {game['game_id']}")
    result = "draw" if outcome.winner is None else ("win" if outcome.winner == chess.WHITE else "loss")
    if not game["is_terminal"] or result != game["result"] or outcome.termination.name.lower() != game["termination"]:
        raise ValueError(f"Terminal replay disagrees in {game['game_id']}")
    return states


def generate(args: argparse.Namespace) -> None:
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output must be empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    games = []
    for variant in COMPOSITIONAL_VARIANTS:
        for role, count in (("demo", args.demo_families), ("source", args.source_families)):
            for index in range(count):
                family = f"composition_{variant}_{role}_test_{index:03d}"
                seed = _stable_int_seed(args.seed, "composition", variant, role, index)
                games.append((variant, POLICY, *BUDGET, seed, role == "source", MIN_PLY, family, RULES_VERSION))
    if len({task[6] for task in games}) != len(games):
        raise ValueError("A source and demonstration RNG seed collided")
    records = parallel_map("game", games, args.workers)
    demos = [game for game in records if "states_at_plies" not in game]
    sources = [game for game in records if "states_at_plies" in game]
    print(f"Generated {len(demos)} demonstrations and {len(sources)} independent source games", flush=True)

    reference = run_reference_audit(
        variants=list(COMPOSITIONAL_VARIANTS), trajectories_per_variant=12,
        plies_per_trajectory=16, near_terminal_per_variant=24, seed=args.seed,
    )
    reference_payload = {variant: asdict(result) for variant, result in reference.items()}
    (args.output / "reference_audit.json").write_text(json.dumps(reference_payload, indent=2))
    if any(result.failures for result in reference.values()):
        raise ValueError("Composition rules failed the independent reference audit")

    snapshot_positions = sorted(args.snapshot.glob("*/positions_*.jsonl"))
    snapshot_games = sorted(args.snapshot.glob("*/games_demo_*.jsonl"))
    if not snapshot_positions or not snapshot_games:
        raise ValueError(f"Missing single-rule snapshot positions or demos in {args.snapshot}")
    pilot, pilot_stats = build_pilot_index([*snapshot_positions, *snapshot_games])
    print(f"Indexed {pilot_stats['unique_states_indexed']} single-rule snapshot positions", flush=True)
    kept = {}
    filter_stats = {}
    existing: list[dict] = []
    for variant in COMPOSITIONAL_VARIANTS:
        candidates = sample_candidate_pairs_by_family(
            [game for game in sources if game["variant"] == variant],
            variant_name=variant, seed=_stable_int_seed(args.seed, "root_candidates", variant),
            min_ply=MIN_PLY,
        )
        candidates = [(family, [pair for pair in pairs if len(pair) == 2]) for family, pairs in candidates]
        selected = filter_roots_radius_two(
            {"test": candidates}, demos, pilot_index=pilot, existing_roots_by_split={"test": existing},
        )
        pair_sizes = Counter(root["family_id"] for root in selected["roots_by_split"]["test"])
        roots = [
            root for root in selected["roots_by_split"]["test"]
            if pair_sizes[root["family_id"]] == 2
        ][:2 * args.families]
        if len(roots) != 2 * args.families:
            raise ValueError(f"Only {len(roots)} admissible paired roots for {variant}")
        kept[variant] = roots
        existing.extend(roots)
        filter_stats[variant] = selected["filter_stats"]
    composition_audit = radius_two_audit({"test": existing}, demos, pilot_index=pilot)
    if not composition_audit["passed"]:
        raise ValueError("Composition query isolation audit failed")

    kept_by_source: dict[str, list[dict]] = {}
    for root in existing:
        kept_by_source.setdefault(root["family_id"], []).append(root)
    for game in records:
        states = validate_game(game)
        for root in kept_by_source.get(game["family_id"], []):
            if states[root["ply"]] != root["fen"]:
                raise ValueError(f"Root does not replay from its source family: {root['family_id']}")

    used = {game["family_id"] for game in demos}
    if used & set(kept_by_source):
        raise ValueError("Source families and demonstrations overlap")
    print(f"Audited {len(existing)} roots; starting {len(existing) * R} continuations", flush=True)
    tasks = [
        (
            variant, "test", root, POLICY, R, *BUDGET,
            _stable_int_seed(args.seed, "continuation", variant, root["family_id"], root["ply"]),
            RULES_VERSION, None,
        )
        for variant, roots in kept.items() for root in roots
    ]
    rollout_seeds = [task[9] for task in tasks]
    game_seeds = {game["seed"] for game in records}
    if len(set(rollout_seeds)) != len(tasks) or game_seeds & set(rollout_seeds):
        raise ValueError("A continuation RNG seed collided")
    rolled = parallel_map("rollout", tasks, args.workers)
    unresolved = sum(root["n_unresolved"] for root in rolled)
    if unresolved:
        _write_jsonl(args.output / "censored_roots.jsonl", [root for root in rolled if root["n_unresolved"]])
        raise ValueError(f"Found {unresolved} unresolved continuations")
    for variant in COMPOSITIONAL_VARIANTS:
        _write_jsonl(args.output / variant / "positions_test.jsonl", [root for root in rolled if root["variant"] == variant])
        _write_jsonl(args.output / variant / "games_demo_test.jsonl", [game for game in demos if game["variant"] == variant])
    _write_jsonl(args.output / "source_games.jsonl", [
        {key: val for key, val in game.items() if key != "states_at_plies"}
        for game in sources if game["family_id"] in kept_by_source
    ])
    _write_jsonl(args.output / "rollout_seeds.jsonl", [
        {"root_id": root["root_id"], "seed": seed} for root, seed in zip(rolled, rollout_seeds)
    ])
    manifest = {
        "seed": args.seed, "rules_version": RULES_VERSION, "policy": POLICY, "R": R,
        "rollout_budget": BUDGET, "min_ply": MIN_PLY, "unresolved_continuations": unresolved,
        "total_rollout_plies": sum(root["total_plies"] for root in rolled),
        "extensions_used": sum(root["extensions_used"] for root in rolled),
        "n_games_replayed": len(records), "n_source_families": len(kept_by_source),
        "n_roots": len(rolled), "n_demos": len(demos),
        "components_are_seen_individually_in_all_rule_training": True,
        "historical_snapshot": str(args.snapshot), "historical_radius_two_index": pilot_stats,
        "filter_stats": filter_stats, "composition_radius_two_audit": composition_audit,
        "files": {
            str(path.relative_to(args.output)): _sha256_file(path)
            for path in sorted(args.output.rglob("*.json*"))
        },
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Completed {len(rolled)} audited composition roots with {unresolved} unresolved continuations", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--families", type=int, default=64)
    parser.add_argument("--source-families", type=int, default=88)
    parser.add_argument("--demo-families", type=int, default=64)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        _worker()
    else:
        if args.workers < 1 or args.demo_families < 8 or not 0 < args.families <= args.source_families:
            parser.error("Require positive workers, at least eight demos, and enough source families.")
        generate(args)


if __name__ == "__main__":
    main()
