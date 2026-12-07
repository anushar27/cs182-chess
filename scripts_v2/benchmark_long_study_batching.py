"""Benchmark production training layouts on identical snap_v3 episode windows."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data_v2_2026112501/snapshots/snap_v3"
WARMUPS = ROOT / "runs_v2/long_study/warmup"
EPISODES_PER_UPDATE = 8


def training_command(args, batch_size, weights, output):
    bucket = 0 if batch_size == 1 else args.bucket_multiple
    return [
        sys.executable, str(ROOT / "scripts_v2/train_long_study.py"),
        "--arch", args.arch, "--phase", "main", "--exposure", "all_rules",
        "--seed", str(args.seed), "--snapshot-dir", str(args.snapshot.resolve()),
        "--init-weights-dir", str(weights), "--output-dir", str(output),
        "--gpu", str(args.gpu), "--max-steps", "10000", "--stop-at-step", str(args.steps),
        "--batch-size", str(batch_size), "--grad-accum", str(EPISODES_PER_UPDATE // batch_size),
        "--length-bucket-multiple", str(bucket), "--eval-interval", "0",
        "--ckpt-interval", "0", "--milestones", "--val-roots-per-variant", "2",
        "--val-k-values", "0", "--k-values", *map(str, args.k_values),
    ]


def load_trace(directory, steps, batch_size):
    with (directory / "train_trace.jsonl").open() as stream:
        trace = [json.loads(line) for line in stream]
    if [row["step"] for row in trace] != list(range(1, steps + 1)):
        raise ValueError("Trainer did not complete every requested update")
    for row in trace:
        inputs = zip(row["input_hashes"], row["variants"], row["k_values"], strict=True)
        shapes = row["microbatch_shapes"]
        if (len(list(inputs)) != EPISODES_PER_UPDATE
                or row["total_episodes"] != row["step"] * EPISODES_PER_UPDATE
                or len(shapes) != EPISODES_PER_UPDATE // batch_size
                or any(b != batch_size or length <= 0 for b, length in shapes)
                or row["tokens_this_step"] <= 0
                or row["padded_tokens_this_step"] != sum(b * length for b, length in shapes)
                or row["padded_tokens_this_step"] < row["tokens_this_step"]
                or not math.isfinite(row["train_loss"])
                or not math.isfinite(row["step_seconds"])
                or row["step_seconds"] <= 0):
            raise ValueError(f"Invalid training trace at step {row['step']}")
    return trace


def comparable_trace(trace):
    return [
        (
            row["lr"], row["tokens_this_step"],
            sorted(zip(row["input_hashes"], row["variants"], row["k_values"], strict=True)),
        )
        for row in trace
    ]


def measurement(trace, summary, warmup):
    measured = trace[warmup:]
    tokens = sum(row["tokens_this_step"] for row in measured)
    slots = sum(row["padded_tokens_this_step"] for row in measured)
    seconds = sum(row["step_seconds"] for row in measured)
    return {
        "measured_updates": len(measured),
        "seconds": seconds,
        "real_tokens": tokens,
        "padded_token_slots_including_real": slots,
        "padding_fraction": (slots - tokens) / slots,
        "real_tokens_per_second": tokens / seconds,
        "updates_per_second": len(measured) / seconds,
        "mean_training_loss": sum(row["train_loss"] for row in measured) / len(measured),
        "peak_allocated_vram_mib": summary["peak_vram_mb"],
        "checkpoint_hashes": summary["hashes"],
        "run_config": summary["run_config"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("qwen", "scratch"), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k-values", type=int, nargs="+", default=(0, 1, 2, 4, 8))
    parser.add_argument("--batch-sizes", type=int, nargs="+", choices=(1, 2, 4, 8), default=(1, 4, 8))
    parser.add_argument("--bucket-multiple", type=int, default=512)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/long-study-phase2/benchmark")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.warmup < args.steps < 10_000 or args.bucket_multiple <= 0 or args.gpu < 0:
        parser.error("Expected 0 ≤ warmup < steps < 10000, a positive bucket multiple, and a CUDA device")
    if 1 not in args.batch_sizes or len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error("Provide distinct batch sizes including the batch-size-1 baseline")
    weights = (args.weights or WARMUPS / f"{args.arch}_seed{args.seed}/best_weights").resolve()
    if not weights.is_dir():
        parser.error(f"Initial weights directory does not exist: {weights}")
    out = args.out_dir.resolve() / args.arch
    layouts = sorted(args.batch_sizes)
    if args.dry_run:
        for batch_size in layouts:
            print(shlex.join(training_command(args, batch_size, weights, out / f"bs{batch_size}/work")))
        return

    env = os.environ.copy()
    for key, value in {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1",
    }.items():
        env.setdefault(key, value)
    check_device = (
        "import json, sys, torch, transformers; "
        "i=int(sys.argv[1]); assert torch.cuda.is_available() and i<torch.cuda.device_count(); "
        "print(json.dumps(dict(device=torch.cuda.get_device_name(i), "
        "torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda)))"
    )
    runtime = json.loads(subprocess.check_output(
        [sys.executable, "-c", check_device, str(args.gpu)], text=True, env=env
    ))
    out.mkdir(parents=True, exist_ok=False)
    reference_trace = reference_hashes = reference_rate = None
    cases = []
    for batch_size in layouts:
        case = out / f"bs{batch_size}"
        case.mkdir()
        print(f"{args.arch} CUDA device {args.gpu}, batch size {batch_size}", flush=True)
        with tempfile.TemporaryDirectory(dir=case, prefix="work-") as work:
            command = training_command(args, batch_size, weights, Path(work))
            with (case / "train.log").open("w") as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            for name in ("train_trace.jsonl", "training_summary.json", "heartbeat.json"):
                source = Path(work) / name
                if source.is_file():
                    shutil.copyfile(source, case / name)

        records = {
            "batch_size": batch_size, "gradient_accumulation": EPISODES_PER_UPDATE // batch_size,
            "return_code": result.returncode, "command": command, "log": str(case / "train.log"),
        }
        if result.returncode:
            records["status"] = "failed"
            print(f"Training failed. See {records['log']}", flush=True)
        else:
            trace = load_trace(case, args.steps, batch_size)
            summary = json.loads((case / "training_summary.json").read_text())
            records.update(measurement(trace, summary, args.warmup))
            signature = comparable_trace(trace)
            if batch_size == 1:
                reference_trace, reference_hashes = signature, summary["hashes"]
                reference_rate = records["real_tokens_per_second"]
            records["matched_to_baseline"] = signature == reference_trace and summary["hashes"] == reference_hashes
            records["status"] = "completed" if records["matched_to_baseline"] else "unmatched"
            if records["matched_to_baseline"]:
                records["relative_to_baseline"] = records["real_tokens_per_second"] / reference_rate
            print(json.dumps({key: records[key] for key in (
                "status", "real_tokens_per_second", "peak_allocated_vram_mib", "padding_fraction"
            )}), flush=True)
        cases.append(records)
        (out / "benchmark.json").write_text(json.dumps({
            "arch": args.arch, "cuda_device_index": args.gpu, "runtime": runtime,
            "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
            "initial_weights": str(weights), "warmup_updates": args.warmup, "cases": cases,
        }, indent=2) + "\n")
        if batch_size == 1 and result.returncode:
            sys.exit(result.returncode)


if __name__ == "__main__":
    main()
