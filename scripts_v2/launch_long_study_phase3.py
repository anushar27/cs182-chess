"""Launch or resume the Phase 3 ablation jobs using the long-study trainer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts_v2.launch_long_study import LongStudyJob, discover_gpus, select_free_gpus
from scripts_v2.train_long_study import atomic_write_json, resolve_resume_checkpoint, utc_now_iso


SNAPSHOT = ROOT / "data_v2_2026112501/snapshots/snap_v3"
WARMUPS = ROOT / "runs_v2/long_study/warmup"
OUTPUT = ROOT / "results/long-study-phase3"
SNAPSHOT_SPLIT_SHA256 = "04cccaeab8d005b2ca8128d75e96c9e41dde55005076e78439cb892f95548870"


@dataclass(frozen=True)
class Trial:
    study: str
    arch: str
    max_k: int
    seed: int

    @property
    def name(self):
        return f"{self.study}_{self.arch}_k{self.max_k}_s{self.seed}"

    @property
    def selection_steps(self):
        if self.max_k == 8:
            return list(range(8_000, 10_001, 500))
        return list(range(500, 10_001, 500))

    @property
    def eval_ks(self):
        return [0, 4, 8] if self.max_k == 8 else self.train_ks

    @property
    def train_ks(self):
        return [k for k in (0, 1, 2, 4, 8) if k <= self.max_k]


def trials(study, arch):
    if study == "p0":
        return [Trial(study, arch, k, seed) for k in (4, 8) for seed in (123, 456)]
    return [Trial(study, arch, 0, seed) for seed in (42, 123, 456)]


def make_job(trial, root):
    is_qwen = trial.arch == "qwen"
    batch_size = 1 if is_qwen else 4
    val_ks = [str(k) for k in trial.eval_ks]
    return LongStudyJob(
        job_id=trial.name, slot=None, arch=trial.arch, phase="main", exposure="all_rules",
        seed=trial.seed, snapshot_dir=SNAPSHOT, output_dir=root / trial.name,
        max_steps=10_000, eval_interval=500, ckpt_interval=250,
        milestones=[0, 200, 1_000, 2_500, 5_000, 10_000],
        batch_size=batch_size, grad_accum=8 // batch_size,
        length_bucket_multiple=0 if is_qwen else 512, k_values=trial.train_ks,
        init_weights_dir=WARMUPS / f"{trial.arch}_seed{trial.seed}/best_weights",
        extra_args=["--val-k-values", *val_ks],
    )


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def manifest(trial, job):
    return {
        **job.to_manifest_dict(),
        "cmd_resume": job.build_cmd(resume=True),
        "phase3_arm": trial.study,
        "snapshot_split_sha256": SNAPSHOT_SPLIT_SHA256,
        "snapshot_manifest_file_sha256": hashlib.sha256(
            (SNAPSHOT / "snapshot_manifest.json").read_bytes()
        ).hexdigest(),
        "validation": {
            "selection_variants": "all_single",
            "selection_candidates": trial.selection_steps,
            "selection_k_values": trial.eval_ks,
            "test_k_values": [0] if trial.max_k == 0 else [0, 1, 2, 4, 8, 16],
            "num_draws": 5,
            "inference_mode": "canonical_unpadded_batch_size_1",
        },
        "env_policy": {
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1",
        },
    }


def status(job):
    root = job.output_dir
    attempt = read_json(root / "last_dispatch.json")
    heartbeat = read_json(root / "heartbeat.json")
    summary = read_json(root / "training_summary.json")
    live = False
    lock = root / ".worker.lock"
    if lock.exists():
        with lock.open() as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                live = True
    return {
        "job": job.job_id,
        "status": "complete" if summary.get("status") == "completed" else (
            "running" if live else "inactive" if attempt else "unlaunched"
        ),
        "gpu": attempt.get("gpu"), "pid": attempt.get("pid"),
        "step": heartbeat.get("step", 0), "max_steps": job.max_steps,
        "tokens": heartbeat.get("total_tokens", 0),
        "wall_seconds": heartbeat.get("wall_seconds", 0),
        "last_heartbeat": heartbeat.get("timestamp"),
    }


def launch(trial, job, gpu):
    root = job.output_dir
    if not job.init_weights_dir.is_dir():
        raise FileNotFoundError(job.init_weights_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".worker.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"{job.job_id} already has a running worker") from None
        payload = manifest(trial, job)
        prior = read_json(root / "run_manifest.json")
        if prior:
            if {key: prior.get(key) for key in payload} != payload:
                raise ValueError(f"Saved manifest differs from requested config for {job.job_id}")
            if read_json(root / "training_summary.json").get("status") == "completed":
                return status(job)
        else:
            atomic_write_json(root / "run_manifest.json", {**payload, "created_at": utc_now_iso()})

        try:
            checkpoint = resolve_resume_checkpoint(root)
        except FileNotFoundError:
            checkpoint = None
        if checkpoint is None and (root / "train_trace.jsonl").exists():
            raise RuntimeError(f"Existing training trace with no resumable checkpoint for {job.job_id}")
        command = payload["cmd_resume"] if checkpoint is not None else payload["cmd_initial"]
        env = os.environ.copy()
        env.update(payload["env_policy"])
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        with (root / "worker.log").open("a") as log:
            log.write(f"\n{utc_now_iso()} {command!r}\n")
            log.flush()
            worker = subprocess.Popen(
                command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                pass_fds=(lock.fileno(),),
            )
        dispatch = {
            "job": job.job_id, "gpu": gpu, "pid": worker.pid, "started_at": utc_now_iso(),
            "resumed_from": str(checkpoint) if checkpoint is not None else None,
            "command": command, "python": sys.executable, "pythonpath": env.get("PYTHONPATH"),
        }
        atomic_write_json(root / "last_dispatch.json", dispatch)
        with (root / "dispatch_history.jsonl").open("a") as history:
            history.write(json.dumps(dispatch) + "\n")
        return dispatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "launch", "status"))
    parser.add_argument("--study", choices=("p0", "p1"), required=True)
    parser.add_argument("--arch", choices=("qwen", "scratch"), required=True)
    parser.add_argument("--gpu", type=int, nargs="+")
    parser.add_argument("--job", nargs="+", help="Limit to the listed job names, in planned order.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    selected = trials(args.study, args.arch)
    if args.job:
        requested = set(args.job)
        selected = [trial for trial in selected if trial.name in requested]
        if {trial.name for trial in selected} != requested:
            parser.error("Unrecognized job for this study and architecture")
    jobs = [make_job(trial, args.output.resolve()) for trial in selected]
    if args.action == "plan":
        rows = [manifest(trial, job) for trial, job in zip(selected, jobs)]
    elif args.action == "status":
        rows = [status(job) for job in jobs]
    else:
        gpus = args.gpu or []
        if len(gpus) != len(jobs) or len(set(gpus)) != len(gpus):
            parser.error("Specify one distinct physical GPU per job")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and not set(map(str, gpus)).issubset(visible.split(",")):
            parser.error("Requested GPU is outside the current CUDA visibility")
        free = select_free_gpus(discover_gpus(), allowed_gpus=gpus)
        if set(free) != set(gpus):
            parser.error(f"Requested GPUs are busy or unavailable: {sorted(set(gpus) - set(free))}")
        rows = [launch(trial, job, gpu) for trial, job, gpu in zip(selected, jobs, gpus)]
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
