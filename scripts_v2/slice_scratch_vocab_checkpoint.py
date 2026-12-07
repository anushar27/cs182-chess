"""Convert a Scratch weights-only warmup checkpoint for the opt-in BPE ablation.

Usage:
    python -m scripts_v2.slice_scratch_vocab_checkpoint \
        --source runs_v2/long_study/warmup/scratch_seed42/best_weights \
        --scratch-vocab-map results/long-study-vocab/pruning_manifest_309.json \
        --output-dir runs_v2/long_study_vocab/warmup_seed42_pruned

The conversion has no optimizer state. Use its output as --init-weights-dir
for a fresh Scratch phase, with --scratch-vocab-map pointing to the copied map.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import torch

from chess_icl_v2.data.pruned_qwen_bpe import slice_scratch_checkpoint
from chess_icl_v2.models.scratch_qwen2 import ScratchQwen2Classifier


def _weights_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(1 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _source_lineage(weights_path: Path) -> list[dict]:
    local = weights_path.parent
    for candidate in (
        local / "lineage.json",
        local / "training_summary.json",
        local.parent / "training_summary.json",
        local.parent.parent / "training_summary.json",
    ):
        if candidate.is_file():
            lineage = json.loads(candidate.read_text(encoding="utf-8")).get("exposure_lineage")
            if isinstance(lineage, list) and lineage:
                return lineage
    return [{"init_weights_dir": str(local), "source_weights_path": str(weights_path)}]


def convert_scratch_vocab_checkpoint(source: Path, scratch_vocab_map: Path, output_dir: Path) -> dict:
    """Write a CPU-only sliced warmup checkpoint and freeze its map provenance."""
    if output_dir.exists():
        raise FileExistsError(f"Output checkpoint already exists: {output_dir}")
    weights_path = ScratchQwen2Classifier._resolve_weights_file(source).resolve()
    manifest = json.loads(scratch_vocab_map.read_text(encoding="utf-8"))
    source_hash = _weights_hash(weights_path)
    source_lineage = _source_lineage(weights_path)
    payload = torch.load(weights_path, map_location="cpu", weights_only=True, mmap=True)
    converted = slice_scratch_checkpoint(payload, manifest)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".scratch-vocab-", dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "checkpoint"
        staged.mkdir()
        output_weights = staged / ScratchQwen2Classifier.WEIGHTS_FILENAME
        torch.save(converted, output_weights)
        _write_json(staged / ScratchQwen2Classifier.CONFIG_FILENAME, converted["config"])
        _write_json(staged / "scratch_vocab_map.json", manifest)
        _write_json(staged / "lineage.json", {"exposure_lineage": source_lineage})
        receipt = {
            "source_weights_path": str(weights_path),
            "source_weights_sha256": source_hash,
            "source_vocab_size": payload["config"]["vocab_size"],
            "pruned_vocab_size": converted["config"]["vocab_size"],
            "scratch_vocab_map_sha256": converted["token_map_sha256"],
            "pruned_weights_sha256": _weights_hash(output_weights),
        }
        _write_json(staged / "conversion_manifest.json", receipt)
        staged.rename(output_dir)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Scratch warmup weights file or directory")
    parser.add_argument("--scratch-vocab-map", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert_scratch_vocab_checkpoint(args.source, args.scratch_vocab_map, args.output_dir)))


if __name__ == "__main__":
    main()
