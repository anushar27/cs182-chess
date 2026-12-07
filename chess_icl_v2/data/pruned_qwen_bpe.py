"""Map fixed Qwen BPE IDs to a smaller Scratch-only input embedding."""

from __future__ import annotations

from collections import Counter
from itertools import islice, product
import hashlib
import json
from numbers import Integral
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch

from .long_study_sampler import _uci_to_san_if_needed
from .tokenizer_v2 import PROMO_PIECES, PROMO_RANK_PAIRS, SQUARES_A1_H8
from ..models.qwen_model import (
    MODEL_ID,
    REVISION,
    QwenPromptFormatter,
    STANDARD_INITIAL_FEN,
    load_qwen_tokenizer,
)
from ..models.scratch_qwen2 import SCRATCH_QWEN2_VOCAB_SIZE

EMBEDDING_KEY = "backbone.embed_tokens.weight"
GRAMMAR_ID = "qwen_chess_san_uci_fallback_v1"
SCHEMA_VERSION = 1
SPECIAL_IDS = ("pad_token_id", "eos_token_id", "bos_token_id", "unk_token_id")


class UnknownQwenBPETokenError(ValueError):
    """The original tokenizer emitted an ID outside the frozen embedding map."""


def _json_hash(data: Any) -> str:
    canonical = json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _tokenizer_hash(tokenizer: Any) -> str:
    if not tokenizer.is_fast:
        raise ValueError("Qwen BPE pruning requires the pinned fast tokenizer")
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    # These per-call settings can change on the same immutable vocabulary.
    backend.pop("padding", None)
    backend.pop("truncation", None)
    return _json_hash({
        "backend": backend,
        "special_ids": {name: getattr(tokenizer, name) for name in SPECIAL_IDS},
    })


def _map_hash(old_ids: tuple[int, ...], tokenizer_sha256: str, source_rows: int) -> str:
    return _json_hash({
        "revision": REVISION, "tokenizer_sha256": tokenizer_sha256,
        "source_embedding_rows": source_rows, "old_token_ids": old_ids,
    })


def _verified_ids(manifest: Mapping[str, Any]) -> tuple[int, ...]:
    if (
        manifest["schema_version"] != SCHEMA_VERSION
        or manifest["grammar_id"] != GRAMMAR_ID
        or manifest["tokenizer_model"] != MODEL_ID
        or manifest["tokenizer_revision"] != REVISION
    ):
        raise ValueError("Unsupported pruning manifest or Qwen tokenizer revision")
    old_ids = tuple(manifest["old_token_ids"])
    source_rows = manifest["source_embedding_rows"]
    if (
        type(source_rows) is not int or source_rows < 1
        or not old_ids or any(type(token) is not int for token in old_ids)
        or tuple(sorted(set(old_ids))) != old_ids
        or old_ids[0] < 0 or old_ids[-1] >= source_rows
    ):
        raise ValueError("Pruning IDs must be sorted, unique, and within the source embedding")
    if manifest["token_map_sha256"] != _map_hash(old_ids, manifest["tokenizer_sha256"], source_rows):
        raise ValueError("Pruning manifest token map hash mismatch")
    return old_ids


def _token_batches(tokenizer: Any, prompts: Iterable[str]) -> Iterable[list[int]]:
    iterator = iter(prompts)
    while batch := list(islice(iterator, 256)):
        yield from tokenizer(
            batch, add_special_tokens=True, padding=False, truncation=False,
        )["input_ids"]


def _san_uci_words() -> Iterable[str]:
    squares = SQUARES_A1_H8
    # Allow a syntactic superset of SAN; the simulator still determines legality.
    san_origins = ("", *"abcdefgh", *"12345678", *squares)
    for piece, origin, capture, destination, suffix in product(
        "KQRBN", san_origins, ("", "x"), squares, ("", "+", "#"),
    ):
        yield f"{piece}{origin}{capture}{destination}{suffix}"
    for origin, destination, promotion, suffix in product(
        ("", *(f"{file}x" for file in "abcdefgh")),
        squares, ("", "=Q", "=R", "=B", "=N", "=K"), ("", "+", "#"),
    ):
        yield f"{origin}{destination}{promotion}{suffix}"
    for castle, suffix in product(("O-O", "O-O-O"), ("", "+", "#")):
        yield castle + suffix
    for origin, destination in product(squares, repeat=2):
        yield origin + destination
        if (origin[1], destination[1]) in PROMO_RANK_PAIRS:
            for piece in PROMO_PIECES:
                yield origin + destination + piece


def _grammar_prompts(formatter: QwenPromptFormatter) -> Iterable[str]:
    query = {"fen": STANDARD_INITIAL_FEN}
    demo = {"initial_fen": STANDARD_INITIAL_FEN, "moves": ["e4", "e5"], "outcome": "win"}
    yield from ("[Demo]", "[Query]", "[", "]", "\n", "\n\n")
    yield formatter.format_prompt([], query)
    for first, second in product(("win", "draw", "loss"), repeat=2):
        yield formatter.format_prompt([{**demo, "outcome": first}, {**demo, "outcome": second}], query)
    # Exercise board syntax and en-passant/castling formats independently of observed train positions.
    for flags in product((False, True), repeat=4):
        castle = "".join(flag for flag, enabled in zip("KQkq", flags, strict=True) if enabled) or "-"
        for side, ep in product("wb", ("-", *SQUARES_A1_H8)):
            yield formatter.format_prompt([], {"fen": f"8/8/8/8/8/8/8/8 {side} {castle} {ep}"})
    for piece in "PNBRQKpnbrqkX":
        for fill in product((False, True), repeat=8):
            row = "".join(piece if occupied else "1" for occupied in fill)
            yield formatter.format_prompt([], {"fen": f"{row}/8/8/8/8/8/8/{row} w - -"})
    # SAN and UCI fallback at a move boundary and directly before the outcome line.
    for word in _san_uci_words():
        yield f"Moves (san): {word} e4\nOutcome (White): win"
        yield f"Moves (san): e4 {word}\nOutcome (White): win"
    for number in range(1, 2049):
        yield f"Moves (san): {number}. e4 e5 {number + 1}. Nf3\nOutcome (White): win"
        yield f"Moves (san): {number}... e5\nOutcome (White): win"


def _train_prompts(
    snapshot_dir: Path, formatter: QwenPromptFormatter, files: dict[str, dict],
) -> Iterable[str]:
    query = {"fen": STANDARD_INITIAL_FEN}
    neighbor_demo = {"initial_fen": STANDARD_INITIAL_FEN, "moves": ["e4", "e5"], "outcome": "draw"}
    for directory in sorted(entry for entry in snapshot_dir.iterdir() if entry.is_dir()):
        paths = [directory / name for name in ("positions_train.jsonl", "games_demo_train.jsonl")]
        if not any(path.exists() for path in paths):
            continue
        if not all(path.is_file() for path in paths):
            raise ValueError(f"Incomplete original train split for {directory.name}")
        for path in paths:
            digest = hashlib.sha256()
            n_records = 0
            with path.open("rb") as handle:
                for line in handle:
                    digest.update(line)
                    if not line.strip():
                        continue
                    n_records += 1
                    record = json.loads(line)
                    if path.name == "positions_train.jsonl":
                        state = {"fen": record["fen"], "blocked_squares": record.get("blocked_squares")}
                        yield formatter.format_prompt([], state)
                    else:
                        demo = _uci_to_san_if_needed(record, directory.name, "san")
                        yield formatter.format_prompt([demo, neighbor_demo], query)
            files[path.relative_to(snapshot_dir).as_posix()] = {
                "sha256": digest.hexdigest(), "records": n_records,
            }


def build_qwen_bpe_pruning_manifest(tokenizer: Any, snapshot_dir: Path) -> dict[str, Any]:
    """Build the train + fixed-grammar ID map without reading val/test split files."""
    tokenizer_sha256 = _tokenizer_hash(tokenizer)
    if tokenizer_sha256 != _tokenizer_hash(load_qwen_tokenizer(local_files_only=True)):
        raise ValueError("Tokenizer does not match the pinned Qwen2.5 BPE revision")
    formatter = QwenPromptFormatter(notation="san", max_length=None)
    files: dict[str, dict] = {}
    training_prompts = _train_prompts(Path(snapshot_dir), formatter, files)
    train_ids = {token for ids in _token_batches(tokenizer, training_prompts) for token in ids}
    if not files:
        raise ValueError("No original training split files were found")
    grammar_ids = {token for ids in _token_batches(tokenizer, _grammar_prompts(formatter)) for token in ids}
    special_ids = set(tokenizer.all_special_ids)
    special_ids.update(
        token for name in SPECIAL_IDS if (token := getattr(tokenizer, name)) is not None
    )
    old_ids = tuple(sorted(train_ids | grammar_ids | special_ids))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "grammar_id": GRAMMAR_ID,
        "tokenizer_model": MODEL_ID,
        "tokenizer_revision": REVISION,
        "tokenizer_sha256": tokenizer_sha256,
        "source_embedding_rows": SCRATCH_QWEN2_VOCAB_SIZE,
        "old_token_ids": list(old_ids),
        "token_map_sha256": _map_hash(old_ids, tokenizer_sha256, SCRATCH_QWEN2_VOCAB_SIZE),
        "training_files": files,
        "n_train_token_ids": len(train_ids),
        "n_grammar_token_ids": len(grammar_ids),
        "n_special_token_ids": len(special_ids),
    }
    _verified_ids(manifest)
    return manifest


class PrunedQwenBPETokenizer:
    """Preserve Qwen fast tokenization while replacing only returned input IDs.

    Masks, offsets, and sequence lengths from __call__ are unchanged. The original
    fast tokenizer's low-level Encoding objects still describe the original IDs.
    """

    def __init__(self, tokenizer: Any, manifest: Mapping[str, Any]) -> None:
        if _tokenizer_hash(tokenizer) != manifest["tokenizer_sha256"]:
            raise ValueError("Original Qwen tokenizer differs from the pruning manifest")
        self._base = tokenizer
        self.old_token_ids = _verified_ids(manifest)
        self.token_map_sha256 = manifest["token_map_sha256"]
        self.tokenizer_revision = manifest["tokenizer_revision"]
        self._id_map = {old: dense for dense, old in enumerate(self.old_token_ids)}
        self.vocab_size = len(self.old_token_ids)
        self.is_fast = tokenizer.is_fast
        self.all_special_ids = [self._remap(old) for old in tokenizer.all_special_ids]
        self.pad_token_id = self._special_id("pad_token_id")
        self.eos_token_id = self._special_id("eos_token_id")
        self.bos_token_id = self._special_id("bos_token_id")
        self.unk_token_id = self._special_id("unk_token_id")

    def _special_id(self, name: str) -> int | None:
        old_id = getattr(self._base, name)
        return self._remap(old_id) if old_id is not None else None

    @property
    def padding_side(self) -> str:
        return self._base.padding_side

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return {
            token: self._id_map[old] for token, old in self._base.get_vocab().items()
            if old in self._id_map
        }

    def _remap(self, ids: Any) -> Any:
        if isinstance(ids, Integral) and not isinstance(ids, bool):
            if ids not in self._id_map:
                raise UnknownQwenBPETokenError(f"Original Qwen token ID {ids} is outside the frozen map")
            return self._id_map[int(ids)]
        if isinstance(ids, list):
            return [self._remap(item) for item in ids]
        if isinstance(ids, torch.Tensor):
            mapped = self._remap(ids.reshape(-1).tolist())
            return ids.new_tensor(mapped).reshape(ids.shape)
        if isinstance(ids, np.ndarray):
            mapped = self._remap(ids.reshape(-1).tolist())
            return np.asarray(mapped, dtype=ids.dtype).reshape(ids.shape)
        raise TypeError(f"Unsupported Qwen input ID container: {type(ids)!r}")

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        return self._remap(self._base.encode(*args, **kwargs))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        result = self._base(*args, **kwargs)
        if "input_ids" not in result:
            raise ValueError("Pruned Qwen BPE requires text input with input_ids")
        result["input_ids"] = self._remap(result["input_ids"])
        if "labels" in result:
            result["labels"] = self._remap(result["labels"])
        return result


def bind_scratch_vocab_map(tokenizer: Any, map_path: Path | None, *, arch: str) -> Any:
    """Apply an explicitly supplied vocabulary map to the Scratch tokenizer."""
    if map_path is None:
        if isinstance(tokenizer, PrunedQwenBPETokenizer):
            raise ValueError("A pruned tokenizer requires --scratch-vocab-map")
        return tokenizer
    if arch != "scratch":
        raise ValueError("--scratch-vocab-map is only supported for Scratch")
    manifest = json.loads(Path(map_path).read_text(encoding="utf-8"))
    if isinstance(tokenizer, PrunedQwenBPETokenizer):
        _verified_ids(manifest)
        if tokenizer.token_map_sha256 != manifest["token_map_sha256"]:
            raise ValueError("Scratch tokenizer does not match the supplied vocabulary map")
        return tokenizer
    return PrunedQwenBPETokenizer(tokenizer, manifest)


def audit_qwen_bpe_coverage(
    tokenizer: Any, manifest: Mapping[str, Any], prompts: Iterable[str],
) -> dict[str, Any]:
    """Measure OOV on frozen prompts without fitting or extending the map."""
    if _tokenizer_hash(tokenizer) != manifest["tokenizer_sha256"]:
        raise ValueError("Original Qwen tokenizer differs from the pruning manifest")
    keep = set(_verified_ids(manifest))
    missing: Counter[int] = Counter()
    n_prompts = n_oov_prompts = 0
    for ids in _token_batches(tokenizer, prompts):
        n_prompts += 1
        unseen = [token for token in ids if token not in keep]
        n_oov_prompts += bool(unseen)
        missing.update(unseen)
    return {
        "n_prompts": n_prompts, "n_oov_prompts": n_oov_prompts,
        "missing_token_id_counts": dict(sorted(missing.items())),
        "token_map_sha256": manifest["token_map_sha256"],
    }


def slice_scratch_checkpoint(payload: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Slice an in-memory Scratch weights payload, never optimizer state or a weight file."""
    old_ids = _verified_ids(manifest)
    optimizer_keys = {"optimizer", "optimizer_state", "optimizer_state_dict"}
    if payload.get("model_type") != "scratch_qwen2" or optimizer_keys.intersection(payload):
        raise ValueError("Expected a Scratch weights-only checkpoint")
    config = dict(payload["config"])
    weights = dict(payload["state_dict"])
    embedding = weights[EMBEDDING_KEY]
    if (
        config["vocab_size"] != manifest["source_embedding_rows"]
        or embedding.ndim != 2 or embedding.shape[0] != config["vocab_size"]
        or config.get("hidden_size", embedding.shape[1]) != embedding.shape[1]
        or any(key.endswith("lm_head.weight") for key in weights)
    ):
        raise ValueError("Checkpoint does not match the original Scratch embedding layout")

    indices = torch.tensor(old_ids, dtype=torch.long, device=embedding.device)
    weights[EMBEDDING_KEY] = embedding.detach().index_select(0, indices)
    config["vocab_size"] = len(old_ids)
    id_map = {old: dense for dense, old in enumerate(old_ids)}
    for name in SPECIAL_IDS:
        old = config.get(name)
        if old is None:
            continue
        declared = old if isinstance(old, list) else [old]
        if any(token not in id_map for token in declared):
            raise ValueError(f"Checkpoint {name} is outside the frozen map")
        config[name] = [id_map[token] for token in declared] if isinstance(old, list) else id_map[old]

    result = {**payload, "config": config, "state_dict": weights, "token_map_sha256": manifest["token_map_sha256"]}
    if "parameter_counts" in payload:
        counts = dict(payload["parameter_counts"])
        retained = weights[EMBEDDING_KEY].numel()
        removed = embedding.numel() - retained
        counts["embedding_params"] = retained
        counts["total_params"] -= removed
        counts["total_trainable"] -= removed
        result["parameter_counts"] = counts
    return result
