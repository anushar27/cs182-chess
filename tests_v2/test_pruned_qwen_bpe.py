"""CPU-only integration checks for opt-in Scratch vocabulary pruning."""

import json
from pathlib import Path

import pytest
import torch

from chess_icl_v2.data.pruned_qwen_bpe import (
    EMBEDDING_KEY,
    GRAMMAR_ID,
    SCHEMA_VERSION,
    PrunedQwenBPETokenizer,
    _map_hash,
    _tokenizer_hash,
    bind_scratch_vocab_map,
)
from chess_icl_v2.models.qwen_model import MODEL_ID, REVISION
from chess_icl_v2.models.scratch_qwen2 import ScratchQwen2Classifier, create_scratch_qwen2_config
from scripts_v2 import eval_long_study, train_long_study
from scripts_v2.slice_scratch_vocab_checkpoint import convert_scratch_vocab_checkpoint


class _TinyBackend:
    def to_str(self):
        return "{}"


class _TinyTokenizer:
    is_fast = True
    backend_tokenizer = _TinyBackend()
    pad_token_id = 1
    eos_token_id = 3
    bos_token_id = None
    unk_token_id = None
    all_special_ids = [1, 3]
    padding_side = "right"
    vocab_size = 12

    def get_vocab(self):
        return {f"token_{i}": i for i in range(self.vocab_size)}

    def encode(self, text, add_special_tokens=True):
        tokens = [4 + ord(c) % 3 for c in text]
        return [*tokens, 3] if add_special_tokens else tokens


def _map_file(tmp_path: Path, tokenizer: _TinyTokenizer) -> Path:
    ids = (1, 3, 4, 5, 6)
    sha256 = _tokenizer_hash(tokenizer)
    path = tmp_path / "vocab_map.json"
    path.write_text(json.dumps({
        "schema_version": SCHEMA_VERSION,
        "grammar_id": GRAMMAR_ID,
        "tokenizer_model": MODEL_ID,
        "tokenizer_revision": REVISION,
        "tokenizer_sha256": sha256,
        "source_embedding_rows": tokenizer.vocab_size,
        "old_token_ids": ids,
        "token_map_sha256": _map_hash(ids, sha256, tokenizer.vocab_size),
    }))
    return path


def _tiny_config(vocab_size: int):
    return create_scratch_qwen2_config(
        vocab_size=vocab_size, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=1024,
    )


def test_scratch_builder_defaults_to_original_vocab(monkeypatch, tmp_path):
    tokenizer = _TinyTokenizer()
    map_path = _map_file(tmp_path, tokenizer)
    configs = []

    def tiny_classifier(*, config, **kwargs):
        configs.append(config)
        size = config.vocab_size if config is not None else tokenizer.vocab_size
        return ScratchQwen2Classifier(config=_tiny_config(size), **kwargs)

    monkeypatch.setattr(train_long_study, "load_qwen_tokenizer", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(train_long_study, "ScratchQwen2Classifier", tiny_classifier)
    device = torch.device("cpu")
    default_model, default_tokenizer = train_long_study.build_default_model_and_tokenizer(
        arch="scratch", device=device, gradient_checkpointing=False,
    )
    assert default_tokenizer is tokenizer
    assert configs[0] is None
    assert default_model.config.vocab_size == tokenizer.vocab_size
    pruned_model, pruned_tokenizer = train_long_study.build_default_model_and_tokenizer(
        arch="scratch", device=device, gradient_checkpointing=False, scratch_vocab_map=map_path,
    )
    assert isinstance(pruned_tokenizer, PrunedQwenBPETokenizer)
    assert configs[1].vocab_size == pruned_model.config.vocab_size == len(pruned_tokenizer)
    with pytest.raises(ValueError, match="only supported for Scratch"):
        train_long_study.build_default_model_and_tokenizer(
            arch="qwen", device=device, scratch_vocab_map=map_path,
        )


def test_sliced_synthetic_warmup_has_exact_logits(tmp_path):
    tokenizer = _TinyTokenizer()
    map_path = _map_file(tmp_path, tokenizer)
    torch.manual_seed(42)
    full = ScratchQwen2Classifier(config=_tiny_config(tokenizer.vocab_size), tokenizer=tokenizer).eval()
    warmup = tmp_path / "warmup" / "best_weights"
    full.save_weights(warmup)
    lineage = [{"arch": "scratch", "phase": "warmup", "exposed_variants": ["standard"]}]
    (warmup.parent / "training_summary.json").write_text(json.dumps({"exposure_lineage": lineage}))
    output = tmp_path / "converted"
    receipt = convert_scratch_vocab_checkpoint(warmup, map_path, output)
    portable_map = output / "scratch_vocab_map.json"
    pruned_tokenizer = bind_scratch_vocab_map(tokenizer, portable_map, arch="scratch")
    pruned = ScratchQwen2Classifier.from_weights(output, tokenizer=pruned_tokenizer)
    assert receipt["scratch_vocab_map_sha256"] == pruned_tokenizer.token_map_sha256
    assert json.loads((output / "lineage.json").read_text())["exposure_lineage"] == lineage

    kept_ids = torch.tensor([pruned_tokenizer.old_token_ids])
    torch.testing.assert_close(pruned.state_dict()[EMBEDDING_KEY], full.state_dict()[EMBEDDING_KEY][kept_ids[0]])
    for name, value in full.state_dict().items():
        if name != EMBEDDING_KEY:
            torch.testing.assert_close(pruned.state_dict()[name], value, rtol=0, atol=0)
    original_prompt = torch.tensor([tokenizer.encode("query")])
    pruned_prompt = torch.tensor([pruned_tokenizer.encode("query")])
    with torch.no_grad():
        torch.testing.assert_close(full(original_prompt).logits, pruned(pruned_prompt).logits, rtol=0, atol=0)

    resized = tmp_path / "saved_pruned"
    pruned.save_weights(resized)
    with pytest.raises(ValueError, match="different vocabulary maps"):
        ScratchQwen2Classifier.from_weights(resized, tokenizer=tokenizer)
    reopened = ScratchQwen2Classifier.from_weights(resized, tokenizer=pruned_tokenizer)
    assert reopened.config.vocab_size == len(pruned_tokenizer)


def test_frozen_selection_and_evaluation_bind_the_map(tmp_path):
    tokenizer = _TinyTokenizer()
    map_path = _map_file(tmp_path, tokenizer)
    pruned = bind_scratch_vocab_map(tokenizer, map_path, arch="scratch")
    model = ScratchQwen2Classifier(config=_tiny_config(len(pruned)), tokenizer=pruned)
    candidate = tmp_path / "step_00001"
    model.save_weights(candidate)

    directory = tmp_path / "snapshot" / "standard"
    directory.mkdir(parents=True)
    fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
    for split in ("val", "test"):
        (directory / f"positions_{split}.jsonl").write_text(json.dumps({
            "fen": fen, "variant": "standard", "root_id": f"root_{split}",
            "family_id": f"family_{split}", "y_true": [0.5, 0.25, 0.25], "R": 32,
        }) + "\n")
        (directory / f"games_demo_{split}.jsonl").write_text(json.dumps({
            "initial_fen": fen, "moves": [], "outcome": "draw", "game_id": f"demo_{split}",
        }) + "\n")

    manifest_path = tmp_path / "selected.json"
    manifest = eval_long_study.select_checkpoint(
        data_dir=directory.parent, output_manifest=manifest_path, checkpoint_paths=[candidate],
        selection_regime="standard", k_values=[0], num_draws=1, controls=[],
        gpu=-1, max_seq_len=1024, tokenizer=tokenizer, scratch_vocab_map=map_path,
    )
    assert manifest["arch"] == "scratch"
    assert manifest["scratch_vocab_map_sha256"] == pruned.token_map_sha256
    output = eval_long_study.evaluate_from_manifest(
        manifest_path=manifest_path, data_dir=directory.parent, output_file=tmp_path / "evaluation.json",
        gpu=-1, n_boot=2, tokenizer=tokenizer,
    )
    assert output["metadata"]["scratch_vocab_map_sha256"] == pruned.token_map_sha256

    manifest["scratch_vocab_map_sha256"] = "wrong"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="differs from the frozen manifest"):
        eval_long_study.evaluate_from_manifest(
            manifest_path=manifest_path, data_dir=directory.parent, output_file=tmp_path / "rejected.json",
            gpu=-1, n_boot=2, tokenizer=tokenizer, scratch_vocab_map=map_path,
        )
