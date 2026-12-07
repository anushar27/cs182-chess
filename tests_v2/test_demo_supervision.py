from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
import torch
import torch.nn.functional as F

from chess_icl_v2.models.demo_supervision import (
    combined_wdl_loss,
    encode_supervised_episode,
    objective_signature,
)
from chess_icl_v2.models.qwen_model import DemoGame, LOCAL_SNAPSHOT_PATH, QwenPromptFormatter, STANDARD_INITIAL_FEN
from chess_icl_v2.models.qwen_model import load_qwen_tokenizer
from scripts_v2.preflight_long_study import (
    _MockPreflightTokenizer,
    _build_proxy_qwen_model,
    _build_proxy_scratch_model,
    build_synthetic_preflight_snapshot,
)
from scripts_v2.train_long_study import run_training


class OffsetMockTokenizer(_MockPreflightTokenizer):
    is_fast = True

    def __call__(self, texts, *, return_offsets_mapping=False, **kwargs):
        out = super().__call__(texts, **kwargs)
        if return_offsets_mapping:
            spans = [m.span() for m in re.finditer(r"\S+", texts)]
            spans.append((0, 0))
            out["offset_mapping"] = torch.tensor([spans])
        return out


def test_pinned_qwen_outcome_tokens_follow_identical_prefix():
    if not LOCAL_SNAPSHOT_PATH.is_dir():
        pytest.skip("Pinned Qwen tokenizer not installed")
    tokenizer = load_qwen_tokenizer(LOCAL_SNAPSHOT_PATH)
    formatter = QwenPromptFormatter(tokenizer, notation="san")
    encoded = []
    for label in ("win", "draw", "loss"):
        prompt = formatter.format_prompt(
            [DemoGame(["e4", "e5"], "draw"), DemoGame(["d4", "d5"], label)],
            STANDARD_INITIAL_FEN,
        )
        result = encode_supervised_episode(tokenizer, prompt, num_demos=2)
        assert result.input_ids.tolist() == tokenizer.encode(prompt)
        encoded.append(result)
    assert [item.demo_labels for item in encoded] == [(1, 0), (1, 1), (1, 2)]
    for item in encoded:
        assert item.demo_positions == encoded[0].demo_positions
        marker = item.demo_positions[-1]
        assert tokenizer.decode(item.input_ids[marker:marker + 1]).endswith(":")
        torch.testing.assert_close(item.input_ids[:marker + 1], encoded[0].input_ids[:marker + 1])
    assert len({item.input_ids[marker + 1].item() for item in encoded}) == 3


def test_no_target_token_can_cross_marker():
    class CrossingTokenizer(OffsetMockTokenizer):
        def __call__(self, texts, *, return_offsets_mapping=False, **kwargs):
            out = super().__call__(texts, return_offsets_mapping=return_offsets_mapping, **kwargs)
            out["offset_mapping"][0, 1, 1] = len(texts)
            return out

    with pytest.raises(ValueError, match="crosses"):
        encode_supervised_episode(CrossingTokenizer(), "Outcome (White): win", num_demos=1)


def test_objective_weights_episodes_before_markers():
    query = torch.tensor([[1., 0., -1.], [-1., 0., 1.]], requires_grad=True)
    targets = torch.tensor([[0.2, 0.3, 0.5], [0.5, 0.1, 0.4]])
    demos = torch.tensor([[[3., 1., -2.], [2., 1., 0.]], [[1., -1., 2.], [2., -1., 1.]]], requires_grad=True)
    labels = torch.tensor([[-100, -100], [2, 0]])
    combined, query_loss = combined_wdl_loss(query, targets, demos, labels)
    query_losses = -(targets * F.log_softmax(query, dim=-1)).sum(dim=-1)
    demo_losses = F.cross_entropy(demos[1], labels[1], reduction="sum")
    torch.testing.assert_close(query_loss, query_losses.mean())
    torch.testing.assert_close(combined, (query_losses[0] + (query_losses[1] + demo_losses) / 3) / 2)
    k_zero_loss, k_zero_query = combined_wdl_loss(query, targets, demos[:, :0], labels[:, :0])
    torch.testing.assert_close(k_zero_loss, k_zero_query)
    torch.testing.assert_close(k_zero_query, query_loss)
    combined.backward()
    assert torch.count_nonzero(demos.grad[0]) == 0
    assert torch.count_nonzero(demos.grad[1]) > 0


@pytest.mark.parametrize("architecture", ["qwen", "scratch"])
def test_demo_prediction_cannot_attend_to_own_answer(architecture):
    builder = _build_proxy_qwen_model if architecture == "qwen" else _build_proxy_scratch_model
    model = builder(OffsetMockTokenizer(), torch.device("cpu"), seed=42).eval()
    prompt = torch.tensor([[2, 3, 4, 5, 6, 0, 0], [2, 3, 4, 7, 6, 0, 0]])
    attention = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0, 0]])
    with torch.no_grad():
        out = model(
            prompt, attention, torch.tensor([[0.2, 0.6, 0.2], [0.2, 0.6, 0.2]]),
            right_padded=True, demo_positions=torch.tensor([[2], [2]]), demo_labels=torch.tensor([[1], [2]]),
        )
        ordinary = model(prompt, attention, right_padded=True)
    torch.testing.assert_close(out.demo_logits[0], out.demo_logits[1], rtol=0, atol=1e-7)
    assert not torch.allclose(out.logits[0], out.logits[1], atol=1e-5)
    torch.testing.assert_close(out.logits, ordinary.logits, rtol=0, atol=0)
    assert torch.isfinite(out.loss) and torch.isfinite(out.query_loss)


def test_trainer_records_and_resumes_dense_objective(tmp_path: Path):
    snapshot = build_synthetic_preflight_snapshot(tmp_path / "snap")
    device = torch.device("cpu")
    tokenizer = OffsetMockTokenizer()
    output = tmp_path / "dense"

    def train(**kwargs):
        return run_training(
            arch="scratch", phase="main", exposure="familiar", seed=42, snapshot_dir=snapshot,
            output_dir=output, model=_build_proxy_scratch_model(tokenizer, device, seed=42),
            tokenizer=tokenizer, device=device, max_steps=2, max_seq_len=512,
            val_roots_per_variant=1, batch_size=2, grad_accum=1, length_bucket_multiple=64,
            k_values=(1,), ckpt_interval=1, milestones=(), **kwargs,
        )

    first = train(causal_demo_supervision=True, stop_at_step=1)
    name, signature = objective_signature(True)
    assert first["hashes"]["training_objective_sha256"] == signature
    assert first["run_config"]["training_objective"] == name
    with pytest.raises(ValueError, match="Resume mismatch for causal demonstration supervision"):
        train(resume=True, causal_demo_supervision=False)
    resumed = train(resume=True)
    assert resumed["run_config"]["causal_demo_supervision"] is True
    assert resumed["hashes"]["training_objective_sha256"] == signature
    traces = [json.loads(line) for line in (output / "train_trace.jsonl").read_text().splitlines()]
    assert [row["demo_targets_this_step"] for row in traces] == [2, 2]
    assert all(row["train_query_nll"] > 0 for row in traces)
