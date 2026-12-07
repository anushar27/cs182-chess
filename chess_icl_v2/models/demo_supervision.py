"""Causal W/D/L targets on the existing pre-outcome demonstration markers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Any, Sequence

import torch
import torch.nn.functional as F


OUTCOME_LABELS = ("win", "draw", "loss")
_OUTCOME_LINE = re.compile(r"^Outcome \(White\): (win|draw|loss)$", re.MULTILINE)
_IGNORE_LABEL = -100


def objective_signature(causal_demo_supervision: bool) -> tuple[str, str]:
    """Return the checkpointed objective protocol and its identifier."""
    name = "causal_demo_wdl_v1" if causal_demo_supervision else "query_wdl_v1"
    return name, hashlib.sha256(name.encode()).hexdigest()


@dataclass(frozen=True)
class SupervisedEpisode:
    input_ids: torch.Tensor
    demo_positions: tuple[int, ...]
    demo_labels: tuple[int, ...]


def encode_supervised_episode(tokenizer: Any, prompt: str, *, num_demos: int) -> SupervisedEpisode:
    """Find the token covering each existing outcome colon, before its answer."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Causal demonstration supervision requires a fast tokenizer with char offsets")
    marks = list(_OUTCOME_LINE.finditer(prompt))
    if len(marks) != num_demos:
        raise ValueError(f"Expected {num_demos} canonical demo outcomes, got {len(marks)}")

    encoding = tokenizer(
        prompt, return_tensors="pt", padding=False, truncation=False, return_offsets_mapping=True
    )
    offsets = encoding["offset_mapping"][0].tolist()
    positions: list[int] = []
    labels: list[int] = []
    cursor = 0
    for mark in marks:
        outcome_start = mark.start(1)
        colon = outcome_start - 2
        while cursor < len(offsets) and offsets[cursor][1] <= colon:
            cursor += 1
        if cursor == len(offsets):
            raise ValueError("Tokenizer did not encode a demonstration prediction marker")
        start, end = offsets[cursor]
        if not start <= colon < end <= outcome_start:
            raise ValueError("A tokenizer token crosses a demonstration marker into its outcome")
        positions.append(cursor)
        labels.append(OUTCOME_LABELS.index(mark.group(1)))

    return SupervisedEpisode(encoding["input_ids"][0], tuple(positions), tuple(labels))


def collate_demo_targets(
    episodes: Sequence[SupervisedEpisode],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad target slots independently of input padding."""
    width = max(len(episode.demo_positions) for episode in episodes)
    positions = torch.zeros((len(episodes), width), dtype=torch.long)
    labels = torch.full_like(positions, _IGNORE_LABEL)
    for row, episode in enumerate(episodes):
        length = len(episode.demo_positions)
        if length:
            positions[row, :length] = torch.tensor(episode.demo_positions)
            labels[row, :length] = torch.tensor(episode.demo_labels)
    return positions.to(device), labels.to(device)


def demo_logits_at_positions(
    classifier: torch.nn.Linear,
    hidden: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    rows = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
    return classifier(hidden[rows, positions].to(dtype=classifier.weight.dtype))


def combined_wdl_loss(
    query_logits: torch.Tensor,
    query_targets: torch.Tensor,
    demo_logits: torch.Tensor,
    demo_labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average K+1 targets within each episode before averaging episodes."""
    if query_logits.shape != query_targets.shape:
        raise ValueError("Query W/D/L logits and targets must have the same shape")
    if demo_logits.shape[:-1] != demo_labels.shape or demo_labels.shape[0] != query_targets.shape[0]:
        raise ValueError("Demo logits and targets must correspond to the same marker slots and episodes")
    query_per_episode = -(query_targets.float() * F.log_softmax(query_logits.float(), dim=-1)).sum(-1)
    query_loss = query_per_episode.mean()
    if demo_labels.numel() == 0:
        return query_loss, query_loss
    demo_per_marker = F.cross_entropy(
        demo_logits.float().transpose(1, 2), demo_labels, ignore_index=_IGNORE_LABEL, reduction="none"
    )
    target_count = 1 + demo_labels.ne(_IGNORE_LABEL).sum(dim=1)
    return ((query_per_episode + demo_per_marker.sum(dim=1)) / target_count).mean(), query_loss
