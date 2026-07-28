"""Cycle permutations over MC option positions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from stemma.datasets.labels import choice_labels_for_count
from stemma.datasets.base import MCItem

PERMUTATION_MODES = frozenset({"cycle", "fixed"})
DEFAULT_PERMUTATION_MODE = "cycle"


@dataclass(frozen=True)
class PermutedItem:
    item_id: str
    question: str
    choices: List[str]
    choice_labels: List[str]
    gold_identity: int
    cycle_offset: int
    context: Optional[str] = None


def iter_cycle_offsets(n_choices: int) -> List[int]:
    return list(range(n_choices))


def resolve_permutation_mode(config: Dict[str, Any]) -> str:
    """Return permutation mode from config; default cycle when absent or null."""
    raw = (config or {}).get("permutation", DEFAULT_PERMUTATION_MODE)
    if raw is None:
        return DEFAULT_PERMUTATION_MODE
    mode = str(raw).strip().lower()
    if mode not in PERMUTATION_MODES:
        raise ValueError(
            f"permutation must be one of {sorted(PERMUTATION_MODES)}; got {raw!r}"
        )
    return mode


def iter_permutation_offsets(n_choices: int, mode: str) -> List[int]:
    """Offsets to run for the given permutation mode."""
    if mode == "fixed":
        return [0]
    if mode == "cycle":
        return iter_cycle_offsets(n_choices)
    raise ValueError(f"unknown permutation mode {mode!r}")


def permutation_count(n_choices: int, mode: str) -> int:
    return len(iter_permutation_offsets(n_choices, mode))


def make_cycle_permutation(item: MCItem, offset: int) -> PermutedItem:
    n = len(item.choices)
    if offset < 0 or offset >= n:
        raise ValueError(f"cycle offset must be in [0, {n}), got {offset}")
    rotated = [item.choices[(j + offset) % n] for j in range(n)]
    labels = choice_labels_for_count(n)
    gold_pos = (item.gold_identity - offset) % n
    return PermutedItem(
        item_id=item.item_id,
        question=item.question,
        choices=rotated,
        choice_labels=labels,
        gold_identity=gold_pos,
        cycle_offset=offset,
        context=item.context,
    )


def label_to_identity_under_offset(label: str, perm: PermutedItem) -> int:
    """Map extracted label on permuted layout back to canonical content index."""
    target = label.upper()
    for j, choice_label in enumerate(perm.choice_labels):
        if choice_label.upper() != target:
            continue
        n = len(perm.choices)
        return (j + perm.cycle_offset) % n
    return -1


def canonical_logprobs_from_screen(screen_logprobs: List[float], offset: int) -> List[float]:
    """Reorder A/B/C/D logprobs from screen slots to canonical content indices."""
    n = len(screen_logprobs)
    return [screen_logprobs[(canonical_idx - offset) % n] for canonical_idx in range(n)]
