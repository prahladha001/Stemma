"""Shared helpers for HuggingFace multiple-choice dataset loaders."""

from __future__ import annotations

from typing import Any, List, Optional, Union

from stemma.datasets.labels import choice_labels_for_count, label_to_identity
from stemma.datasets.base import MCItem

SplitSpec = Union[str, List[str]]


def normalize_hf_split(split: SplitSpec | None, default: str = "test") -> str:
    """Build a HuggingFace load_dataset split string."""
    if split is None:
        return default
    if isinstance(split, (list, tuple)):
        parts = [str(s).strip() for s in split if str(s).strip()]
        return "+".join(parts) if parts else default
    text = str(split).strip()
    if not text:
        return default
    if "," in text and "+" not in text:
        parts = [p.strip() for p in text.split(",") if p.strip()]
        return "+".join(parts) if parts else default
    return text


def normalize_answer(answer: Any, labels: List[str]) -> Optional[str]:
    """Map an HF answer field to an uppercase choice label."""
    if answer is None:
        return None
    if isinstance(answer, int):
        if 0 <= answer < len(labels):
            return labels[answer].upper()
        return None
    text = str(answer).strip()
    if text.isdigit():
        idx = int(text)
        if 0 <= idx < len(labels):
            return labels[idx].upper()
    upper = text.upper()
    if upper in labels:
        return upper
    if len(upper) == 1 and upper in labels:
        return upper
    return None


def first_normalized_answer(candidates: List[Any], labels: List[str]) -> Optional[str]:
    for raw in candidates:
        if raw is None:
            continue
        correct = normalize_answer(raw, labels)
        if correct is not None:
            return correct
    return None


def mcitem_from_row(
    *,
    item_id: str,
    dataset: str,
    question: str,
    choices: List[str],
    answer: Any,
    subject: Optional[str] = None,
    choice_labels: Optional[List[str]] = None,
) -> Optional[MCItem]:
    """Build MCItem or return None when the row cannot be normalized."""
    if not question or not choices:
        return None
    labels = list(choice_labels) if choice_labels else choice_labels_for_count(len(choices))
    if len(labels) != len(choices):
        return None
    correct = normalize_answer(answer, labels)
    if correct is None:
        return None
    gold = label_to_identity(labels, correct)
    if gold < 0:
        return None
    return MCItem(
        item_id=item_id,
        dataset=dataset,
        subject=subject,
        question=question,
        choices=list(choices),
        choice_labels=labels,
        gold_identity=gold,
    )
