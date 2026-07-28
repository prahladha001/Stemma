"""Choice label helpers for multiple-choice items."""

from __future__ import annotations

from typing import List

AMBIGUOUS = "?"


def choice_labels_for_count(n: int) -> List[str]:
    if n < 1 or n > 26:
        raise ValueError(f"choice count must be in [1, 26], got {n}")
    return [chr(ord("A") + i) for i in range(n)]


def label_to_identity(labels: List[str], label: str) -> int:
    """Return canonical content index for ``label``, or -1."""
    if label == AMBIGUOUS:
        return -1
    target = label.upper()
    for i, choice_label in enumerate(labels):
        if choice_label.upper() == target:
            return i
    return -1
