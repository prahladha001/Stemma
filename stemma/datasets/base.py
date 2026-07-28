"""Normalized multiple-choice dataset records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class MCItem:
    item_id: str
    dataset: str
    question: str
    choices: List[str]
    choice_labels: List[str]
    gold_identity: int
    subject: Optional[str] = None
    context: Optional[str] = None

    @property
    def n_choices(self) -> int:
        return len(self.choices)
