"""Selected probe records passed from stage2 construction to stage3 verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from stemma.datasets.base import MCItem


@dataclass
class Probe:
    item_id: str
    question: str
    choices: List[str]
    choice_labels: List[str]
    gold_identity: int
    wrong_identity: int
    subject: Optional[str] = None
    context: Optional[str] = None
    dataset: str = "mmlu"
    probe_score: Optional[float] = None
    background_same_wrong: Optional[float] = None

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> Probe:
        return cls(
            item_id=str(raw["item_id"]),
            question=str(raw["question"]),
            choices=list(raw["choices"]),
            choice_labels=list(raw["choice_labels"]),
            gold_identity=int(raw["gold_identity"]),
            wrong_identity=int(raw["wrong_identity"]),
            subject=raw.get("subject"),
            context=raw.get("context"),
            dataset=str(raw.get("dataset", "mmlu")),
            probe_score=raw.get("probe_score"),
            background_same_wrong=raw.get("background_same_wrong"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_mc_item(self) -> MCItem:
        return MCItem(
            item_id=self.item_id,
            dataset=self.dataset,
            subject=self.subject,
            question=self.question,
            choices=self.choices,
            choice_labels=self.choice_labels,
            gold_identity=self.gold_identity,
            context=self.context,
        )
