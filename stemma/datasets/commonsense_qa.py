"""CommonsenseQA dataset loader."""

from __future__ import annotations

from typing import Any, Dict, List

from datasets import load_dataset

from stemma.datasets.base import MCItem
from stemma.datasets.hf_common import mcitem_from_row, normalize_hf_split

DEFAULT_REPO = "tau/commonsense_qa"


def load_commonsense_qa_items(dataset_cfg: Dict[str, Any]) -> List[MCItem]:
    repo = dataset_cfg.get("repo", DEFAULT_REPO)
    split = normalize_hf_split(dataset_cfg.get("split"), default="validation")
    ds = load_dataset(repo, split=split)

    items: List[MCItem] = []
    for idx, row in enumerate(ds):
        choice_block = row.get("choices") or {}
        labels = [str(label).upper() for label in choice_block.get("label") or []]
        choices = list(choice_block.get("text") or [])
        item = mcitem_from_row(
            item_id=f"commonsense_qa_{row.get('id', idx)}",
            dataset="commonsense_qa",
            subject=row.get("question_concept"),
            question=row["question"],
            choices=choices,
            answer=row.get("answerKey"),
            choice_labels=labels,
        )
        if item is not None:
            items.append(item)
    return items
