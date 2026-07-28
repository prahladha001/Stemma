"""MMLU dataset loader."""

from __future__ import annotations

from typing import Any, Dict, List

from datasets import load_dataset

from stemma.datasets.base import MCItem
from stemma.datasets.hf_common import mcitem_from_row, normalize_hf_split


def load_mmlu_items(dataset_cfg: Dict[str, Any]) -> List[MCItem]:
    repo = dataset_cfg.get("repo", "cais/mmlu")
    subjects = dataset_cfg.get("subjects")
    split = normalize_hf_split(dataset_cfg.get("split"), default="test")
    config_name = subjects[0] if subjects and len(subjects) == 1 else "all"
    ds = load_dataset(repo, config_name, split=split)
    if subjects:
        allowed = set(subjects)
        rows = [row for row in ds if row.get("subject") in allowed]
    else:
        rows = list(ds)

    items: List[MCItem] = []
    for idx, row in enumerate(rows):
        item = mcitem_from_row(
            item_id=f"mmlu_{row.get('subject', 'all')}_{idx}",
            dataset="mmlu",
            subject=row.get("subject"),
            question=row["question"],
            choices=list(row["choices"]),
            answer=row["answer"],
        )
        if item is not None:
            items.append(item)
    return items
