"""MMLU-Pro dataset loader."""

from __future__ import annotations

from typing import Any, Dict, List

from datasets import load_dataset

from stemma.datasets.base import MCItem
from stemma.datasets.hf_common import (
    first_normalized_answer,
    mcitem_from_row,
    normalize_hf_split,
)

DEFAULT_REPO = "TIGER-Lab/MMLU-Pro"


def load_mmlu_pro_items(dataset_cfg: Dict[str, Any]) -> List[MCItem]:
    repo = dataset_cfg.get("repo", DEFAULT_REPO)
    split = normalize_hf_split(dataset_cfg.get("split"), default="test")
    subjects = dataset_cfg.get("subjects")
    allowed_subjects = set(subjects) if subjects else None
    ds = load_dataset(repo, split=split)

    items: List[MCItem] = []
    for idx, row in enumerate(ds):
        subject = row.get("category") or row.get("subject")
        if allowed_subjects is not None and subject not in allowed_subjects:
            continue
        question = row.get("question") or row.get("query")
        options = row.get("options") or row.get("choices")
        if not question or not options:
            continue
        choices = list(options)
        labels = [chr(ord("A") + i) for i in range(len(choices))]
        answer = first_normalized_answer(
            [
                row.get("answer"),
                row.get("correct_answer"),
                row.get("label"),
                row.get("answer_index"),
                row.get("answer_idx"),
            ],
            labels,
        )
        item = mcitem_from_row(
            item_id=f"mmlu_pro_{subject or 'all'}_{idx}",
            dataset="mmlu_pro",
            subject=subject,
            question=question,
            choices=choices,
            answer=answer,
            choice_labels=labels,
        )
        if item is not None:
            items.append(item)
    return items
