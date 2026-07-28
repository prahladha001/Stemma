"""MMLU-Redux dataset loader."""

from __future__ import annotations

from typing import Any, Dict, List

from datasets import get_dataset_config_names, load_dataset

from stemma.datasets.base import MCItem
from stemma.datasets.hf_common import mcitem_from_row, normalize_hf_split

DEFAULT_REPO = "edinburgh-dawg/mmlu-redux-2.0"
OK_ERROR_TYPES = frozenset({"ok"})


def _load_mmlu_redux_config(
    repo: str,
    config_name: str,
    split: str,
) -> List[MCItem]:
    ds = load_dataset(repo, config_name, split=split)
    items: List[MCItem] = []
    for idx, row in enumerate(ds):
        if row.get("error_type") not in OK_ERROR_TYPES:
            continue
        subject = row.get("subject") or config_name
        item = mcitem_from_row(
            item_id=f"mmlu_redux_{subject}_{idx}",
            dataset="mmlu_redux",
            subject=subject,
            question=row["question"],
            choices=list(row["choices"]),
            answer=row["answer"],
        )
        if item is not None:
            items.append(item)
    return items


def load_mmlu_redux_items(dataset_cfg: Dict[str, Any]) -> List[MCItem]:
    repo = dataset_cfg.get("repo", DEFAULT_REPO)
    split = normalize_hf_split(dataset_cfg.get("split"), default="test")
    subjects = dataset_cfg.get("subjects")

    if subjects:
        config_names = [str(s) for s in subjects]
    else:
        config_names = get_dataset_config_names(repo)

    items: List[MCItem] = []
    for config_name in config_names:
        items.extend(_load_mmlu_redux_config(repo, config_name, split))
    return items
