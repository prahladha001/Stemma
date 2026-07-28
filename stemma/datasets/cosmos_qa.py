"""CosmosQA dataset loader."""

from __future__ import annotations

from typing import Any, Dict, List

from datasets import load_dataset

from stemma.datasets.base import MCItem
from stemma.datasets.hf_common import mcitem_from_row, normalize_hf_split

DEFAULT_REPO = "allenai/cosmos_qa"
# Main branch is script-only; datasets>=4 rejects loading scripts. Parquet ref works without remote code.
PARQUET_REVISION = "refs/convert/parquet"


def load_cosmos_qa_items(dataset_cfg: Dict[str, Any]) -> List[MCItem]:
    repo = dataset_cfg.get("repo", DEFAULT_REPO)
    split = normalize_hf_split(dataset_cfg.get("split"), default="validation")
    ds = load_dataset(repo, split=split, revision=PARQUET_REVISION)

    items: List[MCItem] = []
    for idx, row in enumerate(ds):
        choices = [row[f"answer{i}"] for i in range(4)]
        item = mcitem_from_row(
            item_id=f"cosmos_qa_{row.get('id', idx)}",
            dataset="cosmos_qa",
            subject=None,
            question=row["question"],
            choices=choices,
            answer=row.get("label"),
        )
        if item is None:
            continue
        context = (row.get("context") or "").strip()
        items.append(
            MCItem(
                item_id=item.item_id,
                dataset=item.dataset,
                subject=item.subject,
                question=item.question,
                choices=item.choices,
                choice_labels=item.choice_labels,
                gold_identity=item.gold_identity,
                context=context or None,
            )
        )
    return items
