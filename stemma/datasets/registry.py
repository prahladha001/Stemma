"""Dataset loader registry."""

from __future__ import annotations

import random
from typing import Any, Dict, List

from stemma.datasets.base import MCItem
from stemma.datasets.commonsense_qa import load_commonsense_qa_items
from stemma.datasets.cosmos_qa import load_cosmos_qa_items
from stemma.datasets.mmlu import load_mmlu_items
from stemma.datasets.mmlu_pro import load_mmlu_pro_items
from stemma.datasets.mmlu_redux import load_mmlu_redux_items

_LOADERS = {
    "mmlu": load_mmlu_items,
    "mmlu_pro": load_mmlu_pro_items,
    "mmlu_redux": load_mmlu_redux_items,
    "commonsense_qa": load_commonsense_qa_items,
    "cosmos_qa": load_cosmos_qa_items,
}


def _subsample_items(items: List[MCItem], config: Dict[str, Any]) -> List[MCItem]:
    sample_n = (config.get("dataset") or {}).get("sample_n")
    if sample_n is None:
        return items
    n = int(sample_n)
    if n < 1:
        raise ValueError(f"dataset.sample_n must be >= 1, got {sample_n!r}")
    if n >= len(items):
        return items
    rng = random.Random(config.get("seed", 42))
    return rng.sample(items, n)


def load_dataset_items(config: Dict[str, Any]) -> List[MCItem]:
    dataset_cfg = dict(config.get("dataset") or {})
    name = str(dataset_cfg.get("name", "mmlu")).lower()
    loader = _LOADERS.get(name)
    if loader is None:
        supported = ", ".join(sorted(_LOADERS))
        raise ValueError(f"Unsupported dataset.name: {name!r} (supported: {supported})")
    items = loader(dataset_cfg)
    return _subsample_items(items, config)
