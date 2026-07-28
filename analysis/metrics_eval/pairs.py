"""Pair filtering and label collection for detection metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Tuple

import numpy as np
import pandas as pd

from analysis.metrics_eval.registry import ModelRegistry, is_positive

ParentCohort = Literal["pretrained", "instruct", "all"]
PARENT_COHORTS: tuple[ParentCohort, ...] = ("pretrained", "instruct", "all")


@dataclass(frozen=True)
class PairFilter:
    exclude_self_pairs: bool = True
    # Off by default: instruct -> same-family pretrained is a positive (reverse lineage).
    exclude_instruct_parent_pretrained: bool = False


def should_exclude_pair(
    parent: str,
    suspect: str,
    registry: ModelRegistry,
    pair_filter: PairFilter,
) -> bool:
    if pair_filter.exclude_self_pairs and parent == suspect:
        return True
    if pair_filter.exclude_instruct_parent_pretrained:
        parent_meta = registry[parent]
        suspect_meta = registry[suspect]
        if (
            parent_meta.get("type") == "instruct"
            and suspect_meta.get("type") == "pretrained"
            and suspect_meta.get("pretrained_model") == parent_meta.get("pretrained_model")
        ):
            return True
    return False


def collect_filtered_pairs(
    df: pd.DataFrame,
    registry: ModelRegistry,
    pair_filter: PairFilter,
    *,
    parent_type: Literal["pretrained", "instruct"] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    scores: List[float] = []
    labels: List[int] = []
    for parent, suspect, score in zip(
        df["source_model"].astype(str),
        df["suspect_model"].astype(str),
        df["score"].astype(float),
    ):
        if parent not in registry or suspect not in registry:
            raise ValueError(f"unknown pair in metrics matrix: {parent} / {suspect}")
        if parent_type is not None and registry[parent].get("type") != parent_type:
            continue
        if should_exclude_pair(parent, suspect, registry, pair_filter):
            continue
        scores.append(float(score))
        labels.append(1 if is_positive(parent, suspect, registry) else 0)
    return np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64)
