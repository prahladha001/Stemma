"""Pick the best prompt variant from calibration statistics."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Sequence

from stemma.method.calibration.evaluate import VariantStats

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PromptSelection:
    variant_id: str
    template: str
    hit_rate: float
    hits: int
    n_eval: int


def _max_label_fraction(stats: VariantStats) -> float:
    if stats.hits <= 0:
        return 0.0
    return max(stats.label_counts.values()) / stats.hits


def _passes_label_cap(stats: VariantStats, max_label_fraction: float) -> bool:
    if stats.hits <= 0:
        return True
    return _max_label_fraction(stats) <= max_label_fraction


def select_prompt_variant(
    results: Sequence[VariantStats],
    templates_by_id: Dict[str, str],
    *,
    max_label_fraction: float,
    priority_order: Sequence[str],
) -> PromptSelection:
    """Select variant with highest hit_rate among label-balanced candidates."""
    if not results:
        raise ValueError("select_prompt_variant requires at least one VariantStats row")

    priority = {variant_id: idx for idx, variant_id in enumerate(priority_order)}
    ranked = sorted(
        results,
        key=lambda row: (
            -row.hit_rate,
            priority.get(row.variant_id, len(priority)),
        ),
    )

    eligible = [row for row in ranked if _passes_label_cap(row, max_label_fraction)]
    if not eligible:
        logger.warning(
            "All prompt variants exceed max_label_fraction=%.2f; using best hit_rate anyway",
            max_label_fraction,
        )
        eligible = list(ranked)

    best = eligible[0]
    return PromptSelection(
        variant_id=best.variant_id,
        template=templates_by_id[best.variant_id],
        hit_rate=best.hit_rate,
        hits=best.hits,
        n_eval=best.n_eval,
    )
