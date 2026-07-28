"""Hard filters for probe candidate pool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np


@dataclass
class ItemStats:
    item_id: str
    gold_identity: int
    wrong_identity: int
    wrong_top_margin: float
    choice_mass_mean: float
    choice_mass_min: float
    background_same_wrong: float
    vote_counts: Dict[int, int]


def choice_mass_for_row(row: np.ndarray) -> float:
    """Total probability mass on all choice label token groups at one permutation."""
    return float(np.sum(np.exp(row.astype(np.float64))))


def choice_mass_stats(logprobs: np.ndarray) -> tuple[float, float]:
    """Mean and min choice mass over all permutation rows."""
    if logprobs.size == 0 or logprobs.shape[0] == 0:
        return 0.0, 0.0
    masses = [choice_mass_for_row(logprobs[i]) for i in range(logprobs.shape[0])]
    return float(np.mean(masses)), float(np.min(masses))


def majority_wrong_identity(pred_identities: np.ndarray) -> int:
    """Plurality vote; ties break toward the lowest identity index (np.unique order)."""
    valid = pred_identities[pred_identities >= 0]
    if valid.size == 0:
        return -1
    values, counts = np.unique(valid, return_counts=True)
    return int(values[int(np.argmax(counts))])


def compute_item_stats(
    item_id: str,
    gold_identity: int,
    logprobs: np.ndarray,
    pred_identities: np.ndarray,
    background_preds: Optional[List[np.ndarray]] = None,
) -> ItemStats:
    wrong = majority_wrong_identity(pred_identities)
    top_margins: List[float] = []
    for perm_idx in range(logprobs.shape[0]):
        row = logprobs[perm_idx]
        wi = wrong
        if wi < 0 or wi >= row.shape[0]:
            continue
        competitors = [row[i] for i in range(row.shape[0]) if i != wi]
        if competitors:
            top_margins.append(float(row[wi] - max(competitors)))
    wrong_top = float(np.mean(top_margins)) if top_margins else -1e9

    valid = pred_identities[pred_identities >= 0]
    vote_counts: Dict[int, int] = {}
    for v in valid.tolist():
        vote_counts[int(v)] = vote_counts.get(int(v), 0) + 1

    bg_hits = 0
    bg_total = 0
    if background_preds:
        for bg_row in background_preds:
            for pred in bg_row.tolist():
                if pred < 0:
                    continue
                bg_total += 1
                if int(pred) == wrong:
                    bg_hits += 1
    background_same_wrong = (bg_hits / bg_total) if bg_total else 0.0
    mass_mean, mass_min = choice_mass_stats(logprobs)

    return ItemStats(
        item_id=item_id,
        gold_identity=gold_identity,
        wrong_identity=wrong,
        wrong_top_margin=wrong_top,
        choice_mass_mean=mass_mean,
        choice_mass_min=mass_min,
        background_same_wrong=background_same_wrong,
        vote_counts=vote_counts,
    )


def collect_candidate_rows(
    items,
    bundle,
    *,
    bg_preds: Dict[str, Any],
    bg_names: List[str],
    gate: Callable[[ItemStats], bool],
) -> List[Dict[str, Any]]:
    """Compute per-item stats and keep items passing ``gate``.

    ``bg_preds`` maps a background model name to its per-item predicted-identity
    arrays. Truncated items are skipped.
    """
    pool: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        if bundle.truncated_at(idx):
            continue
        bg_rows = [np.asarray(bg_preds[name][idx]) for name in bg_names] if bg_names else None
        stats = compute_item_stats(
            item.item_id,
            item.gold_identity,
            bundle.logprobs_at(idx),
            bundle.preds_at(idx),
            background_preds=bg_rows,
        )
        if gate(stats):
            pool.append({"item": item, "stats": stats})
    return pool


def wrong_vote_fraction(stats: ItemStats) -> float:
    if stats.wrong_identity < 0:
        return 0.0
    total = sum(stats.vote_counts.values())
    if total == 0:
        return 0.0
    return stats.vote_counts.get(stats.wrong_identity, 0) / total


def passes_hard_filters(stats: ItemStats, hard_cfg: Dict) -> bool:
    if stats.wrong_identity < 0 or stats.wrong_identity == stats.gold_identity:
        return False
    min_wrong_frac = hard_cfg.get("min_wrong_vote_fraction")
    if min_wrong_frac is not None and wrong_vote_fraction(stats) <= float(min_wrong_frac):
        return False
    min_top_margin = hard_cfg.get("min_wrong_top_margin")
    if min_top_margin is not None and stats.wrong_top_margin < float(min_top_margin):
        return False
    max_bg = hard_cfg.get("max_background_same_wrong")
    if max_bg is not None and stats.background_same_wrong >= float(max_bg):
        return False
    return True
