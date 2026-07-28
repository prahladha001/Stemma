"""Random baseline probe selection (stage2.baseline)."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from stemma.method.shared.probes import Probe
from stemma.method.construction.hard_filters import (
    collect_candidate_rows,
    passes_hard_filters,
)

BASELINE_VALUES = frozenset({"random_dataset", "random_wrong", "random_filtered"})
DEFAULT_STAGE2_TOP_K = 60


def resolve_stage2_top_k(config: Dict[str, Any]) -> int:
    """Number of probes kept per parent during probe selection."""
    return int((config.get("stage2") or {}).get("top_k", DEFAULT_STAGE2_TOP_K))


def resolve_baseline_seed(stage2_cfg: Dict[str, Any], config: Dict[str, Any]) -> int:
    """Seed for baseline random top_k; falls back to top-level seed when omitted."""
    raw = (stage2_cfg or {}).get("baseline_seed")
    if raw is not None:
        return int(raw)
    return int(config.get("seed", 42))


def resolve_baseline(stage2_cfg: Dict[str, Any]) -> Optional[str]:
    """Return baseline name, or None for the main hard-filter + soft-score path."""
    raw = (stage2_cfg or {}).get("baseline")
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip().lower() in ("", "null", "none"):
        return None
    name = str(raw).strip()
    if name not in BASELINE_VALUES:
        raise ValueError(
            f"stage2.baseline must be null or one of {sorted(BASELINE_VALUES)}; got {raw!r}"
        )
    return name


def baseline_uses_background(baseline: str, hard_cfg: Dict[str, Any]) -> bool:
    """Background preds are only needed when hard filters may consult them."""
    return baseline == "random_filtered" and hard_cfg.get("max_background_same_wrong") is not None


def _passes_baseline_gate(baseline: str, stats, hard_cfg: Dict[str, Any]) -> bool:
    if baseline == "random_dataset":
        return True
    if baseline == "random_wrong":
        return stats.wrong_identity >= 0 and stats.wrong_identity != stats.gold_identity
    if baseline == "random_filtered":
        return passes_hard_filters(stats, hard_cfg)
    raise ValueError(f"unknown baseline {baseline!r}")


def collect_baseline_candidates(
    baseline: str,
    items,
    bundle,
    *,
    hard_cfg: Dict[str, Any],
    bg_preds: Dict[str, Any],
    bg_names: List[str],
) -> List[Dict[str, Any]]:
    """Build candidate rows for a baseline mode (no soft scoring)."""
    return collect_candidate_rows(
        items,
        bundle,
        bg_preds=bg_preds,
        bg_names=bg_names,
        gate=lambda stats: _passes_baseline_gate(baseline, stats, hard_cfg),
    )


def _rng_for_parent(seed: int, parent_name: str) -> random.Random:
    return random.Random(f"{seed}:{parent_name}")


def select_random_probes(
    rows: List[Dict[str, Any]],
    *,
    top_k: int,
    seed: int,
    parent_name: str,
    dataset: str,
) -> List[Dict[str, Any]]:
    """Shuffle candidates deterministically and take top_k probe dicts."""
    rng = _rng_for_parent(seed, parent_name)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    picked = shuffled[:top_k]
    return [_row_to_probe(row, dataset=dataset).to_dict() for row in picked]


def _row_to_probe(row: Dict[str, Any], *, dataset: str) -> Probe:
    item = row["item"]
    stats = row["stats"]
    return Probe(
        item_id=item.item_id,
        subject=item.subject,
        question=item.question,
        context=item.context,
        choices=item.choices,
        choice_labels=item.choice_labels,
        gold_identity=item.gold_identity,
        wrong_identity=stats.wrong_identity,
        dataset=dataset,
        probe_score=None,
        background_same_wrong=stats.background_same_wrong,
    )
