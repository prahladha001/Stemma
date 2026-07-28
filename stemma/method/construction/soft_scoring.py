"""Soft scoring and top-k probe ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from stemma.method.construction.hard_filters import ItemStats

SCORE_EPS = 1e-8

FEATURE_NAMES: Tuple[str, ...] = (
    "wrong_top_margin",
    "choice_mass",
    "background_same_wrong",
)


@dataclass(frozen=True)
class SoftFeatures:
    wrong_top_margin: float
    choice_mass: float
    background_same_wrong: float


@dataclass(frozen=True)
class ScoreBreakdown:
    raw: Dict[str, float]
    z: Dict[str, float]
    weighted: Dict[str, float]
    probe_score: float


def extract_soft_features(stats: ItemStats) -> SoftFeatures:
    # Scoring uses log(mean mass) so low label visibility penalizes rank after z-scoring.
    choice_mass_log = float(np.log(stats.choice_mass_mean + SCORE_EPS))
    return SoftFeatures(
        wrong_top_margin=stats.wrong_top_margin,
        choice_mass=choice_mass_log,
        background_same_wrong=stats.background_same_wrong,
    )


def _feature_matrix(features: List[SoftFeatures]) -> np.ndarray:
    return np.array(
        [
            [f.wrong_top_margin, f.choice_mass, f.background_same_wrong]
            for f in features
        ],
        dtype=np.float64,
    )


def _zscore_columns(matrix: np.ndarray, eps: float) -> np.ndarray:
    z = np.zeros_like(matrix, dtype=np.float64)
    for col in range(matrix.shape[1]):
        values = matrix[:, col]
        std = float(values.std())
        if std < eps:
            continue
        z[:, col] = (values - values.mean()) / std
    return z


def _soft_weights(soft_cfg: Dict) -> np.ndarray:
    cfg = soft_cfg or {}
    return np.array(
        [
            float(cfg.get("weight_wrong_top_margin", 1.0)),
            float(cfg.get("weight_choice_mass", 0.0)),
            -float(cfg.get("penalty_background_same_wrong", 1.0)),
        ],
        dtype=np.float64,
    )


def _apply_z_clips(z: np.ndarray, soft_cfg: Dict) -> np.ndarray:
    """Optionally clip z(M_top) before applying soft-score weights."""
    clip = (soft_cfg or {}).get("clip_z_wrong_top_margin")
    if clip is None:
        return z
    lo, hi = float(clip[0]), float(clip[1])
    col = FEATURE_NAMES.index("wrong_top_margin")
    out = z.copy()
    out[:, col] = np.clip(out[:, col], lo, hi)
    return out


def score_candidates_with_breakdown(
    features: List[SoftFeatures],
    soft_cfg: Dict,
    *,
    eps: float = SCORE_EPS,
) -> List[ScoreBreakdown]:
    """Z-score each feature column over the candidate pool, then apply yaml weights."""
    if not features:
        return []
    raw_matrix = _feature_matrix(features)
    z = _apply_z_clips(_zscore_columns(raw_matrix, eps), soft_cfg)
    weights = _soft_weights(soft_cfg)
    weighted_matrix = z * weights
    probe_scores = weighted_matrix.sum(axis=1)
    breakdowns: List[ScoreBreakdown] = []
    for i in range(len(features)):
        breakdowns.append(
            ScoreBreakdown(
                raw={name: float(raw_matrix[i, j]) for j, name in enumerate(FEATURE_NAMES)},
                z={name: float(z[i, j]) for j, name in enumerate(FEATURE_NAMES)},
                weighted={name: float(weighted_matrix[i, j]) for j, name in enumerate(FEATURE_NAMES)},
                probe_score=float(probe_scores[i]),
            )
        )
    return breakdowns


def select_top_k(
    candidates: List[Dict],
    top_k: int,
) -> List[Dict]:
    ranked = sorted(candidates, key=lambda row: row["probe_score"], reverse=True)
    return ranked[:top_k]
