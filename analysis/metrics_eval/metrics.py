"""Detection metrics from score vectors and binary labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

_EPS = 1e-12


@dataclass(frozen=True)
class DetectionMetrics:
    n_pairs: int
    n_pos: int
    n_neg: int
    auc: float
    pauc_5pct: float
    d_prime: float
    tpr_at_1pct_fpr: float


def _tpr_at_max_fpr(fpr: np.ndarray, tpr: np.ndarray, max_fpr: float) -> float:
    mask = fpr <= max_fpr
    if not np.any(mask):
        return 0.0
    return float(np.max(tpr[mask]))


def _discriminability_index(pos: np.ndarray, neg: np.ndarray) -> float:
    """d' = (mu_pos - mu_neg) / sqrt((sigma_pos^2 + sigma_neg^2) / 2)."""
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    mean_pos = float(np.mean(pos))
    mean_neg = float(np.mean(neg))
    if pos.size == 1 and neg.size == 1:
        pooled_var = float(((pos[0] - mean_pos) ** 2 + (neg[0] - mean_neg) ** 2) / 2.0)
    else:
        pooled_var = float((np.var(pos, ddof=1) + np.var(neg, ddof=1)) / 2.0)
    return (mean_pos - mean_neg) / np.sqrt(max(pooled_var, _EPS))


def compute_detection_metrics(scores: np.ndarray, labels: np.ndarray) -> DetectionMetrics:
    """Compute detection stats; higher score means more likely positive."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")
    if scores.size == 0:
        raise ValueError("empty score vector")

    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"need both classes; got n_pos={n_pos}, n_neg={n_neg}")

    fpr, tpr, _ = roc_curve(labels, scores)
    return DetectionMetrics(
        n_pairs=int(scores.size),
        n_pos=n_pos,
        n_neg=n_neg,
        auc=float(roc_auc_score(labels, scores)),
        pauc_5pct=float(roc_auc_score(labels, scores, max_fpr=0.05)),
        d_prime=_discriminability_index(scores[labels == 1], scores[labels == 0]),
        tpr_at_1pct_fpr=_tpr_at_max_fpr(fpr, tpr, 0.01),
    )
