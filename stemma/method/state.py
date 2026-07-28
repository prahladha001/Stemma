"""Shared state passed between the three Stemma stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from stemma.datasets.base import MCItem


@dataclass
class AnswersBundle:
    """Whitebox log-probability results for a single model.

    ``logprobs`` and ``pred_identities`` are lists with one entry per item; each
    entry is a NumPy array shaped ``(n_offsets, n_choices)`` and ``(n_offsets,)``
    respectively. ``truncated_mask`` marks items skipped for exceeding the input
    length budget.
    """

    items: List[MCItem]
    logprobs: List[np.ndarray]
    pred_identities: List[np.ndarray]
    truncated_mask: np.ndarray

    def logprobs_at(self, idx: int) -> np.ndarray:
        return np.asarray(self.logprobs[idx], dtype=np.float32)

    def preds_at(self, idx: int) -> np.ndarray:
        return np.asarray(self.pred_identities[idx])

    def truncated_at(self, idx: int) -> bool:
        return bool(np.asarray(self.truncated_mask, dtype=bool)[idx])


@dataclass
class RunState:
    """Mutable state carried through calibration, construction and verification."""

    # model_name -> {"white": {...}, "black": {...}} selection dicts.
    # Each selection dict has at least "variant_id" and "template".
    prompt_selections: Dict[str, Dict[str, Dict[str, Any]]] = field(default_factory=dict)

    # model_name -> AnswersBundle (parents and background models).
    answers: Dict[str, AnswersBundle] = field(default_factory=dict)

    # parent_model_name -> list of probe dicts (Probe.to_dict()).
    pools: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
