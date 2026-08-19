"""Shared state passed between the three Stemma stages."""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from stemma.datasets.base import MCItem

logger = logging.getLogger(__name__)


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

    def save_checkpoint(self, output_dir: str, stage: str) -> Path:
        """Save state to disk after a stage completes."""
        path = Path(output_dir) / f"checkpoint_{stage}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Checkpoint saved: %s", path)
        return path

    @staticmethod
    def load_checkpoint(output_dir: str, stage: str) -> "RunState":
        """Load state from a previous checkpoint."""
        path = Path(output_dir) / f"checkpoint_{stage}.pkl"
        with open(path, "rb") as f:
            state = pickle.load(f)
        logger.info("Checkpoint loaded: %s", path)
        return state

    @staticmethod
    def has_checkpoint(output_dir: str, stage: str) -> bool:
        return (Path(output_dir) / f"checkpoint_{stage}.pkl").exists()
