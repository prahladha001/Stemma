"""Shared state passed between the three Stemma stages."""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from stemma.datasets.base import MCItem

logger = logging.getLogger(__name__)


def _safe_filename(model_name: str) -> str:
    """Convert a model name to a safe filename (``/`` → ``__``)."""
    return model_name.replace("/", "__")


def _unsafe_filename(filename: str) -> str:
    """Reverse :func:`_safe_filename` (``__`` → ``/``)."""
    return filename.replace("__", "/")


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

    # --- Per-model persistence -------------------------------------------------

    @staticmethod
    def _state_dir(output_dir: str, category: str) -> Path:
        p = Path(output_dir) / "state" / category
        p.mkdir(parents=True, exist_ok=True)
        return p

    # -- calibration --

    def save_calibration(self, output_dir: str, model_name: str) -> Path:
        selection = self.prompt_selections.get(model_name)
        if selection is None:
            raise KeyError(f"No prompt_selections entry for {model_name!r}")
        path = self._state_dir(output_dir, "calibration") / f"{_safe_filename(model_name)}.pkl"
        with open(path, "wb") as f:
            pickle.dump(selection, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved calibration: %s", path)
        return path

    def load_calibration(self, output_dir: str, model_name: str) -> None:
        path = self._state_dir(output_dir, "calibration") / f"{_safe_filename(model_name)}.pkl"
        with open(path, "rb") as f:
            self.prompt_selections[model_name] = pickle.load(f)

    @staticmethod
    def has_calibration(output_dir: str, model_name: str) -> bool:
        return (Path(output_dir) / "state" / "calibration" / f"{_safe_filename(model_name)}.pkl").exists()

    def load_all_calibrations(self, output_dir: str) -> None:
        d = Path(output_dir) / "state" / "calibration"
        if not d.exists():
            return
        for p in sorted(d.glob("*.pkl")):
            name = _unsafe_filename(p.stem)
            with open(p, "rb") as f:
                self.prompt_selections[name] = pickle.load(f)
        logger.info("Loaded %d calibrations from %s", len(self.prompt_selections), d)

    # -- extraction --

    def save_extraction(self, output_dir: str, model_name: str) -> Path:
        bundle = self.answers.get(model_name)
        if bundle is None:
            raise KeyError(f"No answers entry for {model_name!r}")
        path = self._state_dir(output_dir, "extraction") / f"{_safe_filename(model_name)}.pkl"
        with open(path, "wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved extraction: %s", path)
        return path

    def load_extraction(self, output_dir: str, model_name: str) -> None:
        path = self._state_dir(output_dir, "extraction") / f"{_safe_filename(model_name)}.pkl"
        with open(path, "rb") as f:
            self.answers[model_name] = pickle.load(f)

    @staticmethod
    def has_extraction(output_dir: str, model_name: str) -> bool:
        return (Path(output_dir) / "state" / "extraction" / f"{_safe_filename(model_name)}.pkl").exists()

    def load_all_extractions(self, output_dir: str) -> None:
        d = Path(output_dir) / "state" / "extraction"
        if not d.exists():
            return
        for p in sorted(d.glob("*.pkl")):
            name = _unsafe_filename(p.stem)
            with open(p, "rb") as f:
                self.answers[name] = pickle.load(f)
        logger.info("Loaded %d extractions from %s", len(self.answers), d)

    # -- pools --

    def save_pool(self, output_dir: str, model_name: str) -> Path:
        pool = self.pools.get(model_name)
        if pool is None:
            raise KeyError(f"No pools entry for {model_name!r}")
        path = self._state_dir(output_dir, "pools") / f"{_safe_filename(model_name)}.pkl"
        with open(path, "wb") as f:
            pickle.dump(pool, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved pool: %s (%d probes)", path, len(pool))
        return path

    def load_pool(self, output_dir: str, model_name: str) -> None:
        path = self._state_dir(output_dir, "pools") / f"{_safe_filename(model_name)}.pkl"
        with open(path, "rb") as f:
            self.pools[model_name] = pickle.load(f)

    @staticmethod
    def has_pool(output_dir: str, model_name: str) -> bool:
        return (Path(output_dir) / "state" / "pools" / f"{_safe_filename(model_name)}.pkl").exists()

    def load_all_pools(self, output_dir: str) -> None:
        d = Path(output_dir) / "state" / "pools"
        if not d.exists():
            return
        for p in sorted(d.glob("*.pkl")):
            name = _unsafe_filename(p.stem)
            with open(p, "rb") as f:
                self.pools[name] = pickle.load(f)
        logger.info("Loaded %d pools from %s", len(self.pools), d)

    # -- verification --

    # -- generations (precomputed suspect responses for all dataset items) --

    @staticmethod
    def save_suspect_generations(
        output_dir: str,
        suspect_name: str,
        generations_by_item: Dict[str, Any],
    ) -> Path:
        """Save full-dataset generations keyed by item_id.

        *generations_by_item* maps ``item_id`` → ``{"slots": [...]}``.
        """
        d = Path(output_dir) / "state" / "generations"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{_safe_filename(suspect_name)}.pkl"
        with open(path, "wb") as f:
            pickle.dump(
                {"suspect_name": suspect_name, "items": generations_by_item},
                f, protocol=pickle.HIGHEST_PROTOCOL,
            )
        logger.info("Saved generations: %s (%d items)", path, len(generations_by_item))
        return path

    @staticmethod
    def has_suspect_generations(output_dir: str, suspect_name: str) -> bool:
        return (Path(output_dir) / "state" / "generations" / f"{_safe_filename(suspect_name)}.pkl").exists()

    @staticmethod
    def load_suspect_generations(output_dir: str, suspect_name: str) -> Dict[str, Any]:
        """Return ``{item_id: {"slots": [...]}}`` for a suspect."""
        path = Path(output_dir) / "state" / "generations" / f"{_safe_filename(suspect_name)}.pkl"
        with open(path, "rb") as f:
            data = pickle.load(f)
        logger.info("Loaded generations for %s (%d items)", suspect_name, len(data["items"]))
        return data["items"]

    # -- verification --

    @staticmethod
    def save_verification(
        output_dir: str,
        parent_name: str,
        suspect_name: str,
        data: Dict[str, Any],
    ) -> Path:
        d = Path(output_dir) / "state" / "verification"
        d.mkdir(parents=True, exist_ok=True)
        fname = f"{_safe_filename(parent_name)}__{_safe_filename(suspect_name)}.pkl"
        path = d / fname
        with open(path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved verification: %s", path)
        return path

    @staticmethod
    def has_verification(output_dir: str, parent_name: str, suspect_name: str) -> bool:
        fname = f"{_safe_filename(parent_name)}__{_safe_filename(suspect_name)}.pkl"
        return (Path(output_dir) / "state" / "verification" / fname).exists()

    @staticmethod
    def load_verification(output_dir: str, parent_name: str, suspect_name: str) -> Dict[str, Any]:
        fname = f"{_safe_filename(parent_name)}__{_safe_filename(suspect_name)}.pkl"
        path = Path(output_dir) / "state" / "verification" / fname
        with open(path, "rb") as f:
            return pickle.load(f)

    @staticmethod
    def load_all_verifications(output_dir: str) -> List[Tuple[str, str, Dict[str, Any]]]:
        """Return ``[(parent, suspect, data), ...]`` for all cached pairs."""
        d = Path(output_dir) / "state" / "verification"
        if not d.exists():
            return []
        results: List[Tuple[str, str, Dict[str, Any]]] = []
        for p in sorted(d.glob("*.pkl")):
            stem = p.stem
            # filename is  safe(parent)__safe(suspect)
            # We split on the *first* occurrence of a quadruple-underscore
            # boundary produced by two adjacent _safe_filename results.
            # However the separator between parent and suspect is always
            # exactly "__" inserted by save_verification.  Because
            # _safe_filename itself converts "/" to "__", a model name
            # like "a/b" becomes "a__b".  The full filename for parent
            # "a/b" and suspect "c/d" would be "a__b__c__d".  We cannot
            # split naively on "__" — instead we need to match against
            # known model names.  For robustness we store the names
            # inside the pickle.
            with open(p, "rb") as f:
                data = pickle.load(f)
            parent = data.get("parent_name", "")
            suspect = data.get("suspect_name", "")
            results.append((parent, suspect, data))
        logger.info("Loaded %d verification results from %s", len(results), d)
        return results
