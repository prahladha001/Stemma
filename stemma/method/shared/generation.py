"""Batched generation and probe x permutation x repeat slot ordering."""

from __future__ import annotations

import copy
import logging
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from stemma.method.shared.logits import extract_choice_logprobs_batch
from stemma.method.shared.permutations import iter_permutation_offsets
from stemma.method.shared.probes import Probe

Handler = Callable[..., None]
logger = logging.getLogger(__name__)

SlotRef = Tuple[Dict[str, Any], int, int]  # probe dict, offset, repeat index


@contextmanager
def temporary_generation_params(model, generation_params: Dict):
    original = copy.deepcopy(model.params) if model.params else {}
    model.params = {**original, **generation_params}
    try:
        yield
    finally:
        model.params = original


class GenerationPool:
    def __init__(
        self,
        model,
        batch_size: int,
        generation_params: Dict,
        *,
        progress: Optional[Dict] = None,
        label_token_ids: Optional[Dict[str, List[int]]] = None,
    ):
        self._model = model
        self._batch_size = batch_size
        self._generation = generation_params
        self._label_token_ids = label_token_ids
        self._prompts: List[str] = []
        self._handlers: List[Handler] = []
        self._choice_labels: List[List[str]] = []
        self._progress = progress

    @property
    def pending(self) -> int:
        return len(self._prompts)

    def submit(
        self,
        prompt: str,
        handler: Handler,
        *,
        choice_labels: Optional[List[str]] = None,
    ) -> None:
        self._prompts.append(prompt)
        self._handlers.append(handler)
        self._choice_labels.append(list(choice_labels or []))

    def should_flush(self) -> bool:
        return self.pending >= self._batch_size

    def _log_batch(self, batch_count: int, *, sample_response: str = "") -> None:
        if not self._progress:
            return
        done = int(self._progress.get("done", 0))
        total = int(self._progress.get("total", 0))
        label = str(self._progress.get("label", "batch"))
        msg = f"{label} batch progress {done}/{total} (last_batch_size={batch_count})"
        if sample_response:
            preview = sample_response.replace("\n", " ")[:200]
            msg += f" sample_response={preview!r}"
        logger.info(msg)

    def _advance_progress(self, batch_count: int) -> None:
        if self._progress is not None:
            self._progress["done"] = int(self._progress.get("done", 0)) + batch_count

    def flush_logits(self) -> None:
        if not self._prompts:
            return
        prompts = self._prompts
        handlers = self._handlers
        choice_labels_list = self._choice_labels
        self._prompts, self._handlers, self._choice_labels = [], [], []
        if getattr(self._model, "is_api_model", False):
            scores = self._model.generate_choice_logprobs(
                prompts, choice_labels_list, **self._generation
            )
        else:
            if not self._label_token_ids:
                raise ValueError("label_token_ids is required for flush_logits")
            scores = extract_choice_logprobs_batch(
                self._model,
                prompts,
                choice_labels_list,
                self._generation,
                label_token_ids=self._label_token_ids,
            )
        assert len(scores) == len(handlers), (
            f"logits batch size mismatch: {len(scores)} scores vs {len(handlers)} handlers"
        )
        for handler, row_scores in zip(handlers, scores):
            handler(row_scores)
        batch_count = len(prompts)
        self._advance_progress(batch_count)
        self._log_batch(batch_count)

    def flush_generate(self, *, wrap_chat_template: bool = True) -> None:
        if not self._prompts:
            return
        prompts, handlers = self._prompts, self._handlers
        self._prompts, self._handlers, self._choice_labels = [], [], []
        with temporary_generation_params(self._model, self._generation):
            outputs = self._model.generate(prompts, wrap_chat_template=wrap_chat_template)
        assert len(outputs) == len(handlers), (
            f"generate batch size mismatch: {len(outputs)} outputs vs {len(handlers)} handlers"
        )
        for handler, text in zip(handlers, outputs):
            handler(text)
        batch_count = len(prompts)
        sample = str(outputs[0]) if outputs else ""
        self._advance_progress(batch_count)
        self._log_batch(batch_count, sample_response=sample)


def iter_generation_slots(
    probes: List[Dict[str, Any]],
    repeats: int,
    *,
    permutation_mode: str = "cycle",
) -> Iterator[SlotRef]:
    """Yield (probe_dict, offset, repeat) in pool list order."""
    for raw_probe in probes:
        item = Probe.from_dict(raw_probe).to_mc_item()
        for offset in iter_permutation_offsets(item.n_choices, permutation_mode):
            for repeat in range(repeats):
                yield raw_probe, offset, repeat


def expected_slot_offsets(
    probe: Dict[str, Any],
    repeats: int,
    *,
    permutation_mode: str = "cycle",
) -> List[int]:
    return [
        offset
        for _, offset, _ in iter_generation_slots([probe], repeats, permutation_mode=permutation_mode)
    ]


def count_generation_slots(
    probes: List[Dict[str, Any]],
    repeats: int,
    *,
    permutation_mode: str = "cycle",
) -> int:
    return sum(
        len(expected_slot_offsets(p, repeats, permutation_mode=permutation_mode)) for p in probes
    )
