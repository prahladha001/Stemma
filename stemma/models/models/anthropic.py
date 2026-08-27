"""Model accessed via the Anthropic API (Claude family)."""

from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

from stemma.datasets.labels import AMBIGUOUS
from stemma.method.shared.extract import _extract_answer
from stemma.method.shared.logits_api import NO_CHOICE_LOGPROB
from stemma.models.models.interface import ModelInterface

logger = logging.getLogger(__name__)


def _text_to_fake_logprobs(text: str, choice_labels: List[str]) -> List[float]:
    """Convert a greedy text answer to one-hot fake logprobs.

    The chosen label gets 0.0; all others get NO_CHOICE_LOGPROB (-1e9).
    AMBIGUOUS or unrecognised answers return all NO_CHOICE_LOGPROB so the item
    fails the stability filter rather than silently biasing selection.
    """
    answer = _extract_answer(text, choice_labels)
    if not answer or answer == AMBIGUOUS:
        return [NO_CHOICE_LOGPROB] * len(choice_labels)
    answer_up = answer.upper()
    return [
        0.0 if label.upper() == answer_up else NO_CHOICE_LOGPROB
        for label in choice_labels
    ]


class AnthropicModel(ModelInterface):
    """Claude models accessed via the Anthropic Messages API.

    The current Anthropic SDK does not expose temperature/top_p or token
    logprobs.  Two approximation modes are provided for Stage 2:

    ``logprob_mode: text`` (default)
        One call per prompt; the chosen label receives logprob 0.0 and all
        others get NO_CHOICE_LOGPROB.  This preserves **stability**
        (consistency across permutations) and **specificity** (background-model
        agreement) filters but makes **robustness** meaningless — set
        ``min_wrong_top_margin: null`` in the Stemma config.

    ``logprob_mode: monte_carlo``
        ``monte_carlo_samples`` independent calls per prompt.  Vote counts are
        converted to Laplace-smoothed log-frequencies so all three probe
        filters work, at N× the API cost.  Variance comes from the model's own
        sampling (the API no longer exposes explicit temperature control).
    """

    is_api_model: bool = True

    def __init__(self, config, model_pool=None, accelerator=None):
        super().__init__(config, model_pool=model_pool, accelerator=accelerator)
        self._api_model_id: str = (
            config.get("api_model_id")
            or config.get("model_path")
            or config.get("model_name")
        )
        self._api_key_env: str = config.get("api_key_env", "ANTHROPIC_API_KEY")
        self._max_workers: int = int(config.get("max_workers", 4))
        self._logprob_mode: str = config.get("logprob_mode", "text")
        self._monte_carlo_samples: int = int(config.get("monte_carlo_samples", 16))
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import anthropic

            api_key = os.environ.get(self._api_key_env, "")
            if not api_key:
                raise RuntimeError(
                    f"API key environment variable {self._api_key_env!r} is not set"
                )
            self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    # -- ModelInterface overrides ------------------------------------------------

    def load_model(self, **kwargs):
        return None, None

    def encoded_prompt_length(self, prompt, **kwargs):
        return len(prompt) // 4

    def format_inference_prompts(
        self, prompts, *, wrap_chat_template=True, system_prompt=None
    ):
        return list(prompts)

    def _build_messages(self, prompt: str) -> List[Dict]:
        return [{"role": "user", "content": prompt}]

    def _system_prompt(self) -> Optional[str]:
        params = self.params or {}
        return params.get("system_prompt")

    # -- Core API call -----------------------------------------------------------

    def _call_once(self, prompt: str, max_tokens: int) -> str:
        """Single Anthropic messages.create call; returns stripped text.

        Note: the current Anthropic SDK does not accept temperature or top_p
        directly — sampling behaviour is controlled by the API internally.
        """
        system = self._system_prompt()
        kwargs: Dict = dict(
            model=self._api_model_id,
            max_tokens=max_tokens,
            messages=self._build_messages(prompt),
        )
        if system:
            kwargs["system"] = system
        response = self.client.messages.create(**kwargs)
        block = response.content[0] if response.content else None
        if block is None:
            return ""
        return (getattr(block, "text", "") or "").strip()

    # -- Text generation (Stage 1 & 3) -----------------------------------------

    def generate(
        self,
        prompts,
        *,
        wrap_chat_template: bool = True,
        system_prompt: str | None = None,
        **kwargs,
    ):
        params = self.params or {}
        max_tokens = int(params.get("max_new_tokens", 512))

        def _call(prompt: str) -> str:
            return self._call_once(prompt, max_tokens)

        return self._parallel_map(_call, list(prompts))

    # -- Choice log-prob extraction (Stage 2) -----------------------------------

    def generate_choice_logprobs(
        self,
        prompts: List[str],
        choice_labels_list: List[List[str]],
        **kwargs,
    ) -> List[List[float]]:
        if self._logprob_mode == "monte_carlo":
            return self._mc_logprobs(prompts, choice_labels_list)
        return self._text_logprobs(prompts, choice_labels_list)

    def _text_logprobs(
        self,
        prompts: List[str],
        choice_labels_list: List[List[str]],
    ) -> List[List[float]]:
        """Single call per prompt → one-hot fake logprobs (drops robustness filter)."""

        def _call(prompt: str, choice_labels: List[str]) -> List[float]:
            text = self._call_once(prompt, max_tokens=5)
            result = _text_to_fake_logprobs(text, choice_labels)
            if all(v <= NO_CHOICE_LOGPROB for v in result):
                logger.warning(
                    "AnthropicModel: could not extract choice from %r for labels %s",
                    text[:80],
                    choice_labels,
                )
            return result

        return self._parallel_map_pairs(_call, prompts, choice_labels_list)

    def _mc_logprobs(
        self,
        prompts: List[str],
        choice_labels_list: List[List[str]],
    ) -> List[List[float]]:
        """N independent calls → Laplace-smoothed log-frequency estimates.

        Variance comes from the model's own sampling; temperature is not
        controllable via the current Anthropic SDK.
        """
        n = self._monte_carlo_samples

        def _call(prompt: str, choice_labels: List[str]) -> List[float]:
            counts: Dict[str, int] = {label.upper(): 0 for label in choice_labels}
            for _ in range(n):
                text = self._call_once(prompt, max_tokens=5)
                answer = _extract_answer(text, choice_labels)
                if answer and answer != AMBIGUOUS and answer.upper() in counts:
                    counts[answer.upper()] += 1
            total = sum(counts.values())
            if total == 0:
                logger.warning(
                    "AnthropicModel: all %d MC samples were ambiguous for labels %s",
                    n,
                    choice_labels,
                )
                return [NO_CHOICE_LOGPROB] * len(choice_labels)
            alpha = 0.5
            denom = total + alpha * len(choice_labels)
            return [
                math.log((counts[label.upper()] + alpha) / denom)
                for label in choice_labels
            ]

        return self._parallel_map_pairs(_call, prompts, choice_labels_list)

    def generate_logits(self, prompts, **kwargs):
        raise NotImplementedError(
            "Anthropic API does not expose raw logits. "
            "Use generate_choice_logprobs() instead."
        )

    # -- Helpers ----------------------------------------------------------------

    def _parallel_map(self, fn, items: list) -> list:
        if len(items) <= 1:
            return [fn(item) for item in items]
        results = [None] * len(items)
        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            futures = {pool.submit(fn, item): i for i, item in enumerate(items)}
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        return results

    def _parallel_map_pairs(self, fn, items_a: list, items_b: list) -> list:
        assert len(items_a) == len(items_b)
        if len(items_a) <= 1:
            return [fn(a, b) for a, b in zip(items_a, items_b)]
        results = [None] * len(items_a)
        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            futures = {
                pool.submit(fn, a, b): i
                for i, (a, b) in enumerate(zip(items_a, items_b))
            }
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        return results

    def __str__(self):
        return (
            f"AnthropicModel(name={self.model_name}, "
            f"model_id={self._api_model_id}, logprob_mode={self._logprob_mode})"
        )
