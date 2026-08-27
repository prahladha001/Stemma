"""Model accessed via HuggingFace Inference Endpoint (basic or TGI)."""

from __future__ import annotations

import math
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import requests

from stemma.models.models.interface import ModelInterface
from stemma.method.shared.logits_api import NO_CHOICE_LOGPROB, match_choice_logprobs

logger = logging.getLogger(__name__)

_MAX_RETRIES = 5
_RETRY_BACKOFF = 2.0  # seconds, doubles each retry
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Synthetic logprobs for text-based fallback when real logprobs unavailable.
_CHOSEN_LOGPROB = -0.1         # high confidence for the predicted label
_UNCHOSEN_LOGPROB = -5.0       # low confidence for other labels


def _post_with_retry(url: str, headers: Dict[str, str], body: Dict[str, Any]) -> dict:
    """POST with exponential backoff on transient errors."""
    delay = _RETRY_BACKOFF
    last_resp = None
    for attempt in range(_MAX_RETRIES):
        resp = requests.post(url, headers=headers, json=body, timeout=120)
        last_resp = resp
        if resp.status_code not in _RETRYABLE_STATUS_CODES:
            resp.raise_for_status()
            return resp.json()
        if attempt < _MAX_RETRIES - 1:
            logger.warning(
                "TGI %d from %s, retrying in %.1fs (%d/%d)",
                resp.status_code, url, delay, attempt + 1, _MAX_RETRIES,
            )
            time.sleep(delay)
            delay *= 2
    last_resp.raise_for_status()
    return last_resp.json()


class TGIModel(ModelInterface):
    """Model accessed via a HuggingFace Inference Endpoint.

    Supports both TGI endpoints (with ``details``/``top_n_tokens``) and basic
    HF Inference endpoints.  When real logprobs are unavailable, falls back to
    text generation and constructs approximate logprobs from the predicted label.
    """

    is_api_model: bool = True

    def __init__(self, config, model_pool=None, accelerator=None):
        super().__init__(config, model_pool=model_pool, accelerator=accelerator)
        self._api_base_url: str = config["api_base_url"].rstrip("/")
        self._api_key_env: str = config.get("api_key_env", "HF_TOKEN")
        self._top_n_tokens: int = int(config.get("top_n_tokens", 20))
        self._max_workers: int = int(config.get("max_workers", 1))
        self._supports_details: Optional[bool] = None  # auto-detected on first call

    def _headers(self) -> Dict[str, str]:
        api_key = os.environ.get(self._api_key_env, "")
        if not api_key:
            raise RuntimeError(
                f"API key environment variable {self._api_key_env!r} is not set"
            )
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    # -- ModelInterface overrides ------------------------------------------------

    def load_model(self, **kwargs):
        return None, None

    def encoded_prompt_length(self, prompt, **kwargs):
        return len(prompt) // 4

    def format_inference_prompts(
        self, prompts, *, wrap_chat_template=True, system_prompt=None
    ):
        return list(prompts)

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
        do_sample = params.get("do_sample", True)
        temperature = float(params.get("temperature", 0.7)) if do_sample else None
        top_p = float(params.get("top_p", 0.9)) if do_sample else None

        def _call(prompt: str) -> str:
            body: Dict[str, Any] = {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": max_tokens,
                    "do_sample": do_sample,
                    "return_full_text": False,
                },
            }
            if temperature is not None:
                body["parameters"]["temperature"] = temperature
            if top_p is not None:
                body["parameters"]["top_p"] = top_p

            data = _post_with_retry(self._api_base_url, self._headers(), body)
            if isinstance(data, list):
                return data[0].get("generated_text", "").strip()
            return data.get("generated_text", "").strip()

        return self._parallel_map(_call, prompts)

    # -- Choice log-prob extraction (Stage 2) -----------------------------------

    def _probe_details_support(self) -> bool:
        """Auto-detect whether the endpoint supports ``details``/``top_n_tokens``."""
        body: Dict[str, Any] = {
            "inputs": "Hello",
            "parameters": {
                "max_new_tokens": 1,
                "details": True,
                "top_n_tokens": 5,
                "do_sample": False,
            },
        }
        try:
            resp = requests.post(
                self._api_base_url, headers=self._headers(), json=body, timeout=30
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list):
                    data = data[0]
                if data.get("details", {}).get("top_tokens"):
                    return True
            return False
        except Exception:
            return False

    def _logprobs_via_details(
        self, prompt: str, choice_labels: List[str]
    ) -> List[float]:
        """Extract choice logprobs using TGI ``details``/``top_n_tokens``."""
        body: Dict[str, Any] = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 1,
                "details": True,
                "top_n_tokens": self._top_n_tokens,
                "do_sample": False,
            },
        }
        data = _post_with_retry(self._api_base_url, self._headers(), body)
        if isinstance(data, list):
            data = data[0]

        details = data.get("details", {})
        top_tokens_list = details.get("top_tokens", [])
        if not top_tokens_list:
            logger.warning("No top_tokens for prompt: %.100s", prompt)
            return [NO_CHOICE_LOGPROB] * len(choice_labels)

        top_lps: Dict[str, float] = {
            tok["text"]: tok["logprob"] for tok in top_tokens_list[0]
        }
        return match_choice_logprobs(top_lps, choice_labels)

    def _logprobs_via_generation(
        self, prompt: str, choice_labels: List[str]
    ) -> List[float]:
        """Fallback: generate 1 token, match it to a choice label, assign synthetic logprobs."""
        body: Dict[str, Any] = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 1,
                "do_sample": False,
                "return_full_text": False,
            },
        }
        data = _post_with_retry(self._api_base_url, self._headers(), body)
        if isinstance(data, list):
            data = data[0]

        generated = data.get("generated_text", "").strip()

        # Match generated token to a choice label.
        results: List[float] = []
        matched = False
        for label in choice_labels:
            if generated.upper().startswith(label.upper()):
                results.append(_CHOSEN_LOGPROB)
                matched = True
            else:
                results.append(_UNCHOSEN_LOGPROB)

        if not matched:
            logger.warning(
                "Generated token %r doesn't match any choice label %s for prompt: %.100s",
                generated,
                choice_labels,
                prompt,
            )
            return [NO_CHOICE_LOGPROB] * len(choice_labels)

        return results

    def generate_choice_logprobs(
        self,
        prompts: List[str],
        choice_labels_list: List[List[str]],
        **kwargs,
    ) -> List[List[float]]:
        # Auto-detect on first call.
        if self._supports_details is None:
            self._supports_details = self._probe_details_support()
            if self._supports_details:
                logger.info("Endpoint supports TGI details/top_n_tokens — using real logprobs")
            else:
                logger.warning(
                    "Endpoint does not support details/top_n_tokens — "
                    "falling back to text generation with synthetic logprobs. "
                    "Probe selection quality may be reduced."
                )

        if self._supports_details:
            def _call(prompt: str, labels: List[str]) -> List[float]:
                return self._logprobs_via_details(prompt, labels)
        else:
            def _call(prompt: str, labels: List[str]) -> List[float]:
                return self._logprobs_via_generation(prompt, labels)

        return self._parallel_map_pairs(_call, prompts, choice_labels_list)

    def generate_logits(self, prompts, **kwargs):
        raise NotImplementedError(
            "API models do not support raw logit tensors. "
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
        return f"TGIModel(name={self.model_name}, api={self._api_base_url})"
