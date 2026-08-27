"""Model accessed via OpenAI-compatible API (HuggingFace, Together, Fireworks, vLLM, etc.)."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from stemma.models.models.interface import ModelInterface
from stemma.models.models.prompts import resolve_instruct_system_prompt
from stemma.method.shared.logits_api import NO_CHOICE_LOGPROB, match_choice_logprobs

logger = logging.getLogger(__name__)

def _extract_top_logprobs(logprobs_obj) -> Dict[str, float]:
    """Extract {token: logprob} dict from API response, handling format variants.

    OpenAI format:  logprobs.content[0].top_logprobs = [TopLogprob(token, logprob), ...]
    HuggingFace:    logprobs.top_logprobs = [{"token": logprob, ...}, ...]
                    (logprobs.content is None)
    """
    if logprobs_obj is None:
        return {}
    # OpenAI / standard format: content[0].top_logprobs
    content = getattr(logprobs_obj, "content", None)
    if content:
        return {lp.token: lp.logprob for lp in content[0].top_logprobs}
    # HuggingFace TGI format: top_logprobs is a list of dicts
    raw_top = getattr(logprobs_obj, "top_logprobs", None)
    if raw_top and isinstance(raw_top, list) and isinstance(raw_top[0], dict):
        return dict(raw_top[0])
    return {}


_HF_INFERENCE_URL_TEMPLATE = (
    "https://router.huggingface.co/hf-inference/models/{model_id}/v1"
)


def _resolve_api_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve provider shorthand into explicit api_base_url and api_model_id."""
    provider = config.get("provider", "api")
    if provider == "huggingface":
        model_path = config.get("model_path") or config.get("api_model_id")
        if not model_path:
            raise ValueError(
                "provider: huggingface requires model_path or api_model_id"
            )
        return {
            "api_base_url": config.get(
                "api_base_url",
                _HF_INFERENCE_URL_TEMPLATE.format(model_id=model_path),
            ),
            "api_model_id": config.get("api_model_id", model_path),
            "api_key_env": config.get("api_key_env", "HF_TOKEN"),
        }
    # Generic OpenAI-compatible provider.
    if not config.get("api_base_url"):
        raise ValueError("provider: api requires api_base_url")
    return {
        "api_base_url": config["api_base_url"],
        "api_model_id": config.get("api_model_id")
        or config.get("model_path")
        or config.get("model_name"),
        "api_key_env": config.get("api_key_env", "OPENAI_API_KEY"),
    }


class APIModel(ModelInterface):
    """Model accessed via an OpenAI-compatible API with logprobs support."""

    is_api_model: bool = True

    def __init__(self, config, model_pool=None, accelerator=None):
        super().__init__(config, model_pool=model_pool, accelerator=accelerator)
        resolved = _resolve_api_config(config)
        self._api_base_url: str = resolved["api_base_url"]
        self._api_model_id: str = resolved["api_model_id"]
        self._api_key_env: str = resolved["api_key_env"]
        self._top_logprobs: int = int(config.get("top_logprobs", 20))
        self._max_workers: int = int(config.get("max_workers", 4))
        self._client = None
        # Base/pretrained models use /v1/completions; instruct models use /v1/chat/completions.
        self._use_completions: bool = config.get("query_interface") == "raw"

    @property
    def client(self):
        if self._client is None:
            import openai

            api_key = os.environ.get(self._api_key_env, "")
            if not api_key:
                raise RuntimeError(
                    f"API key environment variable {self._api_key_env!r} is not set"
                )
            self._client = openai.OpenAI(
                base_url=self._api_base_url,
                api_key=api_key,
            )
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

    def _build_messages(
        self, prompt: str, *, system_prompt: Optional[str] = None
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _system_prompt(self) -> Optional[str]:
        return resolve_instruct_system_prompt(self.params)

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
        temperature = float(params.get("temperature", 0.7)) if do_sample else 0.0
        top_p = float(params.get("top_p", 0.9)) if do_sample else 1.0

        if self._use_completions:
            def _call(prompt: str) -> str:
                response = self.client.completions.create(
                    model=self._api_model_id,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
                return response.choices[0].text.strip()
        else:
            sys_prompt = system_prompt or self._system_prompt()

            def _call(prompt: str) -> str:
                messages = self._build_messages(prompt, system_prompt=sys_prompt)
                effective_max = max_tokens
                # Reasoning models (e.g. DeepSeek-R1) consume tokens on chain-of-thought
                # before producing content.  If content comes back None the budget was
                # too small — retry once with a larger allowance.
                for attempt in range(2):
                    response = self.client.chat.completions.create(
                        model=self._api_model_id,
                        messages=messages,
                        max_tokens=effective_max,
                        temperature=temperature,
                        top_p=top_p,
                    )
                    content = response.choices[0].message.content
                    if content is not None:
                        return content.strip()
                    if attempt == 0:
                        effective_max = max(max_tokens * 16, 4096)
                        logger.debug(
                            "content=None (reasoning model?), retrying with max_tokens=%d",
                            effective_max,
                        )
                # Final fallback: try reasoning_content, else empty string.
                msg = response.choices[0].message
                reasoning = getattr(msg, "reasoning_content", None) or (
                    msg.model_dump().get("reasoning_content")
                )
                if reasoning:
                    logger.warning(
                        "Using reasoning_content as fallback for model %s",
                        self._api_model_id,
                    )
                    return reasoning.strip()
                return ""

        return self._parallel_map(_call, prompts)

    # -- Choice log-prob extraction (Stage 2) -----------------------------------

    def generate_choice_logprobs(
        self,
        prompts: List[str],
        choice_labels_list: List[List[str]],
        **kwargs,
    ) -> List[List[float]]:
        if self._use_completions:
            def _call(prompt: str, choice_labels: List[str]) -> List[float]:
                response = self.client.completions.create(
                    model=self._api_model_id,
                    prompt=prompt,
                    max_tokens=1,
                    temperature=0.0,
                    logprobs=self._top_logprobs,
                )
                # /v1/completions returns logprobs.top_logprobs as a list of dicts
                lp_obj = response.choices[0].logprobs
                if lp_obj is None or not lp_obj.top_logprobs:
                    logger.warning(
                        "API returned no logprobs for prompt: %.100s", prompt
                    )
                    return [NO_CHOICE_LOGPROB] * len(choice_labels)
                top_lps = lp_obj.top_logprobs[0]  # dict {token: logprob}
                result = match_choice_logprobs(top_lps, choice_labels)
                missing = [
                    label
                    for label, lp in zip(choice_labels, result)
                    if lp <= NO_CHOICE_LOGPROB
                ]
                if missing:
                    logger.warning(
                        "Choice labels %s not in top-%d logprobs for prompt: %.100s",
                        missing, self._top_logprobs, prompt,
                    )
                return result
        else:
            sys_prompt = self._system_prompt()

            def _call(prompt: str, choice_labels: List[str]) -> List[float]:
                messages = self._build_messages(prompt, system_prompt=sys_prompt)
                response = self.client.chat.completions.create(
                    model=self._api_model_id,
                    messages=messages,
                    max_tokens=1,
                    temperature=0.0,
                    logprobs=True,
                    top_logprobs=self._top_logprobs,
                )
                top_lps = _extract_top_logprobs(response.choices[0].logprobs)
                if not top_lps:
                    logger.warning(
                        "API returned no logprobs for prompt: %.100s", prompt
                    )
                    return [NO_CHOICE_LOGPROB] * len(choice_labels)

                result = match_choice_logprobs(top_lps, choice_labels)

                missing = [
                    label
                    for label, lp in zip(choice_labels, result)
                    if lp <= NO_CHOICE_LOGPROB
                ]
                if missing:
                    logger.warning(
                        "Choice labels %s not in top-%d logprobs for prompt: %.100s",
                        missing,
                        self._top_logprobs,
                        prompt,
                    )
                return result

        return self._parallel_map_pairs(_call, prompts, choice_labels_list)

    def generate_logits(self, prompts, **kwargs):
        raise NotImplementedError(
            "API models do not support raw logit tensors. "
            "Use generate_choice_logprobs() instead."
        )

    # -- Helpers ----------------------------------------------------------------

    def _parallel_map(self, fn, items: list) -> list:
        """Run ``fn`` over items with thread-based parallelism."""
        if len(items) <= 1:
            return [fn(item) for item in items]
        results = [None] * len(items)
        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            futures = {pool.submit(fn, item): i for i, item in enumerate(items)}
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        return results

    def _parallel_map_pairs(self, fn, items_a: list, items_b: list) -> list:
        """Run ``fn(a, b)`` over paired items with thread-based parallelism."""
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
            f"APIModel(name={self.model_name}, "
            f"api={self._api_base_url}, model_id={self._api_model_id})"
        )
