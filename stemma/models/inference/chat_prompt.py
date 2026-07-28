"""Chat-template formatting for causal LM inference."""

from __future__ import annotations

from typing import List, Sequence


def require_chat_template(tokenizer, model_name: str) -> None:
    """Raise when explicit chat query is requested but the tokenizer has no template."""
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            f"{model_name} query_interface=chat but tokenizer has no chat_template"
        )


def _is_qwen3_tokenizer_ref(model_ref: str) -> bool:
    ref = model_ref.lower()
    return "qwen3" in ref or "qwen-3" in ref


def _qwen3_no_think_template_kwargs(tokenizer) -> dict:
    model_ref = getattr(tokenizer, "name_or_path", None) or ""
    if _is_qwen3_tokenizer_ref(model_ref):
        return {"enable_thinking": False}
    return {}


def apply_chat_template_to_prompts(
    tokenizer,
    prompts: Sequence[str],
    *,
    model_name: str,
    system_prompt: str | None = None,
) -> List[str]:
    """Format raw user prompts with the tokenizer chat template (no string fallback)."""
    require_chat_template(tokenizer, model_name)
    formatted: List[str] = []
    for prompt in prompts:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        formatted.append(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **_qwen3_no_think_template_kwargs(tokenizer),
            )
        )
    return formatted
