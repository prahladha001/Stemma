"""Shared chat prompt formatting for benchmark model classes."""

from __future__ import annotations

from stemma.models.inference.chat_prompt import apply_chat_template_to_prompts


def resolve_instruct_system_prompt(params) -> str | None:
    """Return the active deploying-technique prompt for chat formatting."""
    for key in ("system_prompt", "role_play_prompt", "cot_prompt"):
        value = (params or {}).get(key)
        if value:
            return str(value)
    return None


def format_chat_prompts(
    tokenizer,
    prompts,
    *,
    model_name: str,
    system_prompt: str | None = None,
) -> list[str]:
    """Wrap raw user prompts with the model chat template."""
    return apply_chat_template_to_prompts(
        tokenizer,
        prompts,
        model_name=model_name,
        system_prompt=system_prompt,
    )


def format_instruct_prompts(
    model,
    tokenizer,
    prompts,
    *,
    wrap_chat_template: bool,
    system_prompt: str | None = None,
) -> list[str]:
    if not wrap_chat_template:
        return list(prompts)
    if system_prompt is None:
        system_prompt = resolve_instruct_system_prompt(model.params or {})
    return format_chat_prompts(
        tokenizer,
        prompts,
        model_name=model.model_name,
        system_prompt=system_prompt,
    )
