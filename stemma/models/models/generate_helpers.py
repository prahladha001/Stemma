"""Shared helpers for ModelInterface.generate()."""

from __future__ import annotations

from typing import Any, Dict, Tuple

# Not forwarded to HuggingFace model.generate().
GENERATE_CONTROL_KEYS = frozenset({
    "max_input_length",
    "decode_skip_special_tokens",
    "truncation_side",
})


def resolve_generation_params(model, tokenizer, hf_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Merge model defaults with per-call kwargs; drop sampling keys when greedy."""
    params = model.params or {}
    merged = {
        "max_new_tokens": params.get("max_new_tokens", 512),
        "do_sample": params.get("do_sample", True),
        "temperature": params.get("temperature", 0.7),
        "top_p": params.get("top_p", 0.9),
        "top_k": params.get("top_k", 50),
        "pad_token_id": tokenizer.pad_token_id,
    }
    merged.update(hf_kwargs)
    if not merged.get("do_sample", False):
        for key in ("temperature", "top_p", "top_k"):
            merged.pop(key, None)
    return merged


def split_generate_kwargs(
    kwargs: Dict[str, Any],
    params: Dict[str, Any] | None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (tokenize/decode controls, HuggingFace generation kwargs)."""
    params = params or {}
    remaining = dict(kwargs)
    controls = {
        "max_input_length": remaining.pop(
            "max_input_length", params.get("max_input_length", 512)
        ),
        "decode_skip_special_tokens": remaining.pop("decode_skip_special_tokens", True),
        # HF truncation_side=left keeps the last max_length tokens.
        "truncation_side": remaining.pop("truncation_side", "right"),
    }
    return controls, remaining


def decode_new_tokens(
    tokenizer,
    inputs,
    outputs,
    *,
    skip_special_tokens: bool,
) -> list[str]:
    texts: list[str] = []
    for i, output in enumerate(outputs):
        input_length = inputs["input_ids"][i].shape[0]
        generated_tokens = output[input_length:]
        text = tokenizer.decode(generated_tokens, skip_special_tokens=skip_special_tokens)
        texts.append(text.strip())
    return texts
