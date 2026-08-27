"""Explicit black-box query interface from benchmark config (no heuristics)."""

from __future__ import annotations

from typing import Literal

QueryInterface = Literal["raw", "chat"]
VALID_QUERY_INTERFACES = frozenset({"raw", "chat"})

# YAML keys that describe the model entry, not generation behavior.
_MODEL_METADATA_KEYS = frozenset({
    "model_name",
    "model_path",
    "type",
    "torch_dtype",
    "dataset_name",
    "retriever_model_name",
    "num_of_retrieved_docs",
    # API provider keys (not generation params).
    "provider",
    "api_base_url",
    "api_key_env",
    "api_model_id",
    "top_logprobs",
    "max_workers",
    # Anthropic-specific keys.
    "logprob_mode",
    "monte_carlo_samples",
})


def parse_query_interface(raw: object, *, field_label: str) -> QueryInterface:
    if raw is None:
        return "raw"
    value = str(raw).strip().lower()
    if value not in VALID_QUERY_INTERFACES:
        raise ValueError(f"{field_label} must be 'raw' or 'chat', got {raw!r}")
    return value  # type: ignore[return-value]


def resolve_query_interface(model) -> QueryInterface:
    """Read query_interface from model.params; default raw."""
    params = getattr(model, "params", None) or {}
    return parse_query_interface(
        params.get("query_interface"),
        field_label=f"model {getattr(model, 'model_name', '?')!r} query_interface",
    )


def should_wrap_chat_template(model) -> bool:
    return resolve_query_interface(model) == "chat"


def merge_model_params(default_generation_params: dict, entry: dict) -> dict:
    """Merge default generation params with per-entry overrides."""
    merged = dict(default_generation_params or {})
    for key, value in (entry or {}).items():
        if key in _MODEL_METADATA_KEYS:
            continue
        if key == "query_interface":
            merged[key] = parse_query_interface(
                value,
                field_label=f"model {entry.get('model_name', '?')!r} query_interface",
            )
        else:
            merged[key] = value
    return merged


def instruct_base_params(default_generation_params: dict, instruct_model: dict | None) -> dict:
    """Defaults plus instruct-model settings inherited by derived variants."""
    return merge_model_params(default_generation_params, instruct_model or {})
