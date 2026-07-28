"""Resolve torch dtype for HuggingFace model loading."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

_DTYPE_ALIASES = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def device_supports_bfloat16() -> bool:
    """Return True when CUDA bf16 inference is expected to work on the current device."""
    if not torch.cuda.is_available():
        return False
    if hasattr(torch.cuda, "is_bf16_supported"):
        return bool(torch.cuda.is_bf16_supported())
    major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
    return major >= 8


def adapt_dtype_for_device(
    dtype: torch.dtype,
    *,
    model_name: str | None = None,
) -> torch.dtype:
    """Downgrade bfloat16 to float16 when the active GPU lacks bf16 support."""
    if dtype != torch.bfloat16 or device_supports_bfloat16():
        return dtype
    target = model_name or "model"
    logger.warning(
        "GPU does not support bfloat16; falling back to float16 for %s",
        target,
    )
    return torch.float16


def parse_torch_dtype(name: str) -> torch.dtype:
    key = str(name).strip().lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"Unsupported torch_dtype {name!r}; expected one of {sorted(_DTYPE_ALIASES)}")
    return _DTYPE_ALIASES[key]


def resolve_model_torch_dtype(
    model_name: str,
    model_path: str,
    *,
    explicit: str | torch.dtype | None = None,
) -> torch.dtype:
    if explicit is not None:
        if isinstance(explicit, torch.dtype):
            dtype = explicit
        else:
            dtype = parse_torch_dtype(explicit)
    else:
        dtype = torch.float16
    return adapt_dtype_for_device(dtype, model_name=model_name)
