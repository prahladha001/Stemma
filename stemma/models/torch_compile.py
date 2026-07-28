"""Disable torch.compile / dynamo for variable-length batched inference."""

from __future__ import annotations

import os
from typing import Any


def disable_torch_compile() -> None:
    """Disable dynamo/compile globally. Safe to call multiple times."""
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

    try:
        import torch._dynamo

        torch._dynamo.config.disable = True
        torch._dynamo.config.suppress_errors = True
    except Exception:
        pass


def call_model_generate(model: Any, **kwargs: Any):
    """Call ``model.generate`` without transformers auto-compile when supported."""
    kwargs.pop("token_type_ids", None)
    try:
        return model.generate(**kwargs, disable_compile=True)
    except TypeError:
        return model.generate(**kwargs)


def clear_model_generation_compile(model: Any) -> None:
    """Clear compile settings on a loaded HF model, if present."""
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is None:
        return
    if hasattr(gen_cfg, "compile_config"):
        gen_cfg.compile_config = None
