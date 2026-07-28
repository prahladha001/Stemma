"""Method config helpers and YAML loading."""

from __future__ import annotations

import logging
import os
import warnings
from typing import Any, Dict

import yaml

# --- YAML load + stemma-only batch_size --------------------------------------

SHARED_BATCH_KEY = "batch_size"


def _set_generation_batch(target: Dict[str, Any], size: int) -> None:
    target.setdefault("generation", {})["batch_size"] = size


def apply_shared_batch_config(config: Dict[str, Any]) -> None:
    """Fan top-level batch_size into stage1/2/3 generation configs."""
    if SHARED_BATCH_KEY not in config:
        return
    size = int(config.pop(SHARED_BATCH_KEY))
    stage1 = config.setdefault("stage1", {})
    for kind in ("white", "black"):
        _set_generation_batch(stage1.setdefault(kind, {}), size)
    _set_generation_batch(config.setdefault("stage2", {}), size)
    _set_generation_batch(config.setdefault("stage3", {}), size)


def _deep_merge_dict(base: dict, override: dict) -> dict:
    """Recursively merge override into base; override wins at leaves and replaces lists."""
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_config_path(file_path: str, extends: str) -> str:
    if os.path.isabs(extends):
        return extends
    relative_to_file = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(file_path)), extends)
    )
    if os.path.exists(relative_to_file):
        return relative_to_file
    relative_to_cwd = os.path.abspath(extends)
    if os.path.exists(relative_to_cwd):
        return relative_to_cwd
    raise FileNotFoundError(f"Config extends target not found: {extends!r} (from {file_path})")


def load_config(file_path, *, _stack: set[str] | None = None):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Config file {file_path} does not exist.")
    abs_path = os.path.abspath(file_path)
    stack = set(_stack or ())
    if abs_path in stack:
        chain = " -> ".join(sorted(stack | {abs_path}))
        raise ValueError(f"Config inheritance cycle: {chain}")
    stack.add(abs_path)

    with open(abs_path, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f) or {}

    extends = config_dict.pop("extends", None)
    if extends is None:
        result = config_dict
    else:
        base_path = _resolve_config_path(abs_path, str(extends))
        base = load_config(base_path, _stack=stack)
        result = _deep_merge_dict(base, config_dict)

    apply_shared_batch_config(result)
    return result


def suppress_transformers_generation_flag_warnings() -> None:
    """Hide Transformers warnings when greedy decode receives sampling kwargs."""
    warnings.filterwarnings(
        "ignore",
        message=".*generation flags are not valid.*",
    )
    for logger_name in (
        "transformers",
        "transformers.generation",
        "transformers.generation.utils",
    ):
        logging.getLogger(logger_name).setLevel(logging.ERROR)


# --- Stage config helpers ----------------------------------------------------


def stage1_white_generation_config(config: Dict[str, Any]) -> Dict[str, Any]:
    stage1 = config.get("stage1") or {}
    white = stage1.get("white") or {}
    return dict(white.get("generation") or {})


def resolve_stage1_black_generation(config: Dict[str, Any]) -> Dict[str, Any]:
    """Black calibration generation from stage1.black.generation only."""
    stage1 = config.get("stage1") or {}
    black = stage1.get("black") or {}
    if "generation" not in black:
        raise ValueError("stage1.black.generation must be set explicitly")
    return stage_pipeline_generation(black.get("generation"))


GENERATION_SAMPLING_KEYS = ("do_sample", "temperature", "top_p", "top_k")
GENERATION_PERF_KEYS = ("max_new_tokens", "max_input_length")
STAGE3_GENERATION_KEYS = GENERATION_SAMPLING_KEYS + GENERATION_PERF_KEYS


def resolve_batch_size(
    config: Dict[str, Any],
    stage_key: str,
    default: int,
    *,
    generation: Dict[str, Any] | None = None,
) -> int:
    """Inference batch size: stage generation config, else default."""
    if generation is not None and "batch_size" in generation:
        return int(generation["batch_size"])
    gen = (config.get(stage_key) or {}).get("generation") or {}
    if "batch_size" in gen:
        return int(gen["batch_size"])
    nested = config.get(stage_key) or {}
    for subkey in ("white", "black"):
        sub_gen = (nested.get(subkey) or {}).get("generation") or {}
        if "batch_size" in sub_gen:
            return int(sub_gen["batch_size"])
    return int(default)


def stage_pipeline_generation(stage_generation: Dict[str, Any] | None) -> Dict[str, Any]:
    """Stage1/2 forward params from stemma stage config only (batch_size excluded)."""
    gen = dict(stage_generation or {})
    gen.pop("batch_size", None)
    return gen


def merge_stage3_generation(
    benchmark_config: Dict[str, Any],
    model,
    stage3_generation: Dict[str, Any] | None,
) -> Dict[str, Any]:
    """Per-suspect generation: benchmark defaults, then stage3, then sampling overrides.

    Unset stage3 keys inherit ``default_generation_params`` from the benchmark
    config (main/deploy moderate sampling by default). Every registry model also
    inherits those defaults into ``model.params``; sampling keys from
    ``model.params`` are applied only for ``type == "sampling"`` deploying
    techniques.
    """
    merged = dict(benchmark_config.get("default_generation_params") or {})
    stage_gen = dict(stage3_generation or {})
    model_params = getattr(model, "params", None) or {}

    for key in STAGE3_GENERATION_KEYS:
        if key in stage_gen:
            merged[key] = stage_gen[key]

    if str(getattr(model, "type", "")) == "sampling":
        for key in GENERATION_SAMPLING_KEYS:
            if key in model_params:
                merged[key] = model_params[key]

    if not merged.get("do_sample", False):
        for key in ("temperature", "top_p", "top_k"):
            merged.pop(key, None)

    merged.pop("batch_size", None)
    return merged


def effective_repeats(config: Dict[str, Any], generation: Dict[str, Any]) -> int:
    """Greedy (do_sample=false) uses 1 repeat; sampling uses stage3.repeats_per_permutation."""
    configured = int((config.get("stage3") or {}).get("repeats_per_permutation", 1))
    if configured < 1:
        raise ValueError(f"stage3.repeats_per_permutation must be >= 1, got {configured}")
    if not generation.get("do_sample", False):
        return 1
    return configured
