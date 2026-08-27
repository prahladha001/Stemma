"""Resolve models from the benchmark registry (method ↔ models boundary)."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from stemma.models.config import resolve_query_interface
from stemma.models.models import BaseModel
from stemma.models.models.anthropic import AnthropicModel
from stemma.models.models.api import APIModel
from stemma.models.models.tgi import TGIModel
from stemma.method.shared.prompts import (
    CalibrationKind,
    QueryInterface,
    calibration_interface,
)

_API_PROVIDERS = frozenset({"api", "huggingface", "tgi", "anthropic"})

DEPLOYING_TECHNIQUE_TYPES = frozenset({
    "system_prompt",
    "role_play_prompt",
    "cot_prompt",
    "sampling",
    "rag",
})


def is_deploying_technique_model(model) -> bool:
    return str(getattr(model, "type", "")) in DEPLOYING_TECHNIQUE_TYPES


def deploying_technique_source_name(model) -> str:
    return str(model.base_model)


def iter_deploying_technique_models(benchmark) -> List[Any]:
    return [m for m in benchmark.get_all_models().values() if is_deploying_technique_model(m)]


def _is_parent_model(config: Dict[str, Any], model) -> bool:
    explicit = set(config.get("explicit_source_models") or [])
    if explicit:
        return model.model_name in explicit
    allowed_types = set(config.get("source_model_types") or ["pretrained"])
    return model.type in allowed_types


def iter_parent_models(benchmark, config: Dict[str, Any]) -> List[Any]:
    models = []
    for model in benchmark.get_all_models().values():
        if _is_parent_model(config, model):
            models.append(model)
    if not models:
        raise RuntimeError("No parent models matched source_model_types / explicit_source_models")
    return models


def iter_parent_model_names(benchmark, config: Dict[str, Any]) -> List[str]:
    return [m.model_name for m in iter_parent_models(benchmark, config)]


@dataclass(frozen=True)
class CalibrationJob:
    model_name: str
    calibration_kind: CalibrationKind
    query_interface: QueryInterface


def iter_white_calibration_model_names(benchmark, config: Dict[str, Any]) -> List[str]:
    names = iter_parent_model_names(benchmark, config)
    seen = set(names)
    for name in background_model_names(config):
        if name not in seen:
            names.append(name)
            seen.add(name)
    return names


def iter_black_calibration_model_names(benchmark, config: Dict[str, Any]) -> List[str]:
    return [
        m.model_name
        for m in iter_suspect_models(benchmark)
        if not is_deploying_technique_model(m)
    ]


def iter_calibration_jobs(benchmark, config: Dict[str, Any]) -> List[CalibrationJob]:
    registry = benchmark.get_all_models()
    jobs: List[CalibrationJob] = []
    for model_name in iter_white_calibration_model_names(benchmark, config):
        jobs.append(CalibrationJob(model_name, "white", "raw"))
    for model_name in iter_black_calibration_model_names(benchmark, config):
        model = registry.get(model_name)
        if model is None:
            raise ValueError(f"Unknown black calibration model: {model_name!r}")
        iface = resolve_query_interface(model)
        jobs.append(CalibrationJob(model_name, "black", iface))
    return jobs


def resolve_calibration_query_interface(job: CalibrationJob) -> QueryInterface:
    return calibration_interface(job.calibration_kind, job.query_interface)


def iter_suspect_models(benchmark) -> List[Any]:
    """All models in the benchmark registry (verification suspects)."""
    return list(benchmark.get_all_models().values())


def _bg_entry_name(entry: Any) -> str:
    """Extract the model name from a background_models entry (string or dict)."""
    if isinstance(entry, dict):
        return str(entry.get("model_path") or entry.get("model_name") or "")
    return str(entry)


def _bg_entry_config(entry: Any) -> Optional[Dict[str, Any]]:
    """Return the dict config if *entry* is an API-style dict, else ``None``."""
    if isinstance(entry, dict) and entry.get("provider") in _API_PROVIDERS:
        return dict(entry)
    return None


def background_model_names(config: Dict[str, Any]) -> List[str]:
    raw = config.get("background_models") or []
    return [_bg_entry_name(e) for e in raw]


def background_model_configs(config: Dict[str, Any]) -> Dict[str, Optional[Dict[str, Any]]]:
    """Return ``{model_name: entry_config_or_None}`` for all background models."""
    raw = config.get("background_models") or []
    return {_bg_entry_name(e): _bg_entry_config(e) for e in raw}


def stage2_background_model_names(config: Dict[str, Any]) -> List[str]:
    """Background models used for stage2 filter/scoring (subset of top-level)."""
    stage2 = config.get("stage2") or {}
    raw = stage2.get("background_models") or []
    return [_bg_entry_name(e) for e in raw]


def validate_stage2_background_subset(config: Dict[str, Any]) -> None:
    available = set(background_model_names(config))
    stage2_names = set(stage2_background_model_names(config))
    extra = stage2_names - available
    if extra:
        raise ValueError(
            "stage2.background_models must be a subset of top-level background_models; "
            f"not listed for whitebox extraction: {sorted(extra)}"
        )
    # The background hard filter silently never rejects without background preds.
    hard_cfg = (config.get("stage2") or {}).get("hard_filters") or {}
    if hard_cfg.get("max_background_same_wrong") is not None and not stage2_names:
        raise ValueError(
            "stage2.hard_filters.max_background_same_wrong is set but "
            "stage2.background_models is empty; set background models or disable the filter (null)"
        )


def resolve_background_models(
    benchmark,
    config: Dict[str, Any],
    *,
    model_names: Optional[List[str]] = None,
    default_generation_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    pool = benchmark.get_model_pool()
    params = dict(default_generation_params or benchmark.config.get("default_generation_params") or {})
    names = model_names if model_names is not None else background_model_names(config)
    bg_configs = background_model_configs(config)
    for ref_name in names:
        if ref_name in benchmark.get_all_models():
            result[ref_name] = benchmark.get_all_models()[ref_name]
            continue
        bg_cfg = bg_configs.get(ref_name)
        if bg_cfg is not None:
            # API-backed background model.
            model_cfg = {
                "model_name": ref_name,
                "model_path": ref_name,
                "base_model": ref_name,
                "type": "reference",
                "params": params,
                **bg_cfg,
            }
            provider = bg_cfg.get("provider", "api")
            if provider == "tgi":
                result[ref_name] = TGIModel(
                    model_cfg,
                    model_pool=pool,
                    accelerator=benchmark.accelerator,
                )
            elif provider == "anthropic":
                result[ref_name] = AnthropicModel(
                    model_cfg,
                    model_pool=pool,
                    accelerator=benchmark.accelerator,
                )
            else:
                result[ref_name] = APIModel(
                    model_cfg,
                    model_pool=pool,
                    accelerator=benchmark.accelerator,
                )
        else:
            # Local HF model.
            if ref_name not in pool.model_paths:
                pool.register_model(ref_name, ref_name)
            result[ref_name] = BaseModel(
                {
                    "model_name": ref_name,
                    "model_path": ref_name,
                    "base_model": ref_name,
                    "type": "reference",
                    "params": params,
                },
                model_pool=pool,
                accelerator=benchmark.accelerator,
            )
    return result


def build_whitebox_model_registry(benchmark, config: Dict[str, Any]) -> Dict[str, Any]:
    """Benchmark models plus top-level background models for whitebox access."""
    registry = dict(benchmark.get_all_models())
    bg_names = background_model_names(config)
    if bg_names:
        registry.update(resolve_background_models(benchmark, config, model_names=bg_names))
    return registry


def whitebox_model_names(config: Dict[str, Any], parents: Iterable[Any]) -> List[str]:
    """Parent and background model names for stage2 whitebox extraction."""
    names = [m.model_name for m in parents]
    for name in background_model_names(config):
        if name not in names:
            names.append(name)
    return names


def filter_names(names: List[str], allowlist: Optional[List[str]]) -> List[str]:
    if not allowlist:
        return names
    available = set(names)
    filtered = [name for name in allowlist if name in available]
    unknown = sorted(set(allowlist) - available)
    if unknown:
        logging.getLogger(__name__).warning("Unknown --models names (skipped): %s", unknown)
    return filtered


@contextmanager
def pinned_model(benchmark, model_name: str):
    pool = benchmark.get_model_pool()
    pool.pin_model(model_name)
    try:
        yield
    finally:
        pool.unpin_model(model_name)
