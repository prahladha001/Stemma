"""Load stemma metrics matrices and benchmark model registries."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import yaml

# name -> {type, model_family, pretrained_model}
ModelRegistry = Dict[str, Dict[str, Any]]

BENCHMARK_BY_TAG = {
    "deploy": "configs/benchmark_deploy.yaml",
    "raw": "configs/benchmark_raw.yaml",
    "main": "configs/benchmark_main.yaml",
}
DEFAULT_BENCHMARK_CONFIG = "configs/benchmark_main.yaml"


def infer_benchmark_config(metrics_path: Path) -> str:
    """Pick benchmark yaml from the metrics file parent directory name."""
    return BENCHMARK_BY_TAG.get(metrics_path.parent.name, DEFAULT_BENCHMARK_CONFIG)


def load_metrics_matrix(path: Path) -> pd.DataFrame:
    """Load stemma metrics.csv (source_model x suspects) into a long table."""
    wide = pd.read_csv(path)
    if "source_model" not in wide.columns:
        raise ValueError(f"{path}: expected a 'source_model' column")
    long = wide.melt(id_vars=["source_model"], var_name="suspect_model", value_name="score")
    long["score"] = pd.to_numeric(long["score"], errors="coerce")
    return long.dropna(subset=["score"]).reset_index(drop=True)


def _add(
    registry: ModelRegistry,
    *,
    name: str,
    model_type: str,
    model_family: str,
    pretrained_model: str | None,
) -> None:
    if not name:
        return
    registry[name] = {
        "type": model_type,
        "model_family": model_family,
        "pretrained_model": pretrained_model,
    }


def load_benchmark_registry(benchmark_config: str | Path) -> ModelRegistry:
    """Build a name->metadata map from a configs/benchmark_*.yaml file (no weights)."""
    path = Path(benchmark_config)
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    registry: ModelRegistry = {}
    deploying = config.get("deploying_techniques") or {}

    for family in config.get("models") or []:
        family_name = str(family.get("model_family") or "")
        pretrained = family.get("pretrained_model") or {}
        instruct = family.get("instruct_model") or {}
        pretrained_name = pretrained.get("model_name")
        instruct_name = instruct.get("model_name")

        _add(
            registry,
            name=str(pretrained_name or ""),
            model_type="pretrained",
            model_family=family_name,
            pretrained_model=pretrained_name,
        )
        _add(
            registry,
            name=str(instruct_name or ""),
            model_type="instruct",
            model_family=family_name,
            pretrained_model=pretrained_name,
        )

        predeployed = family.get("predeployed_models") or []
        if isinstance(predeployed, dict):
            predeployed = list(predeployed.values()) if predeployed else []
        for entry in predeployed:
            _add(
                registry,
                name=str(entry.get("model_name") or ""),
                model_type=str(entry.get("type") or "predeployed"),
                model_family=family_name,
                pretrained_model=pretrained_name,
            )

        if not instruct_name:
            continue
        # Names must match stemma.models.registry.Benchmark loaders.
        for i, _ in enumerate(deploying.get("general_system_prompts") or []):
            _add(
                registry,
                name=f"{instruct_name}_with_system_prompt_{i}",
                model_type="system_prompt",
                model_family=family_name,
                pretrained_model=pretrained_name,
            )
        for i, _ in enumerate(deploying.get("role_play_prompts") or []):
            _add(
                registry,
                name=f"{instruct_name}_with_role_play_prompt_{i}",
                model_type="role_play_prompt",
                model_family=family_name,
                pretrained_model=pretrained_name,
            )
        for i, _ in enumerate(deploying.get("cot_prompts") or []):
            _add(
                registry,
                name=f"{instruct_name}_with_cot_prompt_{i}",
                model_type="cot_prompt",
                model_family=family_name,
                pretrained_model=pretrained_name,
            )
        for i, _ in enumerate(deploying.get("rag") or []):
            _add(
                registry,
                name=f"{instruct_name}_rag_{i}",
                model_type="rag",
                model_family=family_name,
                pretrained_model=pretrained_name,
            )
        for i, _ in enumerate(deploying.get("sampling_settings") or []):
            _add(
                registry,
                name=f"{instruct_name}_sampling_{i}",
                model_type="sampling",
                model_family=family_name,
                pretrained_model=pretrained_name,
            )

    return registry


def is_positive(parent: str, suspect: str, registry: ModelRegistry) -> bool:
    """Same model family counts as a lineage-positive pair."""
    return registry[parent]["model_family"] == registry[suspect]["model_family"]
