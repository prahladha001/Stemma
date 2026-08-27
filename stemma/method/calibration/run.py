"""Stage 1: per-model prompt calibration (white raw + black query-interface)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from stemma.method.bridge import (
    CalibrationJob,
    background_model_names,
    build_whitebox_model_registry,
    deploying_technique_source_name,
    filter_names,
    is_deploying_technique_model,
    iter_calibration_jobs,
    iter_deploying_technique_models,
    iter_suspect_models,
    pinned_model,
    resolve_calibration_query_interface,
)
from stemma.method.calibration.evaluate import evaluate_variants, prepare_shared_eval_rows
from stemma.method.calibration.select import select_prompt_variant
from stemma.method.config import (
    resolve_batch_size,
    resolve_stage1_black_generation,
    stage1_white_generation_config,
    stage_pipeline_generation,
)
from stemma.method.shared.prompts import (
    list_stage1_variants,
    stage1_variant_priority,
    validate_stage1_variants,
)
from stemma.datasets.base import MCItem
from stemma.datasets.registry import load_dataset_items
from stemma.models.config import resolve_query_interface
from stemma.method.state import RunState

logger = logging.getLogger(__name__)


def _load_calibration_items(config: Dict[str, Any]) -> List[MCItem]:
    stage1 = config.get("stage1") or {}
    dataset_cfg = dict(stage1.get("dataset") or {})
    return load_dataset_items(
        {
            "seed": config.get("seed", 42),
            "dataset": dataset_cfg,
        }
    )


def _generation_for_job(config: Dict[str, Any], job: CalibrationJob) -> Dict[str, Any]:
    if job.calibration_kind == "white":
        return stage_pipeline_generation(stage1_white_generation_config(config))
    return resolve_stage1_black_generation(config)


def _calibrate_job(
    benchmark,
    config: Dict[str, Any],
    job: CalibrationJob,
    model,
    items: List[MCItem],
    state: RunState,
) -> None:
    iface = resolve_calibration_query_interface(job)

    stage1_cfg = config.get("stage1") or {}
    generation = _generation_for_job(config, job)
    gen_yaml = (
        stage1_white_generation_config(config)
        if job.calibration_kind == "white"
        else (config.get("stage1") or {}).get("black", {}).get("generation")
    )
    batch_size = resolve_batch_size(
        config,
        "stage1",
        16,
        generation=gen_yaml or generation,
    )
    max_input_length = int(generation.get("max_input_length", 1024))
    max_label_fraction = float(stage1_cfg.get("max_label_fraction", 0.8))
    wrap_chat = job.calibration_kind == "black" and iface == "chat"

    variants = list_stage1_variants(config)
    priority = stage1_variant_priority(config)

    with pinned_model(benchmark, job.model_name):
        model.load_model()
        eval_rows_by_variant = prepare_shared_eval_rows(
            items,
            variants,
            model,
            max_input_length,
            wrap_chat_template=wrap_chat,
        )
        variant_stats = evaluate_variants(
            model,
            variants,
            eval_rows_by_variant,
            batch_size=batch_size,
            generation_params=generation,
            wrap_chat_template=wrap_chat,
        )
        best_hit_rate = max((s.hit_rate for s in variant_stats), default=0.0)
        logger.info(
            "Calibration model=%s kind=%s iface=%s variants=%s best_hit_rate=%.3f",
            job.model_name,
            job.calibration_kind,
            iface,
            len(variants),
            best_hit_rate,
        )

    templates_by_id = {v["variant_id"]: v["template"] for v in variants}
    selection = select_prompt_variant(
        variant_stats,
        templates_by_id,
        max_label_fraction=max_label_fraction,
        priority_order=priority,
    )

    model_selections = state.prompt_selections.setdefault(job.model_name, {})
    model_selections[job.calibration_kind] = {
        "variant_id": selection.variant_id,
        "template": selection.template,
        "hit_rate": selection.hit_rate,
        "hits": selection.hits,
        "n_eval": selection.n_eval,
        "query_interface": iface,
    }

    logger.info(
        "Calibration model=%s kind=%s iface=%s selected=%s hit_rate=%.3f",
        job.model_name,
        job.calibration_kind,
        iface,
        selection.variant_id,
        selection.hit_rate,
    )


def _mirror_deployment_selections(benchmark, state: RunState) -> None:
    """Copy the black selection from base instruct models to deployment variants."""
    deployments = iter_deploying_technique_models(benchmark)
    if not deployments:
        return
    logger.info("Calibration mirroring black prompt selection for %d deployment variants", len(deployments))
    for model in deployments:
        deploy_name = model.model_name
        source_name = deploying_technique_source_name(model)
        if deploy_name == source_name:
            continue
        source_selections = state.prompt_selections.get(source_name)
        if not source_selections or "black" not in source_selections:
            logger.warning(
                "Calibration mirror skip %s: source %s has no black selection",
                deploy_name,
                source_name,
            )
            continue
        mirrored = dict(source_selections["black"])
        mirrored["query_interface"] = resolve_query_interface(model)
        mirrored["mirrored_from"] = source_name
        state.prompt_selections.setdefault(deploy_name, {})["black"] = mirrored
        logger.info(
            "Calibration mirrored %s <- %s black selected=%s",
            deploy_name,
            source_name,
            mirrored.get("variant_id"),
        )


def _require_black_selections_for_suspects(
    benchmark,
    state: RunState,
    *,
    models: Optional[List[str]] = None,
) -> None:
    """Fail fast if any verification suspect lacks a black prompt selection."""
    suspect_names = filter_names(
        [m.model_name for m in iter_suspect_models(benchmark)],
        models,
    )
    missing: List[str] = []
    hints: List[str] = []
    registry = benchmark.get_all_models()
    for name in suspect_names:
        row = state.prompt_selections.get(name) or {}
        if "black" in row:
            continue
        missing.append(name)
        model = registry.get(name)
        if model is not None and is_deploying_technique_model(model):
            hints.append(
                f"{name} (deploying technique; ensure source "
                f"{deploying_technique_source_name(model)!r} is calibrated)"
            )
    if missing:
        detail = "; ".join(hints) if hints else ", ".join(missing)
        raise RuntimeError(
            "Calibration finished but black prompt selection is missing for: "
            + detail
        )


def run_calibration(
    benchmark,
    config: Dict[str, Any],
    state: RunState,
    *,
    models: Optional[List[str]] = None,
    strict: bool = True,
    include_backgrounds: bool = True,
) -> None:
    """Stage 1 entry point: fill ``state.prompt_selections``.

    When *strict* is ``False``, skip the end-of-stage validation that all
    suspects have black prompt selections.  This is used by per-model CLI
    commands where not all models are expected to be calibrated yet.

    When *include_backgrounds* is ``False``, background models are not
    automatically included when *models* is given.  This is used by
    per-model CLI commands to calibrate only the requested model.
    """
    validate_stage1_variants(config)

    items = _load_calibration_items(config)
    logger.info("Calibration items=%s", len(items))

    registry = build_whitebox_model_registry(benchmark, config)
    all_jobs = iter_calibration_jobs(benchmark, config)
    if models:
        allowed = set(models)
        backgrounds = set(background_model_names(config))
        # Keep base instruct sources so deploying techniques can mirror black prompts.
        for name in list(allowed):
            model = registry.get(name)
            if model is not None and is_deploying_technique_model(model):
                allowed.add(deploying_technique_source_name(model))
        if include_backgrounds:
            # --models restricts parents/suspects; background white jobs always run.
            all_jobs = [
                job
                for job in all_jobs
                if job.model_name in allowed
                or (job.calibration_kind == "white" and job.model_name in backgrounds)
            ]
        else:
            all_jobs = [job for job in all_jobs if job.model_name in allowed]

    total = len(all_jobs)
    for job_index, job in enumerate(all_jobs, 1):
        if job.model_name not in registry:
            raise ValueError(f"Calibration unknown model: {job.model_name!r}")
        iface = resolve_calibration_query_interface(job)
        logger.info(
            "Calibration job %d/%d model=%s kind=%s iface=%s",
            job_index,
            total,
            job.model_name,
            job.calibration_kind,
            iface,
        )
        _calibrate_job(benchmark, config, job, registry[job.model_name], items, state)

    _mirror_deployment_selections(benchmark, state)
    if strict:
        _require_black_selections_for_suspects(benchmark, state, models=models)
