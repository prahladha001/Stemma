"""Three-stage Stemma pipeline.

Stage 1 (calibration): per-model prompt selection.
Stage 2 (construction): whitebox extraction + probe pool selection.
Stage 3 (verification): blackbox generation, parsing and top1 scoring.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from stemma.method.calibration.run import run_calibration
from stemma.method.construction.run import (
    _extract_answers,
    _select_for_parent,
    run_construction,
)
from stemma.method.bridge import (
    background_model_names,
    iter_parent_models,
    stage2_background_model_names,
)
from stemma.method.state import RunState
from stemma.datasets.registry import load_dataset_items
from stemma.method.verification.run import (
    assemble_outputs,
    generate_all_items,
    run_verification,
    score_from_cached_generations,
    slice_generations_for_probes,
    verify_single_pair,
)

logger = logging.getLogger(__name__)


def run(
    benchmark,
    config: Dict[str, Any],
    *,
    output_dir: str,
    models: Optional[List[str]] = None,
    resume: bool = False,
) -> Path:
    """Run all three stages and return the path to ``metrics.csv``.

    When *resume* is True, skip stages whose checkpoint already exists in
    *output_dir* and reload the saved state instead.
    """
    state = RunState()

    # --- Stage 1: calibration ---
    if resume and RunState.has_checkpoint(output_dir, "calibration"):
        logger.info("Resuming: loading calibration checkpoint")
        state = RunState.load_checkpoint(output_dir, "calibration")
    else:
        run_calibration(benchmark, config, state, models=models)
        state.save_checkpoint(output_dir, "calibration")

    # Also save per-model calibration files for interop with per-model commands.
    for model_name in state.prompt_selections:
        state.save_calibration(output_dir, model_name)

    # --- Stage 2: construction ---
    if resume and RunState.has_checkpoint(output_dir, "construction"):
        logger.info("Resuming: loading construction checkpoint")
        state = RunState.load_checkpoint(output_dir, "construction")
    else:
        run_construction(benchmark, config, state, models=models)
        state.save_checkpoint(output_dir, "construction")

    # Also save per-model extraction/pool files for interop.
    for model_name in state.answers:
        state.save_extraction(output_dir, model_name)
    for model_name in state.pools:
        state.save_pool(output_dir, model_name)

    # --- Stage 3: verification ---
    metrics_path = run_verification(
        benchmark, config, state, output_dir=output_dir, models=models
    )
    return metrics_path


# --- Per-model entry points ---------------------------------------------------


def calibrate_model(
    benchmark,
    config: Dict[str, Any],
    model_name: str,
    *,
    output_dir: str,
    force: bool = False,
) -> None:
    """Run calibration for a single model and cache the result."""
    if not force and RunState.has_calibration(output_dir, model_name):
        logger.info("Calibration already cached for %s (use --force to re-run)", model_name)
        return

    state = RunState()
    # Load existing calibrations so deployment mirroring can work.
    state.load_all_calibrations(output_dir)

    run_calibration(
        benchmark, config, state, models=[model_name],
        strict=False, include_backgrounds=False,
    )

    # If only white was created (e.g. background model), also run black
    # so the model can be used as a suspect too.
    sel = state.prompt_selections.get(model_name) or {}
    if "black" not in sel and "white" in sel:
        # Copy white selection as black — same template works for both.
        logger.info("Adding black calibration for %s (copied from white)", model_name)
        sel["black"] = dict(sel["white"])
        state.prompt_selections[model_name] = sel

    state.save_calibration(output_dir, model_name)


def extract_model(
    benchmark,
    config: Dict[str, Any],
    model_name: str,
    *,
    output_dir: str,
    force: bool = False,
) -> None:
    """Run whitebox extraction for a single model and cache the result."""
    if not force and RunState.has_extraction(output_dir, model_name):
        logger.info("Extraction already cached for %s (use --force to re-run)", model_name)
        return

    state = RunState()
    state.load_all_calibrations(output_dir)

    # Check prerequisite: white calibration must exist.
    sel = state.prompt_selections.get(model_name) or {}
    if "white" not in sel:
        raise RuntimeError(
            f"No white calibration for {model_name!r}. "
            f"Run 'stemma calibrate --model {model_name}' first."
        )

    _extract_answers(benchmark, config, state, models=[model_name], include_backgrounds=False)
    state.save_extraction(output_dir, model_name)


def select_model(
    benchmark,
    config: Dict[str, Any],
    model_name: str,
    *,
    output_dir: str,
    force: bool = False,
) -> None:
    """Run probe selection for a single parent model and cache the result."""
    if not force and RunState.has_pool(output_dir, model_name):
        logger.info("Pool already cached for %s (use --force to re-run)", model_name)
        return

    state = RunState()

    # Load parent extraction.
    if not RunState.has_extraction(output_dir, model_name):
        raise RuntimeError(
            f"No extraction for {model_name!r}. "
            f"Run 'stemma extract --model {model_name}' first."
        )
    state.load_extraction(output_dir, model_name)

    # Load background extractions.
    bg_names = stage2_background_model_names(config)
    missing_bg = [n for n in bg_names if not RunState.has_extraction(output_dir, n)]
    if missing_bg:
        raise RuntimeError(
            f"Background model(s) not yet extracted: {missing_bg}. "
            f"Run 'stemma extract --model <name>' for each first."
        )
    for bg_name in bg_names:
        state.load_extraction(output_dir, bg_name)

    _select_for_parent(config, model_name, state)
    state.save_pool(output_dir, model_name)


def generate_suspect(
    benchmark,
    config: Dict[str, Any],
    suspect_name: str,
    *,
    output_dir: str,
    force: bool = False,
) -> None:
    """Precompute suspect responses for ALL dataset items (all permutations).

    Queries the suspect on every item in the dataset (e.g. 3000 MMLU items)
    so that any future parent's probes can be scored from cache without
    needing the model endpoint again.
    """
    if not force and RunState.has_suspect_generations(output_dir, suspect_name):
        logger.info("Generations already cached for %s (use --force to re-run)", suspect_name)
        return

    state = RunState()
    state.load_all_calibrations(output_dir)

    sel = state.prompt_selections.get(suspect_name) or {}
    if "black" not in sel:
        raise RuntimeError(
            f"No black calibration for suspect={suspect_name!r}. "
            f"Run 'stemma calibrate --model {suspect_name}' first."
        )

    items = load_dataset_items(config)
    logger.info("Generating responses for %s on %d items", suspect_name, len(items))

    from stemma.method.bridge import build_whitebox_model_registry, pinned_model
    all_models = build_whitebox_model_registry(benchmark, config)
    if suspect_name not in all_models:
        raise RuntimeError(
            f"Model {suspect_name!r} not found in benchmark or background models."
        )
    suspect = all_models[suspect_name]
    with pinned_model(benchmark, suspect_name):
        suspect.load_model()
        generations_by_item = generate_all_items(
            benchmark, config, suspect_name, suspect, items, state
        )

    RunState.save_suspect_generations(output_dir, suspect_name, generations_by_item)


def verify_pair(
    benchmark,
    config: Dict[str, Any],
    parent_name: str,
    suspect_name: str,
    *,
    output_dir: str,
    force: bool = False,
) -> None:
    """Run verification for one (parent, suspect) pair and cache the result.

    If precomputed generations exist (from ``generate_suspect``), scores from
    cache without querying the model.  Otherwise queries the model live.
    """
    if not force and RunState.has_verification(output_dir, parent_name, suspect_name):
        logger.info(
            "Verification already cached for %s -> %s (use --force to re-run)",
            parent_name,
            suspect_name,
        )
        return

    state = RunState()
    state.load_all_calibrations(output_dir)

    # Check prerequisites.
    if not RunState.has_pool(output_dir, parent_name):
        raise RuntimeError(
            f"No probe pool for parent={parent_name!r}. "
            f"Run 'stemma select --model {parent_name}' first."
        )
    state.load_pool(output_dir, parent_name)

    sel = state.prompt_selections.get(suspect_name) or {}
    if "black" not in sel:
        raise RuntimeError(
            f"No black calibration for suspect={suspect_name!r}. "
            f"Run 'stemma calibrate --model {suspect_name}' first."
        )

    # Use cached generations if available.
    if RunState.has_suspect_generations(output_dir, suspect_name):
        logger.info("Using cached generations for %s -> %s", parent_name, suspect_name)
        all_gens = RunState.load_suspect_generations(output_dir, suspect_name)
        probes = state.pools[parent_name]
        generations = slice_generations_for_probes(all_gens, probes)
        data = score_from_cached_generations(probes, generations, parent_name, suspect_name)
    else:
        data = verify_single_pair(
            benchmark, config, state, parent_name, suspect_name
        )

    RunState.save_verification(output_dir, parent_name, suspect_name, data)


def assemble_metrics(
    *,
    output_dir: str,
) -> Path:
    """Assemble all cached verification results into CSV output files."""
    state = RunState()
    state.load_all_pools(output_dir)

    verifications = RunState.load_all_verifications(output_dir)
    if not verifications:
        raise RuntimeError(
            f"No verification results found in {output_dir}/state/verification/. "
            "Run 'stemma verify' for at least one pair first."
        )

    parent_pools = [(name, probes) for name, probes in state.pools.items() if probes]

    return assemble_outputs(output_dir, verifications, parent_pools)


def print_status(
    benchmark,
    config: Dict[str, Any],
    *,
    output_dir: str,
) -> None:
    """Print a summary of what state is cached."""
    # Gather all known model names.
    all_models = set(benchmark.get_all_models().keys())
    bg_names = set(background_model_names(config))
    parent_names = {m.model_name for m in iter_parent_models(benchmark, config)}
    all_names = sorted(all_models | bg_names)

    print(f"\n{'Model':<45} {'Calib(W)':<10} {'Calib(B)':<10} {'Extracted':<10} {'Pool':<15} {'Role'}")
    print("-" * 105)

    for name in all_names:
        has_w = RunState.has_calibration(output_dir, name)
        # Check if white calibration exists by loading it.
        cal_w = "-"
        cal_b = "-"
        if has_w:
            state = RunState()
            state.load_calibration(output_dir, name)
            sel = state.prompt_selections.get(name, {})
            if "white" in sel:
                cal_w = "yes"
            if "black" in sel:
                cal_b = "yes"

        has_ext = "yes" if RunState.has_extraction(output_dir, name) else "-"
        has_pool = "yes" if RunState.has_pool(output_dir, name) else "-"

        role = []
        if name in parent_names:
            role.append("parent")
        if name in bg_names:
            role.append("background")
        if name in all_models and name not in parent_names:
            role.append("suspect")
        role_str = ", ".join(role) if role else "-"

        print(f"{name:<45} {cal_w:<10} {cal_b:<10} {has_ext:<10} {has_pool:<15} {role_str}")

    # Show verification pairs.
    verifications = RunState.load_all_verifications(output_dir)
    if verifications:
        print(f"\nVerification pairs completed: {len(verifications)}")
        for parent, suspect, data in verifications:
            score = data.get("top1_score", 0.0)
            print(f"  {parent} -> {suspect}: {score:.4f}")
    else:
        print("\nNo verification pairs completed yet.")
    print()
