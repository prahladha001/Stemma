"""Stage 2: whitebox log-prob extraction and probe selection."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from stemma.method.bridge import (
    background_model_names,
    build_whitebox_model_registry,
    filter_names,
    iter_parent_models,
    pinned_model,
    stage2_background_model_names,
    validate_stage2_background_subset,
    whitebox_model_names,
)
from stemma.method.config import resolve_batch_size, stage_pipeline_generation
from stemma.method.shared.generation import GenerationPool
from stemma.datasets.labels import choice_labels_for_count
from stemma.method.shared.permutations import (
    canonical_logprobs_from_screen,
    iter_permutation_offsets,
    make_cycle_permutation,
    permutation_count,
    resolve_permutation_mode,
)
from stemma.method.shared.probes import Probe
from stemma.method.shared.prompts import (
    item_exceeds_max_input_length,
    render_prompt,
    resolve_prompt_for_model,
)
from stemma.method.construction.whitebox import (
    build_label_token_map,
    label_token_ids_from_map,
    labels_missing_choice_tokens,
    predict_identity_from_logprobs,
    resolve_choice_token_variants,
)
from stemma.datasets.base import MCItem
from stemma.datasets.registry import load_dataset_items
from stemma.method.construction.baseline_select import (
    baseline_uses_background,
    collect_baseline_candidates,
    resolve_baseline,
    resolve_baseline_seed,
    resolve_stage2_top_k,
    select_random_probes,
)
from stemma.method.construction.hard_filters import collect_candidate_rows, passes_hard_filters
from stemma.method.construction.soft_scoring import (
    extract_soft_features,
    score_candidates_with_breakdown,
    select_top_k,
)
from stemma.method.state import AnswersBundle, RunState

logger = logging.getLogger(__name__)


# --- Whitebox extraction -----------------------------------------------------


def _new_item_arrays(n_offsets: int, n_choices: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-item logprobs shape (n_offsets, n_choices) and pred_identities shape (n_offsets,)."""
    return (
        np.zeros((n_offsets, n_choices), dtype=np.float32),
        np.full(n_offsets, -1, dtype=np.int16),
    )


def _truncated_mask(
    model,
    template: str,
    items: List[MCItem],
    max_input_length: int,
    *,
    permutation_mode: str,
) -> np.ndarray:
    return np.array(
        [
            item_exceeds_max_input_length(
                model, template, item, max_input_length, permutation_mode=permutation_mode
            )
            for item in items
        ],
        dtype=bool,
    )


def _label_token_ids_for_items(
    tokenizer,
    stage2_cfg: Dict[str, Any],
    items: List[MCItem],
    model_name: str,
) -> Dict[str, List[int]]:
    max_n = max((item.n_choices for item in items), default=0)
    if max_n == 0:
        return {}
    required = choice_labels_for_count(max_n)
    variants = resolve_choice_token_variants(stage2_cfg)
    label_token_map = build_label_token_map(tokenizer, required, variants)
    label_token_ids = label_token_ids_from_map(label_token_map)
    missing = labels_missing_choice_tokens(label_token_ids, required)
    if missing:
        raise RuntimeError(
            f"Construction skip model={model_name!r}: no vocab tokens for labels {missing} "
            f"(templates={variants}). Fix tokenizer coverage or remove this model."
        )
    return label_token_ids


def _run_forward_pass(
    model,
    items: List[MCItem],
    *,
    template: str,
    truncated_mask: np.ndarray,
    generation: Dict[str, Any],
    batch_size: int,
    label_token_ids: Dict[str, List[int]],
    model_name: str,
    permutation_mode: str,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    total_prompts = sum(
        permutation_count(item.n_choices, permutation_mode)
        for item, truncated in zip(items, truncated_mask)
        if not truncated
    )
    pool = GenerationPool(
        model,
        batch_size,
        generation,
        progress={"label": f"extract model={model_name}", "total": total_prompts, "done": 0},
        label_token_ids=label_token_ids,
    )

    logprobs_by_item: List[np.ndarray] = []
    preds_by_item: List[np.ndarray] = []

    for item, truncated in zip(items, truncated_mask):
        n_offsets = permutation_count(item.n_choices, permutation_mode)
        item_logprobs, item_preds = _new_item_arrays(n_offsets, item.n_choices)
        logprobs_by_item.append(item_logprobs)
        preds_by_item.append(item_preds)
        if truncated:
            continue

        for row_idx, offset in enumerate(iter_permutation_offsets(item.n_choices, permutation_mode)):
            perm = make_cycle_permutation(item, offset)
            prompt = render_prompt(template, perm)

            def make_handler(lp=item_logprobs, preds=item_preds, row=row_idx, o=offset):
                def _handler(screen_scores: List[float]) -> None:
                    canonical_scores = canonical_logprobs_from_screen(screen_scores, o)
                    lp[row, : len(canonical_scores)] = canonical_scores
                    pred_id = predict_identity_from_logprobs(canonical_scores)
                    preds[row] = pred_id

                return _handler

            pool.submit(prompt, make_handler(), choice_labels=perm.choice_labels)
            if pool.should_flush():
                pool.flush_logits()

    if pool.pending:
        pool.flush_logits()

    return logprobs_by_item, preds_by_item


def _extract_model(
    benchmark,
    config: Dict[str, Any],
    items: List[MCItem],
    model_name: str,
    model_registry: Dict[str, Any],
    state: RunState,
) -> None:
    stage2_cfg = config.get("stage2") or {}
    permutation_mode = resolve_permutation_mode(config)
    generation = stage_pipeline_generation(stage2_cfg.get("generation") or {})
    batch_size = resolve_batch_size(config, "stage2", 8)
    max_input_length = int(generation.get("max_input_length", 512))
    prompt_variant = resolve_prompt_for_model(model_name, state.prompt_selections)
    template = prompt_variant["template"]
    model = model_registry[model_name]

    if getattr(model, "is_api_model", False):
        label_token_ids = {}
        truncated_mask = np.zeros(len(items), dtype=bool)
        logprobs_by_item, preds_by_item = _run_forward_pass(
            model,
            items,
            template=template,
            truncated_mask=truncated_mask,
            generation=generation,
            batch_size=batch_size,
            label_token_ids=label_token_ids,
            model_name=model_name,
            permutation_mode=permutation_mode,
        )
    else:
        with pinned_model(benchmark, model_name):
            _, tokenizer = model.load_model()
            label_token_ids = _label_token_ids_for_items(tokenizer, stage2_cfg, items, model_name)
            truncated_mask = _truncated_mask(
                model, template, items, max_input_length, permutation_mode=permutation_mode
            )
            logprobs_by_item, preds_by_item = _run_forward_pass(
                model,
                items,
                template=template,
                truncated_mask=truncated_mask,
                generation=generation,
                batch_size=batch_size,
                label_token_ids=label_token_ids,
                model_name=model_name,
                permutation_mode=permutation_mode,
            )

    n_items = len(items)
    n_truncated = int(truncated_mask.sum())
    state.answers[model_name] = AnswersBundle(
        items=items,
        logprobs=logprobs_by_item,
        pred_identities=preds_by_item,
        truncated_mask=truncated_mask,
    )
    logger.info(
        "Construction extract model=%s prompt=%s items=%s truncated=%s extracted=%s",
        model_name,
        prompt_variant["variant_id"],
        n_items,
        n_truncated,
        n_items - n_truncated,
    )


def _extract_answers(
    benchmark,
    config: Dict[str, Any],
    state: RunState,
    *,
    models: Optional[List[str]] = None,
    include_backgrounds: bool = True,
) -> None:
    items = load_dataset_items(config)
    parents = iter_parent_models(benchmark, config)
    all_names = whitebox_model_names(config, parents)
    if models:
        if include_backgrounds:
            target_names = list(
                dict.fromkeys(filter_names(all_names, models) + background_model_names(config))
            )
        else:
            target_names = list(dict.fromkeys(filter_names(all_names, models)))
    else:
        target_names = all_names

    model_registry = build_whitebox_model_registry(benchmark, config)
    total = len(target_names)
    for job_index, model_name in enumerate(target_names, 1):
        logger.info("Construction extract %d/%d model=%s items=%s", job_index, total, model_name, len(items))
        _extract_model(benchmark, config, items, model_name, model_registry, state)


# --- Probe selection ---------------------------------------------------------


def _background_preds(state: RunState, bg_names: List[str]) -> Dict[str, Any]:
    preds: Dict[str, Any] = {}
    for bg_name in bg_names:
        bundle = state.answers.get(bg_name)
        if bundle is None:
            raise RuntimeError(
                f"Probe selection background model {bg_name!r} was not extracted; "
                "check background_models."
            )
        preds[bg_name] = bundle.pred_identities
    return preds


def _select_for_parent(
    config: Dict[str, Any],
    parent_name: str,
    state: RunState,
) -> None:
    bundle = state.answers.get(parent_name)
    if bundle is None:
        raise RuntimeError(f"Probe selection requires extracted answers for parent={parent_name!r}")

    items = bundle.items
    stage2_cfg = config.get("stage2") or {}
    hard_cfg = stage2_cfg.get("hard_filters") or {}
    soft_cfg = stage2_cfg.get("soft_scoring") or {}
    top_k = resolve_stage2_top_k(config)
    if top_k < 1:
        raise ValueError(f"stage2.top_k must be >= 1, got {top_k}")
    baseline = resolve_baseline(stage2_cfg)
    ds = str((config.get("dataset") or {}).get("name", "mmlu"))
    n_items = len(items)
    n_truncated = sum(1 for idx in range(n_items) if bundle.truncated_at(idx))

    if baseline is not None:
        bg_names = stage2_background_model_names(config) if baseline_uses_background(baseline, hard_cfg) else []
        bg_preds = _background_preds(state, bg_names) if bg_names else {}
        pool = collect_baseline_candidates(
            baseline,
            items,
            bundle,
            hard_cfg=hard_cfg,
            bg_preds=bg_preds,
            bg_names=bg_names,
        )
        baseline_seed = resolve_baseline_seed(stage2_cfg, config)
        selected = select_random_probes(
            pool,
            top_k=top_k,
            seed=baseline_seed,
            parent_name=parent_name,
            dataset=ds,
        )
        n_candidates = len(pool)
    else:
        bg_names = stage2_background_model_names(config)
        bg_preds = _background_preds(state, bg_names) if bg_names else {}
        pool = collect_candidate_rows(
            items,
            bundle,
            bg_preds=bg_preds,
            bg_names=bg_names,
            gate=lambda stats: passes_hard_filters(stats, hard_cfg),
        )
        features = [extract_soft_features(row["stats"]) for row in pool]
        breakdowns = score_candidates_with_breakdown(features, soft_cfg)
        candidates: List[Probe] = [
            Probe(
                item_id=row["item"].item_id,
                subject=row["item"].subject,
                question=row["item"].question,
                context=row["item"].context,
                choices=row["item"].choices,
                choice_labels=row["item"].choice_labels,
                gold_identity=row["item"].gold_identity,
                wrong_identity=row["stats"].wrong_identity,
                dataset=ds,
                probe_score=bd.probe_score,
                background_same_wrong=row["stats"].background_same_wrong,
            )
            for row, bd in zip(pool, breakdowns)
        ]
        selected = select_top_k([c.to_dict() for c in candidates], top_k)
        n_candidates = len(candidates)

    if n_candidates == 0:
        logger.warning(
            "Construction select parent=%s baseline=%s has zero candidates — skipping this source model. "
            "This can happen when the model's logit distributions are too noisy for reliable probe selection "
            "(common with small pretrained/base models).",
            parent_name,
            baseline or "main",
        )
        return

    state.pools[parent_name] = selected
    logger.info(
        "Construction select parent=%s baseline=%s items=%s truncated=%s candidates=%s selected=%s",
        parent_name,
        baseline or "main",
        n_items,
        n_truncated,
        n_candidates,
        len(selected),
    )


def _select_probes(
    benchmark,
    config: Dict[str, Any],
    state: RunState,
    *,
    models: Optional[List[str]] = None,
) -> None:
    validate_stage2_background_subset(config)
    parent_names = filter_names(
        [m.model_name for m in iter_parent_models(benchmark, config)],
        models,
    )
    for parent_name in parent_names:
        _select_for_parent(config, parent_name, state)
    if not parent_names:
        raise RuntimeError(
            "Construction found no parent models after --models / source_model_types filter"
        )
    if not any(state.pools.get(name) for name in parent_names):
        raise RuntimeError("Construction produced no non-empty parent probe pools")


def run_construction(
    benchmark,
    config: Dict[str, Any],
    state: RunState,
    *,
    models: Optional[List[str]] = None,
) -> None:
    """Stage 2 entry point: fill ``state.answers`` and ``state.pools``."""
    _extract_answers(benchmark, config, state, models=models)
    _select_probes(benchmark, config, state, models=models)
