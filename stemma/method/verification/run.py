"""Stage 3: blackbox generation, regex answer parsing and top1 scoring."""

from __future__ import annotations

import csv
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from stemma.method.bridge import (
    filter_names,
    iter_suspect_models,
    pinned_model,
)
from stemma.method.config import (
    effective_repeats,
    merge_stage3_generation,
    resolve_batch_size,
)
from stemma.method.shared.generation import (
    GenerationPool,
    count_generation_slots,
    iter_generation_slots,
)
from stemma.datasets.labels import AMBIGUOUS
from stemma.method.shared.permutations import (
    label_to_identity_under_offset,
    make_cycle_permutation,
    resolve_permutation_mode,
)
from stemma.method.shared.probes import Probe
from stemma.method.shared.prompts import render_prompt, resolve_prompt_for_model
from stemma.method.shared.extract import RegexAnswerExtractor
from stemma.models.config import should_wrap_chat_template
from stemma.method.verification.score import score_pair_top1
from stemma.method.state import RunState

logger = logging.getLogger(__name__)

METRICS_FILENAME = "metrics.csv"


# --- Generation --------------------------------------------------------------


def _generate_pair(
    benchmark,
    config: Dict[str, Any],
    parent_name: str,
    suspect_name: str,
    suspect,
    probes: List[Dict[str, Any]],
    state: RunState,
) -> List[Dict[str, Any]]:
    stage3_cfg = config.get("stage3") or {}
    stage3_gen = stage3_cfg.get("generation")
    generation = merge_stage3_generation(benchmark.config, suspect, stage3_gen)
    batch_size = resolve_batch_size(config, "stage3", 8)
    repeats = effective_repeats(config, generation)
    template = resolve_prompt_for_model(
        suspect_name,
        state.prompt_selections,
        calibration_kind="black",
    )["template"]
    wrap_chat = should_wrap_chat_template(suspect)
    permutation_mode = resolve_permutation_mode(config)

    generations: List[Dict[str, Any]] = [
        {"item_id": str(p["item_id"]), "slots": []} for p in probes
    ]
    probe_index = {str(p["item_id"]): i for i, p in enumerate(probes)}

    progress = {
        "label": f"generate suspect={suspect_name} parent={parent_name}",
        "total": count_generation_slots(probes, repeats, permutation_mode=permutation_mode),
        "done": 0,
    }
    pool = GenerationPool(suspect, batch_size, generation, progress=progress)

    for raw_probe, offset, _repeat in iter_generation_slots(
        probes, repeats, permutation_mode=permutation_mode
    ):
        probe = Probe.from_dict(raw_probe)
        perm = make_cycle_permutation(probe.to_mc_item(), offset)
        prompt = render_prompt(template, perm)
        row_idx = probe_index[str(probe.item_id)]
        slot = {"offset": int(offset), "raw_response": ""}

        def make_handler(slot=slot):
            def _handler(text: str) -> None:
                slot["raw_response"] = text

            return _handler

        generations[row_idx]["slots"].append(slot)
        pool.submit(prompt, make_handler())
        if pool.should_flush():
            pool.flush_generate(wrap_chat_template=wrap_chat)

    if pool.pending:
        pool.flush_generate(wrap_chat_template=wrap_chat)

    return generations


# --- Fingerprint parsing -----------------------------------------------------


def _build_fingerprint_records(
    probes: List[Dict[str, Any]],
    generations: List[Dict[str, Any]],
    *,
    parent_name: str,
    suspect_name: str,
) -> List[Dict[str, Any]]:
    extractor = RegexAnswerExtractor()
    records: List[Dict[str, Any]] = []
    for raw_probe, gen_row in zip(probes, generations):
        probe = Probe.from_dict(raw_probe)
        item = probe.to_mc_item()
        preds: List[int] = []
        labels: List[str] = []
        for slot in gen_row["slots"]:
            perm = make_cycle_permutation(item, int(slot["offset"]))
            text = str(slot.get("raw_response", ""))
            label = extractor.extract(text, perm)
            if label == AMBIGUOUS:
                pred = -1
                labels.append("")
            else:
                pred = label_to_identity_under_offset(label, perm)
                labels.append(label)
            preds.append(int(pred))
        valid = [p for p in preds if p >= 0]
        records.append(
            {
                "item_id": probe.item_id,
                "parent_model": parent_name,
                "suspect_model": suspect_name,
                "wrong_identity": probe.wrong_identity,
                "predicted_identities": preds,
                "extracted_labels": labels,
                "valid_count": len(valid),
                "total_count": len(preds),
                "invalid_count": len(preds) - len(valid),
            }
        )
    return records


# --- Metrics matrix ----------------------------------------------------------


def _write_metrics_matrix(
    path: Path,
    sources: List[str],
    suspects: List[str],
    scores: Dict[Tuple[str, str], float],
) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_model", *suspects])
        for source in sources:
            row = [source]
            for suspect in suspects:
                value = scores.get((source, suspect), 0.0)
                row.append(f"{float(value):.6f}")
            writer.writerow(row)


def run_verification(
    benchmark,
    config: Dict[str, Any],
    state: RunState,
    *,
    output_dir: str,
    models: Optional[List[str]] = None,
) -> Path:
    """Stage 3 entry point: generate, parse, score and write ``metrics.csv``.

    Returns the path to the written metrics matrix.
    """
    parent_pools = [(name, probes) for name, probes in state.pools.items() if probes]
    if not parent_pools:
        raise RuntimeError("Verification requires non-empty parent probe pools from construction")

    suspect_names = filter_names(
        [m.model_name for m in iter_suspect_models(benchmark)],
        models,
    )
    if not suspect_names:
        raise RuntimeError("Verification found no suspects after --models filter")

    all_models = benchmark.get_all_models()

    top1_scores: Dict[Tuple[str, str], float] = {}
    sources: set[str] = set()
    suspects: set[str] = set()

    total_pairs = len(suspect_names) * len(parent_pools)
    logger.info(
        "Verification plan: %d pairs (%d suspects x %d parents)",
        total_pairs,
        len(suspect_names),
        len(parent_pools),
    )

    pair_index = 0
    # Pin each suspect once and run all parents before loading the next suspect.
    for suspect_name in suspect_names:
        with pinned_model(benchmark, suspect_name):
            suspect = all_models[suspect_name]
            suspect.load_model()
            for parent_name, probes in parent_pools:
                pair_index += 1
                logger.info(
                    "Verification pair %d/%d parent=%s suspect=%s",
                    pair_index,
                    total_pairs,
                    parent_name,
                    suspect_name,
                )
                generations = _generate_pair(
                    benchmark, config, parent_name, suspect_name, suspect, probes, state
                )
                records = _build_fingerprint_records(
                    probes,
                    generations,
                    parent_name=parent_name,
                    suspect_name=suspect_name,
                )
                top1 = score_pair_top1(probes, records)
                top1_scores[(parent_name, suspect_name)] = top1
                sources.add(parent_name)
                suspects.add(suspect_name)
                logger.info(
                    "Verification score parent=%s suspect=%s top1=%.6f",
                    parent_name,
                    suspect_name,
                    top1,
                )

    os.makedirs(output_dir, exist_ok=True)
    metrics_path = Path(output_dir) / METRICS_FILENAME
    _write_metrics_matrix(metrics_path, sorted(sources), sorted(suspects), top1_scores)
    logger.info("Wrote %s", metrics_path)
    return metrics_path
