"""Prompt-variant evaluation for stage1 calibration (white and black)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple

from stemma.datasets.labels import AMBIGUOUS
from stemma.method.shared.generation import temporary_generation_params
from stemma.method.shared.permutations import PermutedItem, make_cycle_permutation
from stemma.method.shared.prompts import item_exceeds_max_input_length, render_prompt
from stemma.datasets.base import MCItem
from stemma.method.shared.extract import RegexAnswerExtractor

logger = logging.getLogger(__name__)

SAMPLE_RESPONSE_MAX_LEN = 128

EvalRow = Tuple[MCItem, PermutedItem, str]


@dataclass
class VariantStats:
    variant_id: str
    hits: int = 0
    n_eval: int = 0
    label_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def hit_rate(self) -> float:
        return (self.hits / self.n_eval) if self.n_eval else 0.0


def _eligible_item_ids(
    items: Sequence[MCItem],
    template: str,
    model,
    max_input_length: int,
    *,
    wrap_chat_template: bool = False,
) -> Set[str]:
    return {
        item.item_id
        for item in items
        if not item_exceeds_max_input_length(
            model,
            template,
            item,
            max_input_length,
            wrap_chat_template=wrap_chat_template,
        )
    }


def _rows_for_items(
    items_by_id: Dict[str, MCItem],
    item_ids: Sequence[str],
    template: str,
) -> List[EvalRow]:
    rows: List[EvalRow] = []
    for item_id in item_ids:
        item = items_by_id[item_id]
        perm = make_cycle_permutation(item, 0)
        prompt = render_prompt(template, perm)
        rows.append((item, perm, prompt))
    return rows


def prepare_shared_eval_rows(
    items: Sequence[MCItem],
    variants: Sequence[Dict[str, str]],
    model,
    max_input_length: int,
    *,
    wrap_chat_template: bool = False,
) -> Dict[str, List[EvalRow]]:
    """Build per-variant eval rows on the item_id intersection (fair n_eval)."""
    if not variants:
        return {}

    items_by_id = {item.item_id: item for item in items}
    eligible_by_variant: Dict[str, Set[str]] = {}
    for variant in variants:
        variant_id = variant["variant_id"]
        eligible_by_variant[variant_id] = _eligible_item_ids(
            items,
            variant["template"],
            model,
            max_input_length,
            wrap_chat_template=wrap_chat_template,
        )

    common_ids = set.intersection(*eligible_by_variant.values()) if eligible_by_variant else set()
    ordered_ids = sorted(common_ids)

    rows_by_variant: Dict[str, List[EvalRow]] = {}
    for variant in variants:
        variant_id = variant["variant_id"]
        rows_by_variant[variant_id] = _rows_for_items(
            items_by_id,
            ordered_ids,
            variant["template"],
        )
    return rows_by_variant


def evaluate_variants(
    model,
    variants: Sequence[Dict[str, str]],
    eval_rows_by_variant: Dict[str, List[EvalRow]],
    *,
    batch_size: int,
    generation_params: Dict,
    wrap_chat_template: bool = False,
) -> List[VariantStats]:
    """Run greedy eval for each variant on pre-built shared rows."""
    stats: List[VariantStats] = []
    for variant in variants:
        variant_id = variant["variant_id"]
        stats.append(
            evaluate_variant(
                model,
                variant_id,
                eval_rows_by_variant[variant_id],
                batch_size=batch_size,
                generation_params=generation_params,
                wrap_chat_template=wrap_chat_template,
            )
        )
    return stats


def _preview_response(text: str) -> str:
    return text.replace("\n", " ")[:SAMPLE_RESPONSE_MAX_LEN]


def _log_batch(
    variant_id: str,
    done: int,
    total: int,
    batch_size: int,
    sample_response: str,
    *,
    sample_inference_prompt: str | None = None,
) -> None:
    preview = _preview_response(sample_response)
    logger.info(
        "variant=%s progress %s/%s (last_batch_size=%s) sample_response=%r",
        variant_id,
        done,
        total,
        batch_size,
        preview,
    )
    if sample_inference_prompt is not None:
        logger.info(
            "variant=%s sample_inference_prompt (%s chars):\n%s",
            variant_id,
            len(sample_inference_prompt),
            sample_inference_prompt,
        )


def evaluate_variant(
    model,
    variant_id: str,
    eval_rows: Sequence[EvalRow],
    *,
    batch_size: int,
    generation_params: Dict,
    wrap_chat_template: bool = False,
) -> VariantStats:
    """Generate per row and measure label-parse hits."""
    extractor = RegexAnswerExtractor()
    stats = VariantStats(
        variant_id=variant_id,
        n_eval=len(eval_rows),
    )
    if not eval_rows:
        return stats

    done = 0
    total = len(eval_rows)
    with temporary_generation_params(model, generation_params):
        for start in range(0, total, batch_size):
            batch = eval_rows[start : start + batch_size]
            prompts = [row[2] for row in batch]
            inference_prompt_sample = None
            if start == 0:
                inference_prompt_sample = model.format_inference_prompts(
                    [prompts[0]], wrap_chat_template=wrap_chat_template
                )[0]
            outputs = model.generate(prompts, wrap_chat_template=wrap_chat_template)

            for (_item, perm, _prompt), text in zip(batch, outputs):
                raw = (text or "").strip()
                if not raw:
                    continue

                label = extractor.extract(text, perm)
                if label == AMBIGUOUS:
                    continue

                stats.hits += 1
                stats.label_counts[label] = stats.label_counts.get(label, 0) + 1

            done += len(batch)
            sample = outputs[0] if outputs else ""
            _log_batch(
                variant_id,
                done,
                total,
                len(batch),
                sample,
                sample_inference_prompt=inference_prompt_sample,
            )

    return stats
