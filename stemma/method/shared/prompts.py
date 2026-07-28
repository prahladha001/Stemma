"""Prompt templates with placeholder substitution."""

from __future__ import annotations

from typing import Any, Dict, List, Literal

from stemma.method.shared.permutations import (
    PermutedItem,
    iter_permutation_offsets,
    make_cycle_permutation,
)
from stemma.datasets.base import MCItem
from stemma.models.config import QueryInterface

CalibrationKind = Literal["white", "black"]


def calibration_interface(kind: CalibrationKind, query_interface: QueryInterface) -> QueryInterface:
    """White calibration is always raw; black uses the model query_interface."""
    if kind == "white":
        return "raw"
    return query_interface


def format_options_block(labels: List[str], choices: List[str]) -> str:
    lines = [f"{label}. {text}" for label, text in zip(labels, choices)]
    return "\n".join(lines)


def _parse_variant_entries(raw_variants: Any, *, field_name: str) -> List[Dict[str, str]]:
    if not raw_variants:
        return []
    out: List[Dict[str, str]] = []
    for raw in raw_variants:
        if not isinstance(raw, dict) or not raw.get("template"):
            raise ValueError(f"each {field_name} entry needs variant_id and template")
        out.append(
            {
                "variant_id": str(raw.get("variant_id", "default")),
                "template": str(raw["template"]),
            }
        )
    return out


def list_stage1_variants(config: Dict[str, Any]) -> List[Dict[str, str]]:
    """Ordered prompt candidates from stage1.prompt_variants."""
    stage1 = config.get("stage1") or {}
    variants = _parse_variant_entries(
        stage1.get("prompt_variants") or [],
        field_name="stage1.prompt_variants",
    )
    if not variants:
        raise ValueError("stage1.prompt_variants must contain at least one template")
    return variants


def validate_stage1_variants(config: Dict[str, Any]) -> None:
    """Fail fast on duplicate variant_id in stage1.prompt_variants."""
    seen: set[str] = set()
    for variant in list_stage1_variants(config):
        variant_id = variant["variant_id"]
        if variant_id in seen:
            raise ValueError(f"duplicate variant_id {variant_id!r} in stage1.prompt_variants")
        seen.add(variant_id)


def stage1_variant_priority(config: Dict[str, Any]) -> List[str]:
    return [v["variant_id"] for v in list_stage1_variants(config)]


def resolve_prompt_for_model(
    model_name: str,
    prompt_selections: Dict[str, Dict[str, Dict[str, Any]]],
    *,
    calibration_kind: CalibrationKind = "white",
) -> Dict[str, str]:
    """Resolve the calibrated prompt for a model from stage1 selections.

    ``prompt_selections`` maps model_name -> {"white": {...}, "black": {...}}.
    """
    model_selections = prompt_selections.get(model_name)
    if not model_selections or calibration_kind not in model_selections:
        raise RuntimeError(
            f"Missing {calibration_kind} prompt selection for model {model_name!r}. "
            "Run the calibration phase first."
        )
    row = model_selections[calibration_kind]
    return {
        "variant_id": str(row["variant_id"]),
        "template": str(row["template"]),
    }


def item_exceeds_max_input_length(
    model,
    template: str,
    item: MCItem,
    max_length: int,
    *,
    wrap_chat_template: bool = False,
    permutation_mode: str = "cycle",
) -> bool:
    """True if any active permutation prompt exceeds max_length tokens."""
    for offset in iter_permutation_offsets(item.n_choices, permutation_mode):
        perm = make_cycle_permutation(item, offset)
        prompt = render_prompt(template, perm)
        if model.encoded_prompt_length(prompt, wrap_chat_template=wrap_chat_template) > max_length:
            return True
    return False


def render_prompt(template: str, item: MCItem | PermutedItem) -> str:
    labels = item.choice_labels
    choices = item.choices
    option_kwargs = {
        f"option_{label}": text for label, text in zip(labels, choices)
    }
    return template.format(
        question=item.question.strip(),
        context=(getattr(item, "context", None) or "").strip(),
        options_block=format_options_block(labels, choices),
        choice_labels=", ".join(labels),
        **option_kwargs,
    )
