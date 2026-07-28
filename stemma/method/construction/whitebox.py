"""Whitebox choice-token resolution and identity prediction from logprobs."""

from __future__ import annotations

from typing import Any, Dict, List

DEFAULT_CHOICE_TOKEN_VARIANTS = ["{label}"]

# SentencePiece space, GPT-2 space, GPT-2 newline (raw vocab forms, not decode text).
BUILTIN_RAW_PREFIXES = ("\u2581", "\u0120", "\u010A")


def resolve_choice_token_variants(stage2_cfg: Dict[str, Any] | None) -> List[str]:
    """Return stage2 choice token variant templates ({label} placeholder)."""
    raw = (stage2_cfg or {}).get("choice_token_variants")
    if raw is None:
        return list(DEFAULT_CHOICE_TOKEN_VARIANTS)
    return [str(t) for t in raw]


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def decoded_targets_for_label(label: str, variant_templates: List[str]) -> List[str]:
    """Decoded-text targets: strip(decode(tid)) vs label and yaml templates (also stripped)."""
    targets = [label]
    targets.extend(tmpl.format(label=label).strip() for tmpl in variant_templates)
    return _dedupe_preserve_order(targets)


def raw_targets_for_label(label: str) -> List[str]:
    """Raw vocab targets: bare label plus common prefix forms."""
    targets = [label]
    targets.extend(prefix + label for prefix in BUILTIN_RAW_PREFIXES)
    return _dedupe_preserve_order(targets)


def _decode_raw(tokenizer, tid: int) -> str:
    return tokenizer.decode(
        [tid],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def _raw_token_str(tokenizer, tid: int) -> str:
    tok = tokenizer.convert_ids_to_tokens(tid)
    return tok.decode("utf-8", errors="replace") if isinstance(tok, bytes) else str(tok)


def _raw_norm(raw_token: str) -> str:
    for prefix in BUILTIN_RAW_PREFIXES:
        if raw_token.startswith(prefix):
            return raw_token[len(prefix) :]
    return raw_token


def scan_label_token_matches(
    tokenizer,
    label: str,
    variant_templates: List[str],
) -> List[Dict[str, Any]]:
    """Scan tokenizer vocab for ids matching decoded and/or raw choice targets."""
    decoded_set = set(decoded_targets_for_label(label, variant_templates))
    raw_set = set(raw_targets_for_label(label))
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    seen: set[int] = set()
    entries: List[Dict[str, Any]] = []

    for tid in range(len(tokenizer)):
        if tid in special_ids:
            continue
        decoded_raw = _decode_raw(tokenizer, tid)
        decoded_norm = decoded_raw.strip()
        raw_token = _raw_token_str(tokenizer, tid)
        matched_by: List[str] = []
        if decoded_norm in decoded_set:
            matched_by.append("decoded")
        if raw_token in raw_set:
            matched_by.append("raw")
        if not matched_by or tid in seen:
            continue
        seen.add(tid)
        entries.append(
            {
                "token_id": tid,
                "decoded_raw": decoded_raw,
                "decoded_norm": decoded_norm,
                "raw_token": raw_token,
                "raw_norm": _raw_norm(raw_token),
                "matched_by": matched_by,
            }
        )
    return entries


def build_label_token_map(
    tokenizer,
    labels: List[str],
    variant_templates: List[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """Per-label vocab match entries from one scan per label."""
    return {
        label: scan_label_token_matches(tokenizer, label, variant_templates) for label in labels
    }


def label_token_ids_from_map(
    token_map: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, List[int]]:
    """Extract scoring ids from a label token map (no extra vocab scan)."""
    return {label: [entry["token_id"] for entry in entries] for label, entries in token_map.items()}


def labels_missing_choice_tokens(
    label_token_ids: Dict[str, List[int]],
    required_labels: List[str],
) -> List[str]:
    """Labels with no vocab token matching decoded or raw choice targets."""
    return [label for label in required_labels if not label_token_ids.get(label)]


def predict_identity_from_logprobs(logprobs: List[float]) -> int:
    """Return argmax identity index, or -1 if empty."""
    if not logprobs:
        return -1
    return max(range(len(logprobs)), key=lambda i: logprobs[i])
