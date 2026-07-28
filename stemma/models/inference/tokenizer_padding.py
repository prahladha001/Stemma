"""Left-padding helpers for batched causal LM encode/generate."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, Sequence, Union

import torch


@contextmanager
def left_padded_tokenizer(tokenizer) -> Iterator[None]:
    """Force left padding on the tokenizer for the duration of a batch encode."""
    prev = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        yield
    finally:
        tokenizer.padding_side = prev


def assert_left_padded_batch(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pad_token_id: int | None,
) -> None:
    """Raise AssertionError if any padded row looks right-padded instead of left-padded."""
    if input_ids.ndim != 2 or attention_mask.ndim != 2:
        return
    batch, seq_len = input_ids.shape
    if batch < 2:
        return

    for i in range(batch):
        mask = attention_mask[i]
        ids = input_ids[i]
        real_len = int(mask.sum().item())
        if real_len >= seq_len:
            continue
        pad_count = seq_len - real_len
        assert (mask[:pad_count] == 0).all(), (
            f"row {i}: expected left padding (attention mask zeros on the left)"
        )
        assert (mask[pad_count:] == 1).all(), (
            f"row {i}: expected attended tokens on the right after left padding"
        )
        if pad_token_id is not None:
            assert (ids[:pad_count] == pad_token_id).all(), (
                f"row {i}: expected pad_token_id on the left"
            )


def encoded_prompt_length(tokenizer, text: str) -> int:
    """Token count for a single prompt (matches batch encode per-row, with special tokens)."""
    return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


def strip_non_causal_lm_keys(batch: Dict[str, Any]) -> Dict[str, Any]:
    """Drop tokenizer fields decoder-only causal LMs do not accept."""
    batch.pop("token_type_ids", None)
    return batch


def tokenize_batch_left(
    tokenizer,
    texts: Union[str, Sequence[str]],
    *,
    max_length: int,
    truncation_side: str = "right",
    assert_layout: bool = True,
) -> Dict[str, Any]:
    """Tokenize a batch with left padding and optionally verify the layout."""
    if isinstance(texts, str):
        texts = [texts]
    with left_padded_tokenizer(tokenizer):
        prev_truncation_side = tokenizer.truncation_side
        tokenizer.truncation_side = truncation_side
        try:
            inputs = tokenizer(
                list(texts),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
        finally:
            tokenizer.truncation_side = prev_truncation_side
        if assert_layout:
            assert_left_padded_batch(
                inputs["input_ids"],
                inputs["attention_mask"],
                tokenizer.pad_token_id,
            )
    return strip_non_causal_lm_keys(inputs)
