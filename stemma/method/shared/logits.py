"""Last-token choice log-probability extraction from causal LM logits."""

from __future__ import annotations

from typing import Dict, List

import torch

NO_CHOICE_LOGPROB = -1e9


def combined_choice_logprob(log_probs_row: torch.Tensor, token_ids: List[int]) -> float:
    """Merge variant token log-probs via logsumexp; skip ids outside logits width."""
    if not token_ids:
        return NO_CHOICE_LOGPROB
    dim = int(log_probs_row.numel())
    valid = [t for t in token_ids if 0 <= t < dim]
    if not valid:
        return NO_CHOICE_LOGPROB
    idx = torch.tensor(valid, device=log_probs_row.device, dtype=torch.long)
    # Important: avoid fp16/bf16 logsumexp rounding away small components.
    vals = log_probs_row[idx].float()
    return float(torch.logsumexp(vals, dim=0).item())


def _last_token_indices(attention_mask: torch.Tensor) -> torch.Tensor:
    """Rightmost attended position per row (correct for left-padded batches)."""
    positions = torch.arange(attention_mask.size(1), device=attention_mask.device).unsqueeze(0)
    return (attention_mask.long() * positions).argmax(dim=1)


def extract_choice_logprobs_batch(
    model,
    prompts: List[str],
    choice_labels_list: List[List[str]],
    generation_params: Dict,
    *,
    label_token_ids: Dict[str, List[int]],
) -> List[List[float]]:
    """Return per-prompt choice logprobs from last-token logits."""
    assert len(choice_labels_list) == len(prompts), (
        f"choice_labels batch size {len(choice_labels_list)} != prompts {len(prompts)}"
    )
    max_input_length = int(generation_params.get("max_input_length", 512))
    out = model.generate_logits(prompts, max_input_length=max_input_length)
    logits = out["logits"]
    attn = out["attention_mask"]

    last_idx = _last_token_indices(attn)
    batch_indices = torch.arange(logits.size(0), device=logits.device)
    last_logits = logits[batch_indices, last_idx, :]
    log_probs = torch.log_softmax(last_logits.float(), dim=-1)

    results: List[List[float]] = []
    for row, labels in enumerate(choice_labels_list):
        results.append(
            [
                combined_choice_logprob(log_probs[row], label_token_ids[label])
                for label in labels
            ]
        )
    return results
