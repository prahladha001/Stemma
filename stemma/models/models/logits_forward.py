"""Shared left-padded forward pass for white-box logit extraction."""

from __future__ import annotations

import torch

from stemma.models.inference.tokenizer_padding import tokenize_batch_left


def run_generate_logits(model_iface, prompts, **kwargs):
    """Tokenize with left padding, forward, return raw logits and attention_mask."""
    hf_model, tokenizer = model_iface.load_model(
        dequantize_gptq=kwargs.get("dequantize_gptq", False),
    )
    params = model_iface.params or {}
    max_length = kwargs.get("max_input_length", params.get("max_input_length", 512))
    inputs = tokenize_batch_left(tokenizer, prompts, max_length=max_length)
    device = model_iface.accelerator.device if model_iface.accelerator else hf_model.device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = hf_model(**inputs).logits
    return {"logits": logits, "attention_mask": inputs["attention_mask"]}
