import torch

from stemma.models.models.interface import ModelInterface
from stemma.models.models.generate_helpers import (
    decode_new_tokens,
    resolve_generation_params,
    split_generate_kwargs,
)
from stemma.models.models.logits_forward import run_generate_logits
from stemma.models.models.prompts import format_instruct_prompts
from stemma.models.inference.tokenizer_padding import tokenize_batch_left
from stemma.models.torch_compile import call_model_generate


class InstructModel(ModelInterface):
    """Instruct-tuned model with chat-template generation."""

    def format_inference_prompts(self, prompts, *, wrap_chat_template: bool = True, system_prompt=None):
        if not wrap_chat_template:
            return list(prompts)
        _, tokenizer = self.load_model()
        return format_instruct_prompts(
            self,
            tokenizer,
            prompts,
            wrap_chat_template=True,
            system_prompt=system_prompt,
        )

    def generate(self, prompts, *, wrap_chat_template: bool = True, system_prompt=None, **kwargs):
        """Black-box callers should pass wrap_chat_template=should_wrap_chat_template(model)."""
        model, tokenizer = self.load_model()
        controls, hf_kwargs = split_generate_kwargs(kwargs, self.params)
        generation_params = resolve_generation_params(self, tokenizer, hf_kwargs)
        tokenized_prompts = self.format_inference_prompts(
            prompts, wrap_chat_template=wrap_chat_template, system_prompt=system_prompt
        )
        inputs = tokenize_batch_left(
            tokenizer,
            tokenized_prompts,
            max_length=int(controls["max_input_length"]),
            truncation_side=str(controls["truncation_side"]),
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = call_model_generate(model, **inputs, **generation_params)
        return decode_new_tokens(
            tokenizer,
            inputs,
            outputs,
            skip_special_tokens=bool(controls["decode_skip_special_tokens"]),
        )

    def generate_logits(self, prompts, **kwargs):
        return run_generate_logits(self, prompts, **kwargs)
