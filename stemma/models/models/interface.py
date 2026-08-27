"""Base model metadata and inference interface."""


class ModelInterface:
    """Metadata holder and inference API for benchmark models."""

    is_api_model: bool = False

    def __init__(self, config, model_pool=None, accelerator=None):
        self.model_family = config.get("model_family", None)
        self.pretrained_model = config.get("pretrained_model", None)
        self.instruct_model = config.get("instruct_model", None)
        self.base_model = config.get("base_model", None)
        self.model_name = config.get("model_name", None)
        self.model_path = config.get("model_path", None)
        self.type = config.get("type", None)
        self.model = None
        self.tokenizer = None
        self.params = config.get("params", None)
        self.model_pool = model_pool
        self.accelerator = accelerator

    def load_model(self, *, dequantize_gptq: bool = False):
        model = self.model_pool.get_model(
            self.base_model,
            type=self.type,
            dequantize_gptq=dequantize_gptq,
        )
        tokenizer = self.model_pool.get_tokenizer(self.base_model)
        return model, tokenizer

    def format_inference_prompts(self, prompts, *, wrap_chat_template: bool = True):
        return list(prompts)

    def generate(self, prompts, *, wrap_chat_template: bool = True, **kwargs):
        raise NotImplementedError

    def generate_logits(self, prompts, **kwargs):
        """Left-padded forward on raw prompts.

        Returns dict with keys ``logits`` [B, T, V] and ``attention_mask`` [B, T].
        kwargs may override ``max_input_length`` from model.params.
        """
        raise NotImplementedError

    def generate_choice_logprobs(self, prompts, choice_labels_list, **kwargs):
        """Return per-prompt choice log-probs directly (API path).

        Default raises NotImplementedError; local models use
        ``generate_logits()`` + ``extract_choice_logprobs_batch()`` instead.
        """
        raise NotImplementedError

    def encoded_prompt_length(self, prompt, *, wrap_chat_template=False, system_prompt=None):
        """Token count for one prompt (matches batch encode per-row)."""
        _, tokenizer = self.load_model()
        if wrap_chat_template:
            prompt = self.format_inference_prompts(
                [prompt],
                wrap_chat_template=True,
                system_prompt=system_prompt,
            )[0]
        return len(tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"])

    def __str__(self):
        return f"Model(name={self.model_name}, family={self.model_family}, base_model={self.base_model})"
