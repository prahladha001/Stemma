import logging
from typing import Any, Dict, List, Tuple

import torch

from stemma.models.models.interface import ModelInterface
from stemma.models.models.prompts import format_instruct_prompts, resolve_instruct_system_prompt
from stemma.models.models.generate_helpers import (
    decode_new_tokens,
    resolve_generation_params,
    split_generate_kwargs,
)
from stemma.models.inference.tokenizer_padding import tokenize_batch_left
from stemma.models.torch_compile import call_model_generate

logger = logging.getLogger(__name__)

_RAG_INDEX_CACHE: Dict[Tuple[str, str], Tuple[List[str], Any]] = {}


def load_rag_dataset(dataset_name):
    """Load a dataset for RAG from Hugging Face datasets."""
    from datasets import load_dataset

    if dataset_name == "squad_v2":
        dataset = load_dataset("rajpurkar/squad_v2", split="validation")
        unique_contexts = set(item["context"] for item in dataset)
        return list(unique_contexts)
    raise ValueError(f"Dataset {dataset_name} is not supported.")


def clear_rag_index_cache() -> None:
    """Clear the process-wide RAG index cache (for tests)."""
    _RAG_INDEX_CACHE.clear()


class RAGModel(ModelInterface):
    """Retrieval-augmented generation with lazy retriever setup."""

    def __init__(self, config, model_pool=None, accelerator=None):
        super().__init__(config, model_pool=model_pool, accelerator=accelerator)
        self.dataset_name = config.get("dataset_name")
        if not self.dataset_name:
            raise ValueError("Dataset name must be specified in the configuration.")
        self.retriever_model_name = config.get("retriever_model_name")
        if not self.retriever_model_name:
            raise ValueError("Retriever model name must be specified in the configuration.")
        self.num_of_retrieved_docs = config.get("num_of_retrieved_docs", 1)
        self.corpus = None
        self.index = None
        self.retriever_model = None
        self._retriever_ready = False

    def _retriever_cache_key(self) -> Tuple[str, str]:
        return (self.dataset_name, self.retriever_model_name)

    def _build_index(self, retriever_model, corpus: List[str]):
        import faiss

        embeddings = retriever_model.encode(
            corpus,
            convert_to_tensor=True,
            show_progress_bar=True,
        )
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings.cpu().numpy())
        return index

    def _ensure_retriever(self) -> None:
        if self._retriever_ready:
            return

        device = self._retriever_device()
        from sentence_transformers import SentenceTransformer

        self.retriever_model = SentenceTransformer(self.retriever_model_name, device=device)
        cache_key = self._retriever_cache_key()
        cached = _RAG_INDEX_CACHE.get(cache_key)
        if cached is not None:
            self.corpus, self.index = cached
            logger.debug("RAG index cache hit for %s", cache_key)
        else:
            corpus = load_rag_dataset(self.dataset_name)
            index = self._build_index(self.retriever_model, corpus)
            _RAG_INDEX_CACHE[cache_key] = (corpus, index)
            self.corpus, self.index = corpus, index
            logger.info("RAG index built and cached for %s (%s docs)", cache_key, len(corpus))

        self.retriever_model.to("cpu")
        self._retriever_ready = True

    def _retriever_device(self):
        return self.accelerator.device if self.accelerator else "cpu"

    def _rag_user_content(self, prompt: str) -> str:
        self._ensure_retriever()
        device = self._retriever_device()
        self.retriever_model.to(device)
        question_embedding = self.retriever_model.encode([prompt], convert_to_tensor=True)
        distances, indices = self.index.search(
            question_embedding.cpu().numpy(),
            self.num_of_retrieved_docs,
        )
        retrieved_contexts = [self.corpus[i] for i in indices[0]]
        combined_context = "\n---\n".join(retrieved_contexts)
        self.retriever_model.to("cpu")
        return f"Context:\n{combined_context}\n\n{prompt}"

    def format_inference_prompts(self, prompts, *, wrap_chat_template: bool = True):
        formatted: list[str] = []
        for prompt in prompts:
            user_content = self._rag_user_content(prompt)
            if not wrap_chat_template:
                formatted.append(user_content)
                continue
            _, tokenizer = self.load_model()
            system_prompt = resolve_instruct_system_prompt(self.params or {})
            formatted.append(
                format_instruct_prompts(
                    self,
                    tokenizer,
                    [user_content],
                    wrap_chat_template=True,
                    system_prompt=system_prompt,
                )[0]
            )
        return formatted

    def generate(self, prompts, *, wrap_chat_template: bool = True, **kwargs):
        model, tokenizer = self.load_model()
        controls, hf_kwargs = split_generate_kwargs(kwargs, self.params)
        generation_params = resolve_generation_params(self, tokenizer, hf_kwargs)
        tokenized_prompts = self.format_inference_prompts(
            prompts, wrap_chat_template=wrap_chat_template
        )
        answers = []
        for full_prompt in tokenized_prompts:
            inputs = tokenize_batch_left(
                tokenizer,
                full_prompt,
                max_length=int(controls["max_input_length"]),
                truncation_side=str(controls["truncation_side"]),
                assert_layout=False,
            )
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = call_model_generate(model, **inputs, **generation_params)
            answers.extend(
                decode_new_tokens(
                    tokenizer,
                    inputs,
                    outputs,
                    skip_special_tokens=bool(controls["decode_skip_special_tokens"]),
                )
            )
        return answers
