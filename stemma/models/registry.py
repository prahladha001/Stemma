from collections import OrderedDict
import logging

from stemma.models.config import instruct_base_params, merge_model_params
from stemma.models.models.anthropic import AnthropicModel
from stemma.models.models.api import APIModel
from stemma.models.models.base import BaseModel
from stemma.models.models.instruct import InstructModel
from stemma.models.models.rag import RAGModel
from stemma.models.pool.model_pool import ModelPool

_API_PROVIDERS = frozenset({"api", "huggingface", "anthropic"})

logger = logging.getLogger(__name__)


class Benchmark:
    """Registry of benchmark models built from a configs/benchmark_*.yaml config."""

    def __init__(self, config, accelerator=None):
        self.config = config
        self.accelerator = accelerator
        self.modelpool = ModelPool(
            accelerator=accelerator,
            max_loaded_models=config.get("max_loaded_models", 1),
            offload_path=config.get("offload_path", None),
        )
        self.models = OrderedDict()
        default_generation_params = config.get("default_generation_params", {
            "max_new_tokens": 512,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 50,
            "do_sample": True,
            "max_input_length": 512,
        })
        for model_family in self.config["models"]:
            model_family_name = model_family.get("model_family", None)

            pretrained_model = model_family.get("pretrained_model", None)
            pretrained_model_name, pretrained_model_path = self._load_pretrained_model(
                pretrained_model, model_family_name, default_generation_params
            )

            instruct_model = model_family.get("instruct_model", None)
            instruct_model_name, instruct_model_path = self._load_instruct_model(
                instruct_model, model_family_name, pretrained_model_name, default_generation_params
            )

            deploying_techniques = self.config.get("deploying_techniques", {})
            if deploying_techniques:
                if deploying_techniques.get("general_system_prompts") is not None:
                    self._load_system_prompt_model(
                        deploying_techniques["general_system_prompts"],
                        model_family_name,
                        pretrained_model_name,
                        instruct_model,
                        instruct_model_name,
                        instruct_model_path,
                        default_generation_params,
                    )
                if deploying_techniques.get("role_play_prompts") is not None:
                    self._load_role_play_prompt_model(
                        deploying_techniques["role_play_prompts"],
                        model_family_name,
                        pretrained_model_name,
                        instruct_model,
                        instruct_model_name,
                        instruct_model_path,
                        default_generation_params,
                    )
                if deploying_techniques.get("cot_prompts") is not None:
                    self._load_cot_model(
                        deploying_techniques["cot_prompts"],
                        model_family_name,
                        pretrained_model_name,
                        instruct_model,
                        instruct_model_name,
                        instruct_model_path,
                        default_generation_params,
                    )
                if deploying_techniques.get("rag") is not None:
                    self._load_rag_model(
                        deploying_techniques["rag"],
                        model_family_name,
                        pretrained_model_name,
                        instruct_model,
                        instruct_model_name,
                        default_generation_params,
                    )
                if deploying_techniques.get("sampling_settings") is not None:
                    self._load_sampling_model(
                        deploying_techniques["sampling_settings"],
                        model_family_name,
                        pretrained_model_name,
                        instruct_model,
                        instruct_model_name,
                        instruct_model_path,
                        default_generation_params,
                    )

            predeployed_models = model_family.get("predeployed_models", [])
            self._load_predeployed_model(
                predeployed_models,
                model_family_name,
                pretrained_model_name,
                instruct_model,
                instruct_model_name,
                default_generation_params,
            )

    def _load_pretrained_model(self, pretrained_model=None, model_family_name=None, default_generation_params=None):
        if pretrained_model is None:
            raise ValueError("Pretrained model name must be specified.")
        pretrained_model_name = pretrained_model.get("model_name", None)
        pretrained_model_path = pretrained_model.get("model_path", None)
        if pretrained_model_name is not None:
            model_cfg = {
                **pretrained_model,
                "model_family": model_family_name,
                "pretrained_model": pretrained_model_name,
                "instruct_model": None,
                "base_model": pretrained_model_name,
                "model_name": pretrained_model_name,
                "model_path": pretrained_model_path,
                "type": "pretrained",
                "params": merge_model_params(default_generation_params, pretrained_model),
            }
            if pretrained_model.get("provider") in _API_PROVIDERS:
                self.models[pretrained_model_name] = self._make_api_model(model_cfg)
            elif pretrained_model_path is not None:
                self.modelpool.register_model(
                    pretrained_model_name,
                    pretrained_model_path,
                    torch_dtype=pretrained_model.get("torch_dtype"),
                )
                self.models[pretrained_model_name] = BaseModel(
                    model_cfg, model_pool=self.modelpool, accelerator=self.accelerator
                )
        return pretrained_model_name, pretrained_model_path

    def _load_instruct_model(
        self, instruct_model=None, model_family_name=None, pretrained_model_name=None, default_generation_params=None
    ):
        if instruct_model is None:
            raise ValueError("Instruct model name must be specified.")
        instruct_model_name = instruct_model.get("model_name", None)
        instruct_model_path = instruct_model.get("model_path", None)
        if instruct_model_name is not None:
            model_cfg = {
                **instruct_model,
                "model_family": model_family_name,
                "pretrained_model": pretrained_model_name,
                "instruct_model": instruct_model_name,
                "base_model": instruct_model_name,
                "model_name": instruct_model_name,
                "model_path": instruct_model_path,
                "type": "instruct",
                "params": merge_model_params(default_generation_params, instruct_model),
            }
            if instruct_model.get("provider") in _API_PROVIDERS:
                self.models[instruct_model_name] = self._make_api_model(model_cfg)
            elif instruct_model_path is not None:
                self.modelpool.register_model(
                    instruct_model_name,
                    instruct_model_path,
                    torch_dtype=instruct_model.get("torch_dtype"),
                )
                self.models[instruct_model_name] = InstructModel(
                    model_cfg, model_pool=self.modelpool, accelerator=self.accelerator
                )
        return instruct_model_name, instruct_model_path

    def _derived_params(self, default_generation_params, instruct_model, **extra):
        base = instruct_base_params(default_generation_params, instruct_model)
        return merge_model_params(base, extra)

    def _load_system_prompt_model(
        self, system_prompts=None, model_family_name=None, pretrained_model_name=None,
        instruct_model=None, instruct_model_name=None, instruct_model_path=None, default_generation_params=None,
    ):
        for i, system_prompt in enumerate(system_prompts):
            self.models[instruct_model_name + f"_with_system_prompt_{i}"] = InstructModel({
                "model_family": model_family_name,
                "pretrained_model": pretrained_model_name,
                "instruct_model": instruct_model_name,
                "base_model": instruct_model_name,
                "model_name": instruct_model_name + f"_with_system_prompt_{i}",
                "model_path": instruct_model_path,
                "type": "system_prompt",
                "params": self._derived_params(
                    default_generation_params,
                    instruct_model,
                    system_prompt=system_prompt.get("template", None),
                ),
            }, model_pool=self.modelpool, accelerator=self.accelerator)

    def _load_role_play_prompt_model(
        self, role_play_prompts=None, model_family_name=None, pretrained_model_name=None,
        instruct_model=None, instruct_model_name=None, instruct_model_path=None, default_generation_params=None,
    ):
        for i, role_play_prompt in enumerate(role_play_prompts):
            self.models[instruct_model_name + f"_with_role_play_prompt_{i}"] = InstructModel({
                "model_family": model_family_name,
                "pretrained_model": pretrained_model_name,
                "instruct_model": instruct_model_name,
                "base_model": instruct_model_name,
                "model_name": instruct_model_name + f"_with_role_play_prompt_{i}",
                "model_path": instruct_model_path,
                "type": "role_play_prompt",
                "params": self._derived_params(
                    default_generation_params,
                    instruct_model,
                    role_play_prompt=role_play_prompt.get("template", None),
                ),
            }, model_pool=self.modelpool, accelerator=self.accelerator)

    def _load_rag_model(
        self, rag_configs=None, model_family_name=None, pretrained_model_name=None,
        instruct_model=None, instruct_model_name=None, default_generation_params=None,
    ):
        base_params = instruct_base_params(default_generation_params, instruct_model)
        for i, rag_entry in enumerate(rag_configs):
            model_name = instruct_model_name + f"_rag_{i}"
            model_config = {
                **dict(rag_entry),
                "model_family": model_family_name,
                "pretrained_model": pretrained_model_name,
                "instruct_model": instruct_model_name,
                "base_model": instruct_model_name,
                "model_name": model_name,
                "type": "rag",
                "params": base_params,
            }
            self.models[model_name] = RAGModel(model_config, model_pool=self.modelpool, accelerator=self.accelerator)

    def _load_cot_model(
        self, cot_configs=None, model_family_name=None, pretrained_model_name=None,
        instruct_model=None, instruct_model_name=None, instruct_model_path=None, default_generation_params=None,
    ):
        for i, cot_prompt in enumerate(cot_configs):
            self.models[instruct_model_name + f"_with_cot_prompt_{i}"] = InstructModel({
                "model_family": model_family_name,
                "pretrained_model": pretrained_model_name,
                "instruct_model": instruct_model_name,
                "base_model": instruct_model_name,
                "model_name": instruct_model_name + f"_with_cot_prompt_{i}",
                "type": "cot_prompt",
                "model_path": instruct_model_path,
                "params": self._derived_params(
                    default_generation_params,
                    instruct_model,
                    cot_prompt=cot_prompt.get("template", None),
                ),
            }, model_pool=self.modelpool, accelerator=self.accelerator)

    def _load_sampling_model(
        self, sampling_configs=None, model_family_name=None, pretrained_model_name=None,
        instruct_model=None, instruct_model_name=None, instruct_model_path=None, default_generation_params=None,
    ):
        base_params = instruct_base_params(default_generation_params, instruct_model)
        for i, sampling_config in enumerate(sampling_configs):
            self.models[instruct_model_name + f"_sampling_{i}"] = InstructModel({
                "model_family": model_family_name,
                "pretrained_model": pretrained_model_name,
                "instruct_model": instruct_model_name,
                "base_model": instruct_model_name,
                "model_name": instruct_model_name + f"_sampling_{i}",
                "model_path": instruct_model_path,
                "type": "sampling",
                "params": merge_model_params(base_params, sampling_config),
            }, model_pool=self.modelpool, accelerator=self.accelerator)

    def _load_predeployed_model(
        self, predeployed_models=None, model_family_name=None,
        pretrained_model_name=None, instruct_model=None, instruct_model_name=None,
        default_generation_params=None,
    ):
        base_params = instruct_base_params(default_generation_params, instruct_model)
        for predeployed_model in predeployed_models:
            predeployed_model_name = predeployed_model.get("model_name", None)
            predeployed_model_path = predeployed_model.get("model_path", None)
            predeployed_model_type = predeployed_model.get("type", None)
            if predeployed_model_name is not None:
                model_cfg = {
                    **predeployed_model,
                    "model_family": model_family_name,
                    "pretrained_model": pretrained_model_name,
                    "instruct_model": instruct_model_name,
                    "base_model": predeployed_model_name,
                    "model_name": predeployed_model_name,
                    "model_path": predeployed_model_path,
                    "type": predeployed_model_type,
                    "params": merge_model_params(base_params, predeployed_model),
                }
                if predeployed_model.get("provider") in _API_PROVIDERS:
                    self.models[predeployed_model_name] = self._make_api_model(model_cfg)
                elif predeployed_model_path is not None:
                    instruct_path = (instruct_model or {}).get("model_path")
                    self.modelpool.register_model(
                        predeployed_model_name,
                        predeployed_model_path,
                        torch_dtype=predeployed_model.get("torch_dtype"),
                        chat_template_source=instruct_path,
                    )
                    self.models[predeployed_model_name] = BaseModel(
                        model_cfg, model_pool=self.modelpool, accelerator=self.accelerator
                    )

    def _make_api_model(self, model_cfg):
        """Instantiate the correct API model class based on provider."""
        if model_cfg.get("provider") == "anthropic":
            return AnthropicModel(
                model_cfg, model_pool=self.modelpool, accelerator=self.accelerator
            )
        return APIModel(
            model_cfg, model_pool=self.modelpool, accelerator=self.accelerator
        )

    def get_model_pool(self):
        return self.modelpool

    def get_model(self, model_name):
        return self.models.get(model_name)

    def list_available_models(self):
        return list(self.models.keys())

    def get_all_models(self):
        return self.models
