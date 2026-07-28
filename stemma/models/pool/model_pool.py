import logging
from collections import OrderedDict
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedModel
from accelerate import dispatch_model, infer_auto_device_map
from accelerate.utils import get_balanced_memory
import gc

from peft import PeftConfig, PeftModel

from stemma.models.model_dtype import resolve_model_torch_dtype
from stemma.models.torch_compile import clear_model_generation_compile

logger = logging.getLogger(__name__)

_TOKENIZER_LOAD_ERRORS = (OSError, TypeError, ValueError, AttributeError)


def _require_gptqmodel():
    """Import GPTQ helpers lazily (only needed when loading a quantized checkpoint)."""
    try:
        from gptqmodel import BACKEND, GPTQModel
        from gptqmodel.nn_modules.qlinear.torch import BaseQuantLinear

        # gptqmodel>=7 renamed TorchQuantLinear -> TorchLinear.
        try:
            from gptqmodel.nn_modules.qlinear.torch import TorchLinear as TorchQLinear
        except ImportError:
            from gptqmodel.nn_modules.qlinear.torch import TorchQuantLinear as TorchQLinear
    except ImportError as exc:
        raise ImportError(
            "Loading GPTQ/quantized models requires a compatible 'gptqmodel' "
            f"(import failed: {exc}). Reinstall deps (pip install -e .) or "
            "use non-quantized model types."
        ) from exc
    return BACKEND, GPTQModel, BaseQuantLinear, TorchQLinear


def _peft_base_model_path(path: str) -> str | None:
    """Return PEFT base_model_name_or_path when path is an adapter repo."""
    try:
        base = PeftConfig.from_pretrained(path).base_model_name_or_path
        return str(base) if base else None
    except Exception:
        return None


def _has_chat_template(tokenizer) -> bool:
    return bool(getattr(tokenizer, "chat_template", None))


def _borrow_chat_template(tokenizer, source_path: str, model_name: str) -> bool:
    """Copy chat_template from source_path; keep target tokenizer vocab unchanged."""
    try:
        source = AutoTokenizer.from_pretrained(source_path)
    except _TOKENIZER_LOAD_ERRORS as exc:
        logger.warning(
            "chat_template source load failed for %s (%s): %s",
            model_name,
            source_path,
            exc,
        )
        return False
    if not _has_chat_template(source):
        return False
    tokenizer.chat_template = source.chat_template
    logger.info("Copied chat_template for %s from %s", model_name, source_path)
    return True


def _maybe_borrow_chat_template(
    tokenizer,
    model_name: str,
    model_path: str,
    template_source: str | None,
) -> None:
    if _has_chat_template(tokenizer):
        return
    for source in _chat_template_source_candidates(model_path, template_source):
        if _borrow_chat_template(tokenizer, source, model_name):
            return


def _chat_template_source_candidates(
    model_path: str,
    template_source: str | None,
) -> list[str]:
    candidates: list[str] = []
    if template_source and template_source != model_path:
        candidates.append(template_source)
    peft_base = _peft_base_model_path(model_path)
    if peft_base and peft_base != model_path and peft_base not in candidates:
        candidates.append(peft_base)
    return candidates


class ModelPool:
    def __init__(self, accelerator=None, max_loaded_models=1, offload_path=None):
        self.tokenizers = OrderedDict()
        self.model_paths = OrderedDict()
        self._chat_template_sources: OrderedDict[str, str] = OrderedDict()
        self._model_dtypes = OrderedDict()
        self.accelerator = accelerator
        self.current_loaded_models = OrderedDict()
        self.pinned_models: set[str] = set()
        self.max_loaded_models = max_loaded_models
        self.offload_path = offload_path
        self._gptq_backend = None

    def _gptq_backend_obj(self):
        if self._gptq_backend is None:
            BACKEND, _, _, _ = _require_gptqmodel()
            self._gptq_backend = BACKEND("torch")
        return self._gptq_backend

    def register_model(
        self,
        model_name,
        model_path,
        torch_dtype=None,
        *,
        chat_template_source: str | None = None,
    ):
        """
        Register the model path, but do not load the model.
        """
        self.model_paths[model_name] = model_path
        if chat_template_source:
            self._chat_template_sources[model_name] = chat_template_source
        self._model_dtypes[model_name] = resolve_model_torch_dtype(
            model_name,
            model_path,
            explicit=torch_dtype,
        )

    def _load_dtype(self, model_name: str) -> torch.dtype:
        if model_name in self._model_dtypes:
            return self._model_dtypes[model_name]
        path = self.model_paths.get(model_name, "")
        return resolve_model_torch_dtype(model_name, path)

    def pin_model(self, model_name: str) -> None:
        """Keep ``model_name`` loaded; LRU eviction will not unload it."""
        self.pinned_models.add(model_name)

    def unpin_model(self, model_name: str) -> None:
        self.pinned_models.discard(model_name)

    def _evictable_loaded_count(self) -> int:
        return sum(
            1 for name in self.current_loaded_models if name not in self.pinned_models
        )

    def _evict_lru_unpinned(self, logger) -> bool:
        """Unload the least recently used non-pinned model. Returns False if none."""
        for name in self.current_loaded_models:
            if name in self.pinned_models:
                continue
            model_to_unload = self.current_loaded_models[name]
            logger.info(f"Unloading {name} to make room for a new model")
            self._completely_unload_model(model_to_unload, name, logger)
            del self.current_loaded_models[name]
            logger.info(f"Successfully unloaded {name} and freed all memory")
            return True
        return False

    def get_tokenizer(self, model_name):
        """
        Get the tokenizer for the specified model, load it on demand and cache it.
        """
        if model_name in self.tokenizers:
            return self.tokenizers[model_name]
        path = self.model_paths.get(model_name)
        if not path:
            return None

        last_error = None
        tokenizer = None
        used_path = path
        try:
            tokenizer = AutoTokenizer.from_pretrained(path)
        except _TOKENIZER_LOAD_ERRORS as exc:
            last_error = exc
            base_path = _peft_base_model_path(path)
            if base_path:
                try:
                    tokenizer = AutoTokenizer.from_pretrained(base_path)
                    used_path = base_path
                except _TOKENIZER_LOAD_ERRORS as fallback_exc:
                    last_error = fallback_exc

        if tokenizer is None:
            if last_error is not None:
                raise last_error
            return None

        if used_path != path:
            logger.info(
                "Loaded tokenizer for %s from %s (fallback from %s)",
                model_name,
                used_path,
                path,
            )
        elif not _has_chat_template(tokenizer):
            _maybe_borrow_chat_template(
                tokenizer,
                model_name,
                path,
                self._chat_template_sources.get(model_name),
            )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.tokenizers[model_name] = tokenizer
        return tokenizer

    def get_model(self, model_name, type=None, *, dequantize_gptq=False):
        """
        Get the model object, load it to the specified device (default GPU) on demand.
        Uses accelerator for proper multi-GPU management if available.
        """
        logger = logging.getLogger(__name__)
        if self.model_paths[model_name] is None:
            raise ValueError(f"Model {model_name} not registered.")
        else:
            if model_name not in self.current_loaded_models.keys():
                while self._evictable_loaded_count() >= self.max_loaded_models:
                    if not self._evict_lru_unpinned(logger):
                        break

                # Load the new model
                load_dtype = self._load_dtype(model_name)
                logger.info("Loading %s with torch_dtype=%s", model_name, load_dtype)
                if type == "adapter":
                    adapter_path = self.model_paths[model_name]
                    base_path = PeftConfig.from_pretrained(
                        adapter_path
                    ).base_model_name_or_path
                    base_model = AutoModelForCausalLM.from_pretrained(
                        base_path,
                        device_map="auto",
                        torch_dtype=load_dtype,
                    )
                    model = PeftModel.from_pretrained(
                        base_model,
                        adapter_path,
                        is_trainable=False,
                    )
                    model = model.merge_and_unload()
                elif type == "quantization":
                    _, GPTQModel, _, _ = _require_gptqmodel()
                    if dequantize_gptq:
                        model = GPTQModel.load(
                            self.model_paths[model_name],
                            device_map={"": "cpu"},
                            torch_dtype=load_dtype,
                            backend=self._gptq_backend_obj(),
                        )
                        model = dequantize_model(model, load_dtype)
                        no_split_module_classes = model._no_split_modules
                        max_memory = get_balanced_memory(
                            model,
                            max_memory=None,
                            no_split_module_classes=no_split_module_classes,
                            dtype=load_dtype,
                        )

                        device_map = infer_auto_device_map(
                            model,
                            max_memory=max_memory,
                            no_split_module_classes=no_split_module_classes,
                            dtype=load_dtype,
                        )
                        model = dispatch_model(model, device_map=device_map)
                    else:
                        model = GPTQModel.load(
                            self.model_paths[model_name],
                            device_map="auto",
                            torch_dtype=load_dtype,
                            backend=self._gptq_backend_obj(),
                        )
                else:
                    model = AutoModelForCausalLM.from_pretrained(
                        self.model_paths[model_name], 
                        device_map="auto", 
                        torch_dtype=load_dtype
                    )
                clear_model_generation_compile(model)
                self.current_loaded_models[model_name] = model
                logger.info(f"{len(self.current_loaded_models)} models loaded in the pool")
                
            else:
                # Move to end (most recently used)
                model = self.current_loaded_models.pop(model_name)
                self.current_loaded_models[model_name] = model
                
            return self.current_loaded_models[model_name]

    def list_models(self):
        """
        List all registered models.
        """
        return list(self.model_paths.keys())
    
    def _completely_unload_model(self, model, model_name, logger):
        """
        Completely unload a model from memory, including GPU and CPU memory.
        """
        
        try:
            # Step 1: Clear all hooks that might keep references
            if hasattr(model, '_forward_hooks'):
                model._forward_hooks.clear()
            if hasattr(model, '_backward_hooks'):
                model._backward_hooks.clear()
            if hasattr(model, '_forward_pre_hooks'):
                model._forward_pre_hooks.clear()
            
            # Step 2: Handle models with device_map (distributed across devices)
            if hasattr(model, 'hf_device_map'):
                logger.info(f"Model {model_name} has device_map, performing distributed cleanup")
                
                # For models with device_map, we need to clear each device
                for module_name, device in model.hf_device_map.items():
                    try:
                        module = model
                        for attr in module_name.split('.'):
                            if attr:
                                module = getattr(module, attr)
                        
                        # Move module to CPU and clear its data
                        if hasattr(module, 'weight') and module.weight is not None:
                            module.weight.data = module.weight.data.cpu()
                            del module.weight
                        if hasattr(module, 'bias') and module.bias is not None:
                            module.bias.data = module.bias.data.cpu()
                            del module.bias
                    except Exception as e:
                        logger.warning(f"Error clearing module {module_name}: {e}")
                
                # Clear the device map
                if hasattr(model, 'hf_device_map'):
                    del model.hf_device_map
            
            # Step 3: Move all parameters and buffers to CPU and delete them
            params_to_delete = []
            buffers_to_delete = []
            
            for name, param in model.named_parameters():
                if param.device.type == 'cuda':
                    param.data = param.data.cpu()
                params_to_delete.append((name, param))
            
            for name, buffer in model.named_buffers():
                if buffer.device.type == 'cuda':
                    buffer.data = buffer.data.cpu()
                buffers_to_delete.append((name, buffer))
            
            # Clear parameter and buffer references
            for name, param in params_to_delete:
                try:
                    delattr(model, name.split('.')[-1]) if '.' not in name else None
                except:
                    pass
                del param
                
            for name, buffer in buffers_to_delete:
                try:
                    delattr(model, name.split('.')[-1]) if '.' not in name else None
                except:
                    pass
                del buffer
            
            # Step 4: Clear model's internal state
            if hasattr(model, 'config'):
                del model.config
            if hasattr(model, 'generation_config'):
                del model.generation_config
            
            # Step 5: Force model to CPU (if not already done)
            try:
                model.cpu()
            except:
                pass
            
            # Step 6: Multiple rounds of cleanup
            for i in range(3):
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    # Reset peak memory stats
                    torch.cuda.reset_peak_memory_stats()
            
            logger.info(f"Model {model_name} completely unloaded from memory")
            
        except Exception as e:
            logger.error(f"Error during complete model unloading: {e}")
            # Fallback: still try basic cleanup
            try:
                model.cpu()
                gc.collect()
                torch.cuda.empty_cache()
            except:
                pass

def dequantize_model(model: PreTrainedModel, dtype: torch.dtype):
    _, _, BaseQuantLinear, TorchQLinear = _require_gptqmodel()
    modules_to_replace = []
    # First, collect all quantized modules that need to be replaced
    for name, module in model.named_modules():
        if isinstance(module, BaseQuantLinear):
            if not isinstance(module, TorchQLinear):
                raise ValueError(
                    "Only torch-backend GPTQ linears are supported for dequantization. "
                    "Please load the model with backend='torch'."
                )
            modules_to_replace.append((name, module))

    for name, module in modules_to_replace:
        # Create a new, non-quantized nn.Linear module
        # Since the model is on CPU, the new module is also created on CPU
        device = torch.device("cpu")
        has_bias = module.bias is not None and module.bias.numel() > 0

        new_module = nn.Linear(
            in_features=module.in_features,
            out_features=module.out_features,
            bias=has_bias,
            device=device,
            dtype=dtype
        )

        # Dequantize the weights and assign them to the new module
        # The .T is used depending on the output shape of `dequantize_weight`.
        # Assume `dequantize_weight` outputs (in, out), after transpose it becomes (out, in), matching nn.Linear.weight shape.
        dequantized_weight = module.dequantize_weight().T
        new_module.weight = nn.Parameter(dequantized_weight.detach())

        if has_bias:
            new_module.bias = nn.Parameter(module.bias.detach())

        # Use a more robust way to locate and replace the submodule in the parent module
        parent_name, module_name = name.rsplit('.', 1) if '.' in name else ('', name)
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, module_name, new_module)

    # Clean up quantization information in the model config
    if hasattr(model.config, 'quantization_config'):
        del model.config.quantization_config
        model.config.is_quantized = False # Add a flag

    return model.model