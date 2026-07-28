"""Benchmark model registry and public API."""

from stemma.models.config import (
    instruct_base_params,
    merge_model_params,
    parse_query_interface,
    resolve_query_interface,
    should_wrap_chat_template,
)
from stemma.models.models import (
    BaseModel,
    InstructModel,
    ModelInterface,
    RAGModel,
)

__all__ = [
    "BaseModel",
    "Benchmark",
    "InstructModel",
    "ModelInterface",
    "RAGModel",
    "instruct_base_params",
    "merge_model_params",
    "parse_query_interface",
    "resolve_query_interface",
    "should_wrap_chat_template",
]


def __getattr__(name: str):
    if name == "Benchmark":
        from stemma.models.registry import Benchmark

        return Benchmark
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
