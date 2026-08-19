"""Stemma command-line interface: a single ``stemma run`` entry point."""

from __future__ import annotations

import argparse
import logging
import os
import random

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import numpy as np
import torch
from transformers import set_seed

from stemma.method import pipeline
from stemma.method.config import (
    load_config,
    suppress_transformers_generation_flag_warnings,
)
from stemma.models.factory import create_benchmark
from stemma.models.torch_compile import disable_torch_compile

logger = logging.getLogger(__name__)


def _setup_environment(args):
    """Set seeds, deterministic CUDA flags, and return an Accelerator."""
    from accelerate import Accelerator

    disable_torch_compile()

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    try:
        import torch.backends.cudnn as cudnn

        cudnn.deterministic = True
        cudnn.benchmark = False
    except Exception:
        pass

    try:
        torch.backends.cuda.matmul.allow_tf32 = False  # type: ignore[attr-defined]
        torch.backends.cudnn.allow_tf32 = False  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

    accelerator = Accelerator()
    return accelerator, accelerator.device


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="stemma", description="Stemma lineage fingerprinting")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Run the full three-stage pipeline and write metrics.csv",
    )
    run_parser.add_argument(
        "--config",
        type=str,
        default="configs/stemma_base.yaml",
        help="Stemma pipeline config (YAML).",
    )
    run_parser.add_argument(
        "--benchmark-config",
        type=str,
        default="configs/benchmark_main.yaml",
        help="Benchmark model-registry config (YAML).",
    )
    run_parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory where metrics.csv is written.",
    )
    run_parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated model names to restrict parents/suspects.",
    )
    run_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the config seed.",
    )
    run_parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from checkpoints saved in output-dir (skip completed stages).",
    )
    return parser.parse_args(argv)


def _model_list(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    return [name.strip() for name in raw.split(",") if name.strip()]


def _require_hf_token() -> None:
    """Fail fast: gated models need a Hugging Face read token in the environment."""
    if not (os.environ.get("HF_TOKEN") or "").strip():
        raise SystemExit(
            "HF_TOKEN is required. Export a Hugging Face read token "
            "(https://huggingface.co/settings/tokens) before running. "
            "Also accept access terms on any gated model pages you use."
        )


def _run(args: argparse.Namespace) -> int:
    _require_hf_token()
    benchmark_config = load_config(args.benchmark_config)
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    args.seed = config.get("seed", 42)

    suppress_transformers_generation_flag_warnings()
    accelerator, _device = _setup_environment(args)

    benchmark = create_benchmark(benchmark_config, accelerator=accelerator)

    models = _model_list(args.models)
    if accelerator.is_main_process:
        metrics_path = pipeline.run(
            benchmark,
            config,
            output_dir=args.output_dir,
            models=models,
            resume=args.resume,
        )
        logger.info("Stemma finished. Metrics: %s", metrics_path)

    accelerator.wait_for_everyone()
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    if args.command == "run":
        return _run(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
