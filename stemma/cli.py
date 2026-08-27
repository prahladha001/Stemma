"""Stemma command-line interface.

Subcommands
-----------
``stemma run``         Full three-stage pipeline (original behaviour).
``stemma calibrate``   Calibrate a single model.
``stemma extract``     Whitebox extraction for a single model.
``stemma select``      Probe selection for a single parent model.
``stemma verify``      Verification for one (parent, suspect) pair.
``stemma metrics``     Assemble cached verification results into CSV files.
``stemma status``      Show what state is cached.
"""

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


# --- Argument parsing ---------------------------------------------------------


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    """Register arguments shared by all subcommands."""
    parser.add_argument(
        "--config",
        type=str,
        default="configs/stemma_base.yaml",
        help="Stemma pipeline config (YAML).",
    )
    parser.add_argument(
        "--benchmark-config",
        type=str,
        default="configs/benchmark_main.yaml",
        help="Benchmark model-registry config (YAML).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for state cache and output files.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the config seed.",
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="stemma", description="Stemma lineage fingerprinting")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # stemma run  (original full pipeline)
    run_parser = subparsers.add_parser("run", help="Run the full three-stage pipeline")
    _add_common_args(run_parser)
    run_parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated model names to restrict parents/suspects.",
    )
    run_parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from checkpoints (skip completed stages).",
    )

    # stemma calibrate
    cal_parser = subparsers.add_parser("calibrate", help="Calibrate a single model")
    _add_common_args(cal_parser)
    cal_parser.add_argument("--model", type=str, required=True, help="Model name to calibrate.")
    cal_parser.add_argument("--force", action="store_true", help="Re-run even if cached.")

    # stemma extract
    ext_parser = subparsers.add_parser("extract", help="Whitebox extraction for a single model")
    _add_common_args(ext_parser)
    ext_parser.add_argument("--model", type=str, required=True, help="Model name to extract.")
    ext_parser.add_argument("--force", action="store_true", help="Re-run even if cached.")

    # stemma select
    sel_parser = subparsers.add_parser("select", help="Probe selection for a single parent model")
    _add_common_args(sel_parser)
    sel_parser.add_argument("--model", type=str, required=True, help="Parent model name.")
    sel_parser.add_argument("--force", action="store_true", help="Re-run even if cached.")

    # stemma generate
    gen_parser = subparsers.add_parser("generate", help="Precompute suspect responses for all parent probes")
    _add_common_args(gen_parser)
    gen_parser.add_argument("--model", type=str, required=True, help="Suspect model name.")
    gen_parser.add_argument("--force", action="store_true", help="Re-run even if cached.")

    # stemma verify
    ver_parser = subparsers.add_parser("verify", help="Verify one (parent, suspect) pair")
    _add_common_args(ver_parser)
    ver_parser.add_argument("--parent", type=str, required=True, help="Parent (source) model.")
    ver_parser.add_argument("--suspect", type=str, required=True, help="Suspect model.")
    ver_parser.add_argument("--force", action="store_true", help="Re-run even if cached.")

    # stemma metrics
    met_parser = subparsers.add_parser("metrics", help="Assemble cached results into CSV files")
    _add_common_args(met_parser)

    # stemma status
    stat_parser = subparsers.add_parser("status", help="Show cached state summary")
    _add_common_args(stat_parser)

    return parser.parse_args(argv)


# --- Helpers ------------------------------------------------------------------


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


def _load_configs(args: argparse.Namespace):
    """Load and prepare benchmark + pipeline configs from CLI args."""
    benchmark_config = load_config(args.benchmark_config)
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    args.seed = config.get("seed", 42)
    return benchmark_config, config


# --- Command handlers ---------------------------------------------------------


def _run(args: argparse.Namespace) -> int:
    _require_hf_token()
    benchmark_config, config = _load_configs(args)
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


def _calibrate(args: argparse.Namespace) -> int:
    _require_hf_token()
    benchmark_config, config = _load_configs(args)
    suppress_transformers_generation_flag_warnings()
    accelerator, _device = _setup_environment(args)
    benchmark = create_benchmark(benchmark_config, accelerator=accelerator)

    if accelerator.is_main_process:
        pipeline.calibrate_model(
            benchmark,
            config,
            args.model,
            output_dir=args.output_dir,
            force=args.force,
        )
        logger.info("Calibration done for %s", args.model)

    accelerator.wait_for_everyone()
    return 0


def _extract(args: argparse.Namespace) -> int:
    _require_hf_token()
    benchmark_config, config = _load_configs(args)
    suppress_transformers_generation_flag_warnings()
    accelerator, _device = _setup_environment(args)
    benchmark = create_benchmark(benchmark_config, accelerator=accelerator)

    if accelerator.is_main_process:
        pipeline.extract_model(
            benchmark,
            config,
            args.model,
            output_dir=args.output_dir,
            force=args.force,
        )
        logger.info("Extraction done for %s", args.model)

    accelerator.wait_for_everyone()
    return 0


def _select(args: argparse.Namespace) -> int:
    benchmark_config, config = _load_configs(args)
    suppress_transformers_generation_flag_warnings()
    accelerator, _device = _setup_environment(args)
    benchmark = create_benchmark(benchmark_config, accelerator=accelerator)

    if accelerator.is_main_process:
        pipeline.select_model(
            benchmark,
            config,
            args.model,
            output_dir=args.output_dir,
            force=args.force,
        )
        logger.info("Probe selection done for %s", args.model)

    accelerator.wait_for_everyone()
    return 0


def _generate(args: argparse.Namespace) -> int:
    _require_hf_token()
    benchmark_config, config = _load_configs(args)
    suppress_transformers_generation_flag_warnings()
    accelerator, _device = _setup_environment(args)
    benchmark = create_benchmark(benchmark_config, accelerator=accelerator)

    if accelerator.is_main_process:
        pipeline.generate_suspect(
            benchmark,
            config,
            args.model,
            output_dir=args.output_dir,
            force=args.force,
        )
        logger.info("Generation done for suspect %s", args.model)

    accelerator.wait_for_everyone()
    return 0


def _verify(args: argparse.Namespace) -> int:
    _require_hf_token()
    benchmark_config, config = _load_configs(args)
    suppress_transformers_generation_flag_warnings()
    accelerator, _device = _setup_environment(args)
    benchmark = create_benchmark(benchmark_config, accelerator=accelerator)

    if accelerator.is_main_process:
        pipeline.verify_pair(
            benchmark,
            config,
            args.parent,
            args.suspect,
            output_dir=args.output_dir,
            force=args.force,
        )
        logger.info("Verification done for %s -> %s", args.parent, args.suspect)

    accelerator.wait_for_everyone()
    return 0


def _metrics(args: argparse.Namespace) -> int:
    metrics_path = pipeline.assemble_metrics(output_dir=args.output_dir)
    logger.info("Metrics assembled: %s", metrics_path)
    return 0


def _status(args: argparse.Namespace) -> int:
    benchmark_config, config = _load_configs(args)
    suppress_transformers_generation_flag_warnings()
    accelerator, _device = _setup_environment(args)
    benchmark = create_benchmark(benchmark_config, accelerator=accelerator)

    if accelerator.is_main_process:
        pipeline.print_status(benchmark, config, output_dir=args.output_dir)
    return 0


# --- Main ---------------------------------------------------------------------

_COMMAND_HANDLERS = {
    "run": _run,
    "calibrate": _calibrate,
    "extract": _extract,
    "select": _select,
    "generate": _generate,
    "verify": _verify,
    "metrics": _metrics,
    "status": _status,
}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    handler = _COMMAND_HANDLERS.get(args.command)
    if handler is None:
        return 1
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
