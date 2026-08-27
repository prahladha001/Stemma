#!/usr/bin/env python3
"""Rerun Stemma verification for DeepSeek suspects only and merge into existing metrics."""

import csv
import logging
import os
import shutil
import sys
from pathlib import Path

# Load .env
env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip())

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "outputs_hf_api"
DEEPSEEK_SUSPECTS = ["DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-R1-Distill-Llama-8B"]


def load_existing_metrics(path):
    """Load existing metrics.csv into {(source, suspect): score}."""
    scores = {}
    suspects = []
    sources = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        suspects = header[1:]
        for row in reader:
            source = row[0]
            sources.append(source)
            for suspect, val in zip(suspects, row[1:]):
                scores[(source, suspect)] = float(val)
    return sources, suspects, scores


def write_merged_metrics(path, sources, suspects, scores):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_model", *suspects])
        for source in sources:
            row = [source]
            for suspect in suspects:
                row.append(f"{scores.get((source, suspect), 0.0):.6f}")
            writer.writerow(row)


def main():
    from stemma.method.config import load_config, suppress_transformers_generation_flag_warnings
    from stemma.method.state import RunState
    from stemma.method.verification.run import run_verification
    from stemma.models.factory import create_benchmark
    from stemma.models.torch_compile import disable_torch_compile

    suppress_transformers_generation_flag_warnings()
    disable_torch_compile()

    metrics_path = Path(OUTPUT_DIR) / "metrics.csv"
    backup_path = Path(OUTPUT_DIR) / "metrics_backup.csv"

    # 1. Back up existing metrics
    if metrics_path.exists():
        shutil.copy2(metrics_path, backup_path)
        logger.info("Backed up %s -> %s", metrics_path, backup_path)
        old_sources, old_suspects, old_scores = load_existing_metrics(metrics_path)
    else:
        old_sources, old_suspects, old_scores = [], [], {}

    # 2. Load checkpoint + benchmark
    logger.info("Loading construction checkpoint from %s", OUTPUT_DIR)
    state = RunState.load_checkpoint(OUTPUT_DIR, "construction")

    benchmark_config = load_config("configs/benchmark_hf_api.yaml")
    benchmark = create_benchmark(benchmark_config)

    # 3. Run verification for DeepSeek only (temporary output dir)
    tmp_dir = OUTPUT_DIR + "_deepseek_rerun"
    os.makedirs(tmp_dir, exist_ok=True)

    logger.info("Running verification for suspects: %s", DEEPSEEK_SUSPECTS)
    new_metrics_path = run_verification(
        benchmark,
        load_config("configs/stemma_hf_api.yaml"),
        state,
        output_dir=tmp_dir,
        models=DEEPSEEK_SUSPECTS,
    )

    # 4. Merge new DeepSeek scores into existing metrics
    _, _, new_scores = load_existing_metrics(new_metrics_path)

    merged = dict(old_scores)
    updated = 0
    for (src, sus), score in new_scores.items():
        merged[(src, sus)] = score
        updated += 1
        logger.info("Updated %s -> %s: %.6f", src, sus, score)

    write_merged_metrics(metrics_path, old_sources, old_suspects, merged)
    logger.info("Wrote merged metrics to %s (%d pairs updated)", metrics_path, updated)

    # 5. Clean up temp dir
    shutil.rmtree(tmp_dir, ignore_errors=True)
    logger.info("Done.")


if __name__ == "__main__":
    main()
