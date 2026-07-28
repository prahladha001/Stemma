#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
CONFIG="${CONFIG:-configs/stemma_base.yaml}"
BENCHMARK_CONFIG="${BENCHMARK_CONFIG:-configs/benchmark_main.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
python -m stemma run --config "$CONFIG" --benchmark-config "$BENCHMARK_CONFIG" --output-dir "$OUTPUT_DIR" "$@"
