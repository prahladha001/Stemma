"""Three-stage Stemma pipeline.

Stage 1 (calibration): per-model prompt selection.
Stage 2 (construction): whitebox extraction + probe pool selection.
Stage 3 (verification): blackbox generation, parsing and top1 scoring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from stemma.method.calibration.run import run_calibration
from stemma.method.construction.run import run_construction
from stemma.method.state import RunState
from stemma.method.verification.run import run_verification


def run(
    benchmark,
    config: Dict[str, Any],
    *,
    output_dir: str,
    models: Optional[List[str]] = None,
) -> Path:
    """Run all three stages and return the path to ``metrics.csv``."""
    state = RunState()
    run_calibration(benchmark, config, state, models=models)
    run_construction(benchmark, config, state, models=models)
    metrics_path = run_verification(
        benchmark, config, state, output_dir=output_dir, models=models
    )
    return metrics_path
