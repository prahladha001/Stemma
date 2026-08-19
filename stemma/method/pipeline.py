"""Three-stage Stemma pipeline.

Stage 1 (calibration): per-model prompt selection.
Stage 2 (construction): whitebox extraction + probe pool selection.
Stage 3 (verification): blackbox generation, parsing and top1 scoring.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from stemma.method.calibration.run import run_calibration
from stemma.method.construction.run import run_construction
from stemma.method.state import RunState
from stemma.method.verification.run import run_verification

logger = logging.getLogger(__name__)


def run(
    benchmark,
    config: Dict[str, Any],
    *,
    output_dir: str,
    models: Optional[List[str]] = None,
    resume: bool = False,
) -> Path:
    """Run all three stages and return the path to ``metrics.csv``.

    When *resume* is True, skip stages whose checkpoint already exists in
    *output_dir* and reload the saved state instead.
    """
    state = RunState()

    # --- Stage 1: calibration ---
    if resume and RunState.has_checkpoint(output_dir, "calibration"):
        logger.info("Resuming: loading calibration checkpoint")
        state = RunState.load_checkpoint(output_dir, "calibration")
    else:
        run_calibration(benchmark, config, state, models=models)
        state.save_checkpoint(output_dir, "calibration")

    # --- Stage 2: construction ---
    if resume and RunState.has_checkpoint(output_dir, "construction"):
        logger.info("Resuming: loading construction checkpoint")
        state = RunState.load_checkpoint(output_dir, "construction")
    else:
        run_construction(benchmark, config, state, models=models)
        state.save_checkpoint(output_dir, "construction")

    # --- Stage 3: verification ---
    metrics_path = run_verification(
        benchmark, config, state, output_dir=output_dir, models=models
    )
    return metrics_path
