"""Evaluate detection metrics from stemma metrics.csv files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Sequence

from analysis.metrics_eval.metrics import compute_detection_metrics
from analysis.metrics_eval.pairs import PARENT_COHORTS, PairFilter, ParentCohort, collect_filtered_pairs
from analysis.metrics_eval.registry import infer_benchmark_config, load_benchmark_registry, load_metrics_matrix

SUMMARY_FILENAME = "detection_summary.csv"

COHORT_LABELS: dict[ParentCohort, str] = {
    "pretrained": "Pretrained parents",
    "instruct": "Instruct parents",
    "all": "All parents",
}

RESULT_FIELDS = (
    "metrics_path",
    "parent_cohort",
    "benchmark_config",
    "n_pairs",
    "n_pos",
    "n_neg",
    "auc",
    "pauc_5pct",
    "tpr_at_1pct_fpr",
    "d_prime",
    "exclude_self_pairs",
    "exclude_instruct_parent_pretrained",
)

METRIC_DISPLAY = (
    ("auc", "AUROC"),
    ("pauc_5pct", "pAUC@5%FPR"),
    ("tpr_at_1pct_fpr", "TPR@1%FPR"),
    ("d_prime", "d'"),
)


def evaluate_metrics_csv(
    metrics_path: Path,
    *,
    benchmark_config: str | None = None,
    pair_filter: PairFilter | None = None,
) -> List[Dict[str, Any]]:
    resolved_filter = pair_filter or PairFilter()
    resolved_benchmark = benchmark_config or infer_benchmark_config(metrics_path)
    registry = load_benchmark_registry(resolved_benchmark)
    df = load_metrics_matrix(metrics_path)

    rows: List[Dict[str, Any]] = []
    for cohort in PARENT_COHORTS:
        parent_type = None if cohort == "all" else cohort
        scores, labels = collect_filtered_pairs(
            df,
            registry,
            resolved_filter,
            parent_type=parent_type,
        )
        if scores.size == 0:
            continue
        stats = compute_detection_metrics(scores, labels)
        rows.append(
            {
                "metrics_path": str(metrics_path),
                "parent_cohort": cohort,
                "benchmark_config": resolved_benchmark,
                "n_pairs": stats.n_pairs,
                "n_pos": stats.n_pos,
                "n_neg": stats.n_neg,
                "auc": stats.auc,
                "pauc_5pct": stats.pauc_5pct,
                "tpr_at_1pct_fpr": stats.tpr_at_1pct_fpr,
                "d_prime": stats.d_prime,
                "exclude_self_pairs": resolved_filter.exclude_self_pairs,
                "exclude_instruct_parent_pretrained": (
                    resolved_filter.exclude_instruct_parent_pretrained
                ),
            }
        )
    return rows


def evaluate_many(
    metrics_paths: Sequence[Path],
    *,
    benchmark_config: str | None = None,
    pair_filter: PairFilter | None = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in metrics_paths:
        rows.extend(
            evaluate_metrics_csv(
                path,
                benchmark_config=benchmark_config,
                pair_filter=pair_filter,
            )
        )
    return rows


def write_summary_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RESULT_FIELDS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def default_output_path(metrics_path: Path) -> Path:
    return metrics_path.parent / SUMMARY_FILENAME


def format_results_table(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "(no results)"

    by_file: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_file.setdefault(str(row["metrics_path"]), []).append(row)

    sections: List[str] = []
    label_width = max(len(label) for _, label in METRIC_DISPLAY)
    for file_rows in by_file.values():
        head = file_rows[0]
        lines = [
            "Detection metrics",
            "-" * 40,
            f"File: {head['metrics_path']}",
            f"Benchmark: {head['benchmark_config']}",
            "",
        ]
        for row in file_rows:
            cohort = COHORT_LABELS.get(row["parent_cohort"], str(row["parent_cohort"]))
            lines.append(
                f"[{cohort}]  Pairs: {row['n_pairs']} ({row['n_pos']} pos, {row['n_neg']} neg)"
            )
            lines.append(f"{'Metric':<{label_width}}  Value")
            lines.append("-" * (label_width + 10))
            for field, label in METRIC_DISPLAY:
                lines.append(f"{label:<{label_width}}  {float(row[field]):.4f}")
            lines.append("")
        sections.append("\n".join(lines).rstrip())
    return "\n\n".join(sections)
