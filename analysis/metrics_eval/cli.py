"""CLI for stemma metrics.csv detection evaluation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List

from analysis.metrics_eval.evaluate import (
    default_output_path,
    evaluate_many,
    format_results_table,
    write_summary_csv,
)
from analysis.metrics_eval.pairs import PairFilter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute detection metrics (AUROC, pAUC@5%, TPR@1%FPR, d') from metrics.csv.",
    )
    parser.add_argument(
        "--metrics",
        nargs="*",
        default=[],
        help="One or more stemma metrics.csv paths",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=None,
        help="Directory containing metrics.csv files (recursive)",
    )
    parser.add_argument(
        "--benchmark-config",
        default=None,
        help="Benchmark yaml (default: infer from metrics parent dir: main/deploy/raw)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write summary CSV to this path",
    )
    parser.add_argument(
        "--write-csv",
        action="store_true",
        help="Write detection_summary.csv next to each metrics file",
    )
    parser.add_argument(
        "--exclude-self-pairs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop parent==suspect pairs from ROC (default: on)",
    )
    parser.add_argument(
        "--exclude-instruct-parent-pretrained",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Drop instruct parent x same-family pretrained pairs (default: off)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _discover_metrics_files(metrics_dir: Path) -> List[Path]:
    found = list(metrics_dir.rglob("metrics.csv"))
    found.extend(metrics_dir.rglob("*_metrics.csv"))
    return sorted({path.resolve() for path in found if path.is_file()})


def _resolve_metrics_paths(args: argparse.Namespace) -> List[Path]:
    paths: List[Path] = [Path(p).expanduser().resolve() for p in args.metrics]
    if args.metrics_dir is not None:
        paths.extend(_discover_metrics_files(args.metrics_dir.expanduser().resolve()))
    paths = sorted({path for path in paths})
    if not paths:
        raise ValueError("provide --metrics and/or --metrics-dir")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"metrics file not found: {path}")
    return paths


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )

    metrics_paths = _resolve_metrics_paths(args)
    pair_filter = PairFilter(
        exclude_self_pairs=args.exclude_self_pairs,
        exclude_instruct_parent_pretrained=args.exclude_instruct_parent_pretrained,
    )
    rows = evaluate_many(
        metrics_paths,
        benchmark_config=args.benchmark_config,
        pair_filter=pair_filter,
    )
    print(format_results_table(rows))

    if args.output is not None:
        write_summary_csv(args.output, rows)
        logging.info("wrote %s", args.output)
    elif args.write_csv:
        by_file: dict[str, list] = {}
        for row in rows:
            by_file.setdefault(str(row["metrics_path"]), []).append(row)
        for metrics_path, file_rows in by_file.items():
            output_path = default_output_path(Path(metrics_path))
            write_summary_csv(output_path, file_rows)
            logging.info("wrote %s", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
