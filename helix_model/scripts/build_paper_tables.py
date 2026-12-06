#!/usr/bin/env python
"""Build statistical CSV/LaTeX tables only from canonical HELIX result JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

from helix.eval.ablations import conditions_for_groups
from helix.eval.results import (
    load_canonical_results,
    summarize_results,
    write_summary_tables,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("helix_model/results/runs"))
    parser.add_argument("--run", action="append", required=True, dest="runs")
    parser.add_argument("--out", type=Path, default=Path("helix_model/results/paper"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--metric", action="append", default=None)
    parser.add_argument("--baseline", default="full")
    parser.add_argument("--matrix-group", action="append", default=[])
    args = parser.parse_args()

    paths = []
    for run in args.runs:
        run_dir = args.results_root / run
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Missing requested run directory: {run_dir}")
        canonical = sorted((run_dir / "canonical").glob("*.json"))
        if not canonical:
            raise FileNotFoundError(f"No canonical result JSON files in {run_dir}")
        paths.extend(canonical)
    rows = summarize_results(
        load_canonical_results(paths),
        required_seeds=args.seeds,
        required_metrics=args.metric,
        baseline=args.baseline,
    )
    required = conditions_for_groups(args.matrix_group) if args.matrix_group else []
    if required:
        observed = {row["condition"] for row in rows}
        missing = set(required) - observed
        if missing:
            raise ValueError(f"Required result conditions are missing: {sorted(missing)}")
    write_summary_tables(rows, args.out)
    print(f"Wrote {len(rows)} canonical result rows to {args.out}")


if __name__ == "__main__":
    main()
