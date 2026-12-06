"""Canonical, publication-safe evaluation artifacts and statistical tables."""

from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from helix.eval.dedup import DEDUP_SUFFIX
from helix.utils.env import validate_environment

RESULT_SCHEMA = "helix.canonical-result.v1"
# Schema v1 stays unchanged. The deduplicated-test protocol only adds provenance fields
# and a ``<split>_dedup`` split name (see helix.eval.dedup); older results lack them.
_DEDUP_COUNT_FIELDS = ("n_eval_before", "n_eval_after", "n_dropped_train_duplicates")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _validate_finite(value: Any, path: str = "result") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _validate_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_finite(item, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite value at {path}: {value}")


def _flatten_numeric(payload: dict[str, Any], prefix: str = "") -> dict[str, float]:
    values: dict[str, float] = {}
    for key, value in payload.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            values.update(_flatten_numeric(value, name))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            values[name] = float(value)
    return values


def write_canonical_result(
    run_dir: str | Path,
    name: str,
    *,
    run_id: str,
    workflow: str,
    task: str,
    split: str,
    seed: int,
    condition: str,
    metrics: dict[str, Any],
    predictions: list[dict[str, Any]],
    efficiency_trace: list[dict[str, Any]] | None,
    provenance: dict[str, Any],
    config: dict[str, Any],
) -> Path:
    """Write canonical JSON plus raw prediction, per-seed, and efficiency artifacts."""
    run_dir = Path(run_dir)
    canonical_dir = run_dir / "canonical"
    predictions_dir = run_dir / "predictions"
    efficiency_dir = run_dir / "efficiency"
    for directory in (canonical_dir, predictions_dir, efficiency_dir):
        directory.mkdir(parents=True, exist_ok=True)

    predictions_path = predictions_dir / f"{name}.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(_jsonable(prediction), sort_keys=True) + "\n")

    trace = efficiency_trace or []
    trace_path = efficiency_dir / f"{name}.jsonl"
    with trace_path.open("w", encoding="utf-8") as handle:
        for trace_row in trace:
            handle.write(json.dumps(_jsonable(trace_row), sort_keys=True) + "\n")

    result = {
        "schema": RESULT_SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "run_id": run_id,
        "workflow": workflow,
        "task": task,
        "split": split,
        "seed": int(seed),
        "condition": condition,
        "metrics": _jsonable(metrics),
        "artifacts": {
            "raw_predictions": str(predictions_path.relative_to(run_dir)),
            "efficiency_trace": str(trace_path.relative_to(run_dir)),
        },
        "provenance": _jsonable(provenance),
        "environment": validate_environment().to_dict(),
        "resolved_config": _jsonable(config),
    }
    _validate_finite(result)
    result_path = canonical_dir / f"{name}.json"
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    seed_path = run_dir / "tables" / f"{name}_per_seed.csv"
    seed_path.parent.mkdir(parents=True, exist_ok=True)
    row: dict[str, Any] = {
        "run_id": run_id,
        "workflow": workflow,
        "task": task,
        "split": split,
        "condition": condition,
        "seed": seed,
        **_flatten_numeric(metrics),
    }
    with seed_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return result_path


def load_canonical_results(paths: list[Path]) -> list[dict[str, Any]]:
    if not paths:
        raise FileNotFoundError("No canonical result JSON files were provided")
    results = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != RESULT_SCHEMA:
            raise ValueError(f"{path} is not a {RESULT_SCHEMA} result")
        _validate_finite(payload, str(path))
        _validate_dedup_fields(payload, str(path))
        results.append(payload)
    return results


def _validate_dedup_fields(payload: dict[str, Any], where: str) -> None:
    """A ``*_dedup`` split must say it is deduplicated and carry its counts."""
    if not str(payload.get("split", "")).endswith(DEDUP_SUFFIX):
        return
    provenance = payload.get("provenance") or {}
    if provenance.get("test_protocol") != "dedup":
        raise ValueError(f"{where}: split {payload['split']!r} lacks provenance.test_protocol='dedup'")
    for name in _DEDUP_COUNT_FIELDS:
        if not isinstance(provenance.get(name), int) or isinstance(provenance.get(name), bool):
            raise ValueError(f"{where}: dedup result lacks integer provenance.{name}")


PAIRED_TEST_NAME = "paired t-test (two-sided, seeds paired)"
_NO_TEST: dict[str, Any] = {
    "paired_test": "",
    "t_statistic": "",
    "df": "",
    "paired_p_vs_baseline": "",
}


def _paired_test(values: np.ndarray, baseline: np.ndarray) -> dict[str, Any]:
    """Paired t-test against the baseline seeds, or blanks when it is undefined.

    Returns the test name, t statistic, degrees of freedom (seeds minus one), and
    two-sided p-value, so tables report the full test rather than a bare p.
    """
    if values.size < 2 or baseline.size != values.size:
        return dict(_NO_TEST)
    if float(np.std(values - baseline)) == 0.0:
        return dict(_NO_TEST)
    result = stats.ttest_rel(values, baseline)
    statistic, p_value = float(result.statistic), float(result.pvalue)
    if not (math.isfinite(p_value) and math.isfinite(statistic)):
        return dict(_NO_TEST)
    return {
        "paired_test": PAIRED_TEST_NAME,
        "t_statistic": statistic,
        "df": int(values.size - 1),
        "paired_p_vs_baseline": p_value,
    }


def _agreed_count(values: list[Any]) -> int | str:
    """The common integer across seeds (their rounded mean if they differ), else ''."""
    numbers = [v for v in values if isinstance(v, int) and not isinstance(v, bool)]
    if not numbers or len(numbers) != len(values):
        return ""
    return numbers[0] if len(set(numbers)) == 1 else int(round(sum(numbers) / len(numbers)))


def _protocol_fields(split: str, group: list[dict[str, Any]]) -> dict[str, Any]:
    """Columns that keep official and deduplicated test splits apart in a table.

    ``protocol`` is read from the split name (``<split>_dedup`` is the deduplicated
    copy of ``<split>``). The counts come from the provenance written by
    ``helix.eval.dedup``; results from before the protocol leave them blank.
    ``leaky`` is set on official rows only: True when the split shares sequences with
    train.
    """
    dedup = split.endswith(DEDUP_SUFFIX)
    provenance = [result.get("provenance") or {} for result in group]
    leak = _agreed_count([p.get("leakage_exact_duplicates") for p in provenance])
    return {
        "protocol": "dedup" if dedup else "official",
        "base_split": split[: -len(DEDUP_SUFFIX)] if dedup else split,
        "n_eval": _agreed_count([p.get("n_eval_after") for p in provenance]),
        "n_dropped_train_duplicates": _agreed_count(
            [p.get("n_dropped_train_duplicates") for p in provenance]
        ),
        "leakage_exact_duplicates": leak,
        "leaky": (leak > 0) if isinstance(leak, int) and not dedup else "",
    }


def summarize_results(
    results: list[dict[str, Any]],
    *,
    required_seeds: list[int],
    required_metrics: list[str] | None = None,
    baseline: str = "full",
) -> list[dict[str, Any]]:
    """Aggregate seeds with 95% t intervals and paired tests against a baseline."""
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        key = (
            result["workflow"],
            result["task"],
            result["split"],
            result["condition"],
        )
        grouped[key].append(result)

    expected = set(required_seeds)
    for key, group in grouped.items():
        observed_list = [int(result["seed"]) for result in group]
        observed = set(observed_list)
        if observed != expected or len(observed_list) != len(expected):
            raise ValueError(
                f"Required seeds missing or duplicated for {key}: "
                f"expected={sorted(expected)}, observed={sorted(observed_list)}"
            )

    rows: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items()):
        workflow, task, split, condition = key
        by_seed = {int(result["seed"]): result for result in group}
        metric_names = set.intersection(
            *[set(_flatten_numeric(result["metrics"])) for result in group]
        )
        if required_metrics:
            missing = set(required_metrics) - metric_names
            if missing:
                raise ValueError(f"Missing required metrics for {key}: {sorted(missing)}")
            metric_names = set(required_metrics)

        baseline_key = (workflow, task, split, baseline)
        baseline_group = grouped.get(baseline_key)
        baseline_by_seed = (
            {int(result["seed"]): result for result in baseline_group}
            if baseline_group
            else {}
        )
        for metric in sorted(metric_names):
            values = np.asarray(
                [_flatten_numeric(by_seed[seed]["metrics"])[metric] for seed in required_seeds],
                dtype=float,
            )
            sem = float(stats.sem(values)) if values.size > 1 else 0.0
            half_width = (
                float(stats.t.ppf(0.975, values.size - 1) * sem)
                if values.size > 1
                else 0.0
            )
            row: dict[str, Any] = {
                "workflow": workflow,
                "task": task,
                "split": split,
                **_protocol_fields(split, group),
                "condition": condition,
                "metric": metric,
                "n_seeds": int(values.size),
                "mean": float(values.mean()),
                "ci95_low": float(values.mean() - half_width),
                "ci95_high": float(values.mean() + half_width),
                "baseline": "",
                **_NO_TEST,
            }
            baseline_metrics = [
                _flatten_numeric(baseline_by_seed[seed]["metrics"])
                for seed in required_seeds
                if seed in baseline_by_seed
            ]
            if (
                condition != baseline
                and set(baseline_by_seed) == expected
                and all(metric in metrics for metrics in baseline_metrics)
            ):
                baseline_values = np.asarray(
                    [metrics[metric] for metrics in baseline_metrics],
                    dtype=float,
                )
                row["baseline"] = baseline
                row.update(_paired_test(values, baseline_values))
            rows.append(row)
    return rows


def write_summary_tables(rows: list[dict[str, Any]], out_dir: str | Path) -> None:
    """Write CSV and LaTeX only from validated canonical result rows."""
    if not rows:
        raise ValueError("No canonical result rows to write")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def tex(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.4g}"
        return str(value).replace("_", r"\_").replace("%", r"\%")

    lines = [
        r"\begin{tabular}{lllllllrrrrrlrrr}",
        r"\toprule",
        "Workflow & Task & Split & Protocol & Condition & Metric & Seeds & N eval & Dup. "
        r"& Mean & CI low & CI high & Baseline & $t$ & df & Paired p \\",
        r"\midrule",
    ]
    for row in rows:
        values: Sequence[Any] = [
            row["workflow"],
            row["task"],
            row["split"],
            f"{row['protocol']} (leaky)" if row["leaky"] is True else row["protocol"],
            row["condition"],
            row["metric"],
            row["n_seeds"],
            row["n_eval"],
            row["leakage_exact_duplicates"],
            row["mean"],
            row["ci95_low"],
            row["ci95_high"],
            row["baseline"],
            row["t_statistic"],
            row["df"],
            row["paired_p_vs_baseline"],
        ]
        lines.append(" & ".join(tex(value) for value in values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "metrics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
