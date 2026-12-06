"""Condition-level analysis of downloaded ablation batches (cloud/results/bNN).

    python cloud/analyze_ablations.py cloud/results/b01 cloud/results/b02 ... [--out FILE.md]

Groups runs by condition (run id ``<profile>-ablation-<condition>-seed<N>``) and writes a
Markdown report: run inventory, condition means over seeds, paired per-task differences
against ``full`` (Wilcoxon signed-rank + bootstrap CI over tasks), per-task MCC and the
compression sweep. The metric is linear-probe MCC on each task's official test split
(validation for GUE, as run by the benchmark workflow); "dedup" rows use the
leakage-filtered test split.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

RUN_RE = re.compile(r"-ablation-(?P<cond>.+)-seed(?P<seed>\d+)$")
RNA_PREFIXES = ("beacon__", "rfam__")


def load_runs(roots: list[str]) -> list[dict]:
    runs = []
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, "results", "runs", "*"))):
            m = RUN_RE.search(os.path.basename(d))
            if not m:
                continue
            rows = [json.loads(line) for line in open(os.path.join(d, "metrics.jsonl"), encoding="utf-8")]
            train = [r for r in rows if r.get("phase") == "train"]
            val = [r for r in rows if r.get("phase") == "val"]
            late = [r["time_step_s"] for r in train if "time_step_s" in r and r["step"] >= 1000]
            probe = {}  # (task, dedup) -> metrics
            for f in glob.glob(os.path.join(d, "canonical", "*__benchmark_full_probe_*.json")):
                base = os.path.basename(f)[:-5]
                task, split = base.split("__benchmark_full_probe_")
                probe[(task, "_dedup_" in split)] = json.load(open(f, encoding="utf-8"))["metrics"]
            sweep = defaultdict(list)  # knob -> [(mcc, cr)]
            for f in glob.glob(os.path.join(d, "canonical", "*__compression_sweep_probe_knob_*.json")):
                if "_dedup_" in f:
                    continue
                knob = os.path.basename(f).split("_knob_")[1].split("_")[0]
                met = json.load(open(f, encoding="utf-8"))["metrics"]
                sweep[knob].append((met.get("mcc"), met.get("efficiency", {}).get("compression_ratio")))
            runs.append({
                "run": os.path.basename(d),
                "batch": os.path.basename(os.path.normpath(root)),
                "cond": m["cond"],
                "seed": int(m["seed"]),
                "step": max((r["step"] for r in rows if "step" in r), default=-1) + 1,
                "s_step": float(np.mean(late)) if late else float("nan"),
                "val_mlm": val[-1].get("mlm", float("nan")) if val else float("nan"),
                "val_acc": val[-1].get("mlm_acc", float("nan")) if val else float("nan"),
                "cr": val[-1].get("compression_ratio", float("nan")) if val else float("nan"),
                "probe": probe,
                "sweep": dict(sweep),
            })
    return runs


def run_mean(run: dict, metric: str, dedup: bool, tasks: list[str]) -> float:
    vals = [run["probe"][(t, dedup)].get(metric) for t in tasks if (t, dedup) in run["probe"]]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def fmt(mean: float, sd: float | None = None) -> str:
    if np.isnan(mean):
        return "-"
    return f"{mean:.3f}" if sd is None or np.isnan(sd) else f"{mean:.3f} ± {sd:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()

    runs = load_runs(args.roots)
    tasks = sorted({t for r in runs for (t, dd) in r["probe"] if not dd})
    rna = [t for t in tasks if t.startswith(RNA_PREFIXES)]
    dna = [t for t in tasks if t not in rna]
    by_cond: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_cond[r["cond"]].append(r)
    order = ["full"] + sorted(c for c in by_cond if c != "full")
    order = [c for c in order if c in by_cond]
    out: list[str] = []
    w = out.append

    w("# HELIX ablations: results so far\n")
    w(f"{len(runs)} runs from {', '.join(sorted({r['batch'] for r in runs}))}; {len(tasks)} probe tasks "
      f"({len(dna)} DNA, {len(rna)} RNA). Metric: linear-probe MCC (higher is better).\n")

    w("## Runs\n")
    w("| run | batch | steps | s/step (≥1000) | val MLM | val MLM acc | compression |")
    w("|---|---|---|---|---|---|---|")
    for c in order:
        for r in sorted(by_cond[c], key=lambda r: r["seed"]):
            w(f"| {c} s{r['seed']} | {r['batch']} | {r['step']} | {r['s_step']:.2f} | {r['val_mlm']:.3f} "
              f"| {r['val_acc']:.3f} | {r['cr']:.2f} |")

    w("\n## Condition means (mean ± SD over seeds of the per-run task mean)\n")
    w("| condition | seeds | MCC | MCC dedup | AUROC | DNA MCC | RNA MCC | s/step | cr DNA | cr RNA |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for c in order:
        rs = by_cond[c]

        def agg(metric, dedup, ts):
            v = np.array([run_mean(r, metric, dedup, ts) for r in rs])
            return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))

        def mean_cr(ts):
            vals = [
                r["probe"][(t, False)].get("efficiency", {}).get("compression_ratio")
                for r in rs
                for t in ts
                if (t, False) in r["probe"]
            ]
            vals = [v for v in vals if v is not None]
            return float(np.mean(vals)) if vals else float("nan")

        w(f"| {c} | {','.join(str(r['seed']) for r in sorted(rs, key=lambda r: r['seed']))} "
          f"| {fmt(*agg('mcc', False, tasks))} | {fmt(*agg('mcc', True, tasks))} "
          f"| {fmt(*agg('auroc', False, tasks))} | {fmt(*agg('mcc', False, dna))} "
          f"| {fmt(*agg('mcc', False, rna))} | {np.mean([r['s_step'] for r in rs]):.2f} "
          f"| {mean_cr(dna):.2f} | {mean_cr(rna):.2f} |")

    def seed_mean_task(c: str, t: str, dedup: bool = False) -> float:
        v = [r["probe"][(t, dedup)]["mcc"] for r in by_cond[c] if (t, dedup) in r["probe"]]
        return float(np.mean(v)) if v else float("nan")

    if "full" in by_cond:
        w("\n## Paired differences against full (per task, seed-mean MCC of condition minus full)\n")
        w("Wilcoxon signed-rank over tasks and a 95% bootstrap CI (10,000 resamples of tasks). "
          "With few seeds the task-level test ignores seed noise; read it as indicative.\n")
        w("| condition | mean Δ MCC | 95% CI | wins/ties/losses | Wilcoxon p | Δ DNA | Δ RNA |")
        w("|---|---|---|---|---|---|---|")
        rng = np.random.default_rng(0)
        for c in order[1:]:
            d = np.array([seed_mean_task(c, t) - seed_mean_task("full", t) for t in tasks])
            boot = rng.choice(d, size=(10000, len(d)), replace=True).mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            wins, losses = int((d > 1e-9).sum()), int((d < -1e-9).sum())
            p = wilcoxon(d).pvalue if np.any(np.abs(d) > 1e-9) else float("nan")
            dd = np.mean([seed_mean_task(c, t) - seed_mean_task("full", t) for t in dna])
            dr = np.mean([seed_mean_task(c, t) - seed_mean_task("full", t) for t in rna]) if rna else float("nan")
            w(f"| {c} | {d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {wins}/{len(d) - wins - losses}/{losses} "
              f"| {p:.3f} | {dd:+.3f} | {dr:+.3f} |")

    w("\n## Per-task MCC (seed mean)\n")
    w("| task | " + " | ".join(order) + " |")
    w("|---|" + "---|" * len(order))
    for t in tasks:
        cells = [seed_mean_task(c, t) for c in order]
        best = np.nanmax(cells)
        w(f"| {t} | " + " | ".join((f"**{v:.3f}**" if v == best else f"{v:.3f}") for v in cells) + " |")

    sweep_runs = [r for r in runs if r["sweep"]]
    if sweep_runs:
        w("\n## Compression sweep (router threshold knob at eval; mean over sweep tasks and runs)\n")
        knobs = sorted({k for r in sweep_runs for k in r["sweep"]})
        w("| run | " + " | ".join(f"knob {k}" for k in knobs) + " |")
        w("|---|" + "---|" * len(knobs))
        for r in sweep_runs:
            cells = []
            for k in knobs:
                v = r["sweep"].get(k, [])
                m = [a for a, _ in v if a is not None]
                crs = [b for _, b in v if b is not None]
                cells.append(f"{np.mean(m):.3f} (cr {np.mean(crs):.1f})" if m else "-")
            w(f"| {r['cond']} s{r['seed']} | " + " | ".join(cells) + " |")

    text = "\n".join(out) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    else:
        os.sys.stdout.reconfigure(encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
