"""Summarise downloaded ablation batch outputs: training end state and probe metrics per run."""
import glob
import json
import os
import sys
from collections import defaultdict

roots = sys.argv[1:]
runs = {}
for root in roots:
    for d in sorted(glob.glob(os.path.join(root, "results", "runs", "*"))):
        runs[os.path.basename(d).replace("t4_ablation-ablation-", "")] = d

print("== training end state")
for name, d in runs.items():
    rows = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl"), encoding="utf-8")]
    train = [r for r in rows if r.get("phase") == "train"]
    val = [r for r in rows if r.get("phase") == "val"]
    t = train[-1] if train else {}
    v = val[-1] if val else {}
    late = [r["time_step_s"] for r in train if "time_step_s" in r and r["step"] >= 1000]
    s_step = sum(late) / len(late) if late else float("nan")
    keys = [k for k in ("mlm", "nce", "supcon", "dom", "vicreg", "motif", "rc", "ratio", "total") if k in t]
    print(f"{name:32s} step {t.get('step')}  s/step(>=1000) {s_step:.2f}  "
          + " ".join(f"{k}={t[k]:.3f}" for k in keys)
          + f" | val mlm={v.get('mlm', float('nan')):.3f} acc={v.get('mlm_acc', float('nan')):.3f}"
          + f" cr={v.get('compression_ratio', float('nan')):.2f}")

print("\n== probe metrics (benchmark_full_probe; mcc / auroc; 'D' = dedup test)")
table = defaultdict(dict)
for name, d in runs.items():
    for f in glob.glob(os.path.join(d, "canonical", "*__benchmark_full_probe_*.json")):
        base = os.path.basename(f)[:-5]
        task = base.split("__benchmark_full_probe_")[0]
        split = base.split("__benchmark_full_probe_")[1]
        dedup = "_dedup_" in split
        m = json.load(open(f, encoding="utf-8"))["metrics"]
        table[(task, dedup)][name] = (m.get("mcc"), m.get("auroc"), m.get("efficiency", {}).get("compression_ratio"))
names = list(runs)
print(f"{'task':48s} " + " ".join(f"{n[:22]:>22s}" for n in names))
for (task, dedup) in sorted(table):
    cells = []
    for n in names:
        v = table[(task, dedup)].get(n)
        cells.append(f"{v[0]:.3f}/{v[1]:.3f}".rjust(22) if v and v[0] is not None and v[1] is not None else "-".rjust(22))
    print(f"{task + (' D' if dedup else ''):48s} " + " ".join(cells))

# mean over tasks with both metrics, non-dedup and dedup separately
for dedup in (False, True):
    print(f"\nmean mcc ({'dedup' if dedup else 'official'} test):", end="")
    for n in names:
        vals = [table[(t, dd)][n][0] for (t, dd) in table if dd == dedup and n in table[(t, dd)] and table[(t, dd)][n][0] is not None]
        print(f"  {n}={sum(vals)/len(vals):.3f} (n={len(vals)})" if vals else f"  {n}=-", end="")
    print()

print("\n== compression sweep (full-type runs; mean mcc over sweep tasks by knob)")
for name, d in runs.items():
    files = glob.glob(os.path.join(d, "canonical", "*__compression_sweep_probe_knob_*_seed*.json"))
    files = [f for f in files if "_dedup_" not in f]
    if not files:
        continue
    by = defaultdict(list)
    crs = defaultdict(list)
    for f in files:
        knob = os.path.basename(f).split("_knob_")[1].split("_")[0]
        m = json.load(open(f, encoding="utf-8"))["metrics"]
        if m.get("mcc") is not None:
            by[knob].append(m["mcc"])
        crs[knob].append(m.get("efficiency", {}).get("compression_ratio", float("nan")))
    print(name, " ".join(f"{k}: mcc {sum(v)/len(v):.3f} cr {sum(crs[k])/len(crs[k]):.1f}" for k, v in sorted(by.items())))
