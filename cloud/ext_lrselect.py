"""HELIX lr grid: per task, pick the lr with the best VALIDATION MCC (test never used to select).

usage: python -I lrselect.py RESULTS_DIR MODEL [REPORT_JSON ...] [--fp32grid]
  (MODEL: helix_t4_novicreg | helix_t4 | helix_g4_final | helix_g4_p2 | helix_final | helix_final_best)
  --fp32grid: select over the whole-grid fp32 run (ext_<model>_fp32grid, prereg main HELIX numbers) instead
  of the fp16 grid. The fp32 diagnostic refits of ext b10 v2 (run ext_<model>_fp32) are never used.
Grid points: the recipe lr 1e-4 (condition <model>_full, ext b07) and the --lr runs (<model>_full_lr<lr>, ext b08+).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

FP32GRID = "--fp32grid" in sys.argv[3:]
REPORTS = [a for a in sys.argv[3:] if a != "--fp32grid"]
root, model = Path(sys.argv[1]), sys.argv[2]
points = defaultdict(dict)  # task -> lr -> (val, test, best_step, steps, diverged)
for path in root.rglob(f"canonical/*__ext_{model}_full*_test_seed0.json"):
    rec = json.loads(path.read_text(encoding="utf-8"))
    # The fp32 diagnostic runs (ext b10 v2) reuse the fp16 grid point's condition name: never a grid point.
    run_id = str(rec.get("provenance", {}).get("run_id", ""))
    in_fp32grid = run_id.endswith("_fp32grid") or f"ext_{model}_fp32grid" in path.as_posix()
    if in_fp32grid != FP32GRID:
        continue
    if not in_fp32grid and (run_id.endswith("_fp32") or "_fp32" in path.as_posix()):
        continue
    cond = rec["condition"]
    if cond == f"{model}_full":
        lr = 1e-4
    elif cond.startswith(f"{model}_full_lr"):
        lr = float(cond.rsplit("_lr", 1)[1])
    else:
        continue
    sel = rec["provenance"]["selection"]
    task = rec["task"].split("-ff977")[0].rstrip("-")
    points[task][lr] = (sel["best_val_mcc"], rec["metrics"]["mcc"], sel["best_step"],
                        rec["provenance"]["matched_compute"]["steps_run"], sel.get("diverged_at_step"))
# Grid points that diverged before their first validation check (no usable weights): unusable, not missing.
for report in REPORTS:
    for jid, st in json.loads(Path(report).read_text(encoding="utf-8"))["jobs"].items():
        tail = " ".join(st.get("tail") or [])
        if st.get("state") == "failed" and jid.startswith(model + "__") and "diverged before any validation" in tail:
            if jid.endswith("__fp32g") != FP32GRID or (jid.endswith("__fp32") and not FP32GRID):
                continue
            task, lr = jid[len(model) + 2:].removesuffix("__fp32g").rsplit("__lr", 1)
            points[task.rstrip("-")][float(lr)] = (float("-inf"), float("nan"), 0, 0, "pre-check")
lrs = sorted({lr for p in points.values() for lr in p})
print(f"{model} ({'fp32 grid' if FP32GRID else 'fp16 grid'}): val MCC / test MCC per lr; * = selected on validation")
print(f"{'task':46s} " + "  ".join(f"{'lr=' + format(lr, 'g'):>15s}" for lr in lrs) + "   sel_test  base_test")
sel_tests, base_tests, picks = [], [], defaultdict(int)
complete = 0
for task in sorted(points):
    p = points[task]
    best = max(p, key=lambda lr: p[lr][0])
    cells = []
    for lr in lrs:
        if lr in p:
            v, t, bs, sr, dv = p[lr]
            mark = "*" if lr == best else " "
            cells.append("diverged@<250" if dv == "pre-check" else f"{v:.3f}/{t:.3f}{'d' if dv else ' '}{mark}")
        else:
            cells.append(f"{'-':>15s}")
    full = len(p) == len(lrs)
    complete += full
    print(f"{task[:46]:46s} " + "  ".join(f"{c:>15s}" for c in cells)
          + f"   {p[best][1]:.3f}    {p[1e-4][1] if 1e-4 in p else float('nan'):.3f}" + ("" if full else "  (grid incomplete)"))
    if full:
        sel_tests.append(p[best][1])
        base_tests.append(p[1e-4][1])
        picks[best] += 1
n = len(sel_tests)
print(f"\nfull grid on {complete}/{len(points)} tasks (d = diverged, best finite check kept)")
if n:
    print(f"mean test MCC over those {n}: selected {sum(sel_tests) / n:.3f}  vs lr=1e-4 {sum(base_tests) / n:.3f}  "
          f"(+{(sum(sel_tests) - sum(base_tests)) / n:.3f})")
    print("lr picked:", {format(k, "g"): v for k, v in sorted(picks.items())})
