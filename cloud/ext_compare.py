"""Per-task test MCC of every ext condition (mean over seeds), plus HELIX's frozen probe for reference.

usage: python -I compare.py RESULTS_DIR [split]   (split: test | test_dedup)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
split = sys.argv[2] if len(sys.argv) > 2 else "test"
ext_dirs = ["ext_b01", "ext_b02_v1", "ext_b03_v2", "ext_b04", "ext_b05", "ext_b07_v1"]
scores = defaultdict(lambda: defaultdict(list))  # task -> condition -> [mcc]
sources = defaultdict(set)
for d in ext_dirs:
    for path in (root / d).rglob("canonical/*.json"):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("split") != split or rec.get("workflow") != "ext_baseline":
            continue
        # Diagnostic refits without AMP share the grid's condition name: never mix them into the table.
        if str(rec.get("provenance", {}).get("run_id", "")).endswith("_fp32"):
            continue
        task = rec["task"].split("-ff977")[0].rstrip("-")
        scores[task][rec["condition"]].append(rec["metrics"]["mcc"])
        sources[(task, rec["condition"])].add(d)

# HELIX frozen probe (ablation runner, 300-step probe) of the same two checkpoints.
probe_runs = {"probe_full": "b01", "probe_novicreg": "b17"}
probe_name = {"probe_full": "t4_ablation-ablation-full-seed0", "probe_novicreg": "t4_ablation-ablation-no_vicreg-seed0"}
for cond, b in probe_runs.items():
    for path in (root / b).rglob("canonical/*.json"):
        if probe_name[cond] not in str(path):
            continue
        if "__benchmark_full_probe_" not in path.name:
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        # The ablation probe scored GUE / BEACON / Rfam on their validation split: reference only.
        allowed = {split, split.replace("test", "validation")}
        if rec.get("split") not in allowed:
            continue
        task = rec["task"].split("-ff977")[0].rstrip("-")
        scores[task][cond].append(rec["metrics"]["mcc"])

order = ["helix_t4_full", "helix_t4_novicreg_full", "probe_full", "probe_novicreg", "cnn", "caduceus_ps_full",
         "ldarnet_2m_full", "ntv2_50m_full", "dnabert2_full", "hyenadna_small_full", "rnafm_full", "rinalmo_micro_full"]
short = {"helix_t4_full": "HLX", "helix_t4_novicreg_full": "HLXnv", "probe_full": "prb", "probe_novicreg": "prbnv",
         "cnn": "CNN", "caduceus_ps_full": "Cad", "ldarnet_2m_full": "LDAR", "ntv2_50m_full": "NTv2",
         "dnabert2_full": "DB2", "hyenadna_small_full": "Hyena", "rnafm_full": "RNAFM", "rinalmo_micro_full": "RiNA"}
helix_tasks = sorted(t for t in scores if "helix_t4_full" in scores[t])
print(f"split={split}; tasks with HELIX fine-tuned: {len(helix_tasks)}")
print(f"{'task':48s} " + " ".join(f"{short[c]:>6s}" for c in order) + "  rank(HLX)")
wins = defaultdict(int)
mean = defaultdict(list)
for task in helix_tasks:
    row = scores[task]
    vals = {c: sum(v) / len(v) for c, v in row.items() if v}
    cells = " ".join(f"{vals[c]:6.3f}" if c in vals else f"{'-':>6s}" for c in order)
    externals = {c: v for c, v in vals.items() if c not in ("helix_t4_full", "helix_t4_novicreg_full", "probe_full", "probe_novicreg")}
    best_ext = max(externals.values()) if externals else float("nan")
    rank = 1 + sum(v > vals["helix_t4_full"] for v in externals.values())
    print(f"{task[:48]:48s} {cells}  {rank}/{len(externals) + 1}")
    for c in order:
        if c in vals:
            mean[c].append(vals[c])
    for c, v in externals.items():
        wins[c] += vals["helix_t4_full"] > v
n = len(helix_tasks)
print("\nmean over the tasks each condition has (n):")
for c in order:
    if mean[c]:
        print(f"  {short[c]:6s} {sum(mean[c]) / len(mean[c]):.3f} (n={len(mean[c])})")
print("\nHELIX(full, fine-tuned) beats X on k tasks:")
for c, k in sorted(wins.items(), key=lambda kv: -kv[1]):
    m = sum(1 for t in helix_tasks if c in scores[t])
    print(f"  {short.get(c, c):6s} {k}/{m}")
# paired mean difference on the shared tasks
for c in order[4:]:
    shared = [t for t in helix_tasks if c in scores[t]]
    if shared:
        diff = [sum(scores[t]["helix_t4_full"]) / len(scores[t]["helix_t4_full"])
                - sum(scores[t][c]) / len(scores[t][c]) for t in shared]
        print(f"  HLX - {short[c]:6s} mean diff {sum(diff) / len(diff):+.3f} over {len(shared)} tasks")
