#!/usr/bin/env python3
"""Generate ablation configs (via `helix ablation-configs`) and one Kaggle kernel folder per
batch of runs (2 runs per kernel version: one per T4).

    python cloud/make_ablation_runs.py --config t4_ablation --seeds 0 1 2 \
        --conditions full tok_single_base tok_fixed_chunk no_motif_conditioning dna_only_pretrain \
        --max-steps 12000 --ssm-backend mamba

`--plan priority` (the project plan; ignores --seeds/--conditions) orders 34 runs by priority:
  A  H1 core (full, tok_single_base, tok_fixed_chunk) x seeds 0,1,2
  B  seed 0 of no_motif_conditioning, no_rc_sym_router, pwm_random_init, dna_only_pretrain, rna_only_pretrain
  C  seed 0 of no_motif_routing, no_motif_context, no_motif_cross_attn, pwm_db_frozen, bimamba_only,
     transformer_only, no_nce, no_contrastive
  D  seeds 1,2 of the tier-B conditions
  E  seeds 0,1 of no_vicreg (added after tier C)
and writes batches/INDEX.md (batch -> runs -> estimated GPU-h). The registry has no "no residual"
condition (only no_local_skip, which is something else), so none is planned.

Each batch folder cloud/kaggle/helix-ablation-runner/batches/batch-NN/ gets
  helix_ablation_runner.py   the runner with RUNS embedded (Kaggle uploads only this file)
  runs.json                  [{run_id, config, ...}] (the same list, config YAMLs under configs/)
  configs/<run_id>.yaml
  kernel-metadata.json       first push (no self source)
Use `--enable-resume batches/batch-NN` before pushing the 2nd+ version of a batch: it adds the
kernel itself to kernel_sources so its checkpoints are attached and `train --resume` continues.
Nothing is pushed by this script.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# --plan priority: (tier, [(seed, condition)]) in priority order.
_TIER_B = ["no_motif_conditioning", "no_rc_sym_router", "pwm_random_init", "dna_only_pretrain", "rna_only_pretrain"]
PRIORITY_PLAN = [
    ("A: H1 core, 3 seeds", [(s, c) for s in (0, 1, 2) for c in ("full", "tok_single_base", "tok_fixed_chunk")]),
    ("B: novelty/motif/modality, seed 0", [(0, c) for c in _TIER_B]),
    ("C: single-seed ablations", [(0, c) for c in (
        "no_motif_routing", "no_motif_context", "no_motif_cross_attn", "pwm_db_frozen",
        "bimamba_only", "transformer_only", "no_nce", "no_contrastive")]),
    ("D: seeds 1,2 of tier B", [(s, c) for s in (1, 2) for c in _TIER_B]),
    # Added 2026-10-31 after tier C (no_contrastive +0.035, no_nce -0.026): VICReg alone, 2 seeds.
    ("E: VICReg check, seeds 0,1", [(s, "no_vicreg") for s in (0, 1)]),
]
# --plan v2_wave1: 12-run (6-batch) T4 screen of HELIX-v2 novelty & efficiency tweaks. Generate it with
# --batch-offset -1 so F0 is b00 and F1-F5 are b01-b05. F0 reruns two v1 conditions on the current code (RNA read
# in U since 2026-11-05, seeded init), so the v1 -> v2 table has no alphabet mismatch (b01-b17 read RNA in T).
V2_WAVE1_PLAN = [
    ("F0: v1 controls on the U-alphabet code", [(0, "full"), (0, "no_contrastive")]),
    ("F1: single-view SSL (SIGReg / JEPA)", [(0, "v2_sigreg"), (0, "v2_sigreg_jepa")]),
    ("F2: modality RC & hourglass refiner", [(0, "v2_modality_rc"), (0, "v2_hourglass")]),
    ("F3: motif FiLM & v2_full s0", [(0, "v2_motif_film"), (0, "v2_full")]),
    ("F4: v2_full + JEPA / attention-only", [(0, "v2_full_jepa"), (0, "v2_full_attn")]),
    ("F5: v2_full seeds 1,2", [(1, "v2_full"), (2, "v2_full")]),
]
# --plan v2_gate1: seeds 1-2 of the two open Gate 1 arms, one condition per kernel (generate with --batch-offset 5).
V2_GATE1_PLAN = [
    ("G1a: attention-only v2_full, seeds 1-2", [(1, "v2_full_attn"), (2, "v2_full_attn")]),
    ("G1b: v2_full + JEPA, seeds 1-2", [(1, "v2_full_jepa"), (2, "v2_full_jepa")]),
]
# --plan v2_gate1b: v2_full_attn without SIGReg, seeds 0-1 (generate with --batch-offset 7 -> b08).
V2_GATE1B_PLAN = [
    ("G1c: attention-only v2_full without SIGReg, seeds 0-1", [(0, "v2_full_attn_nosigreg"), (1, "v2_full_attn_nosigreg")]),
]
# --plan v2_gate1d: compute-matched JEPA vs attention-only (generate with --max-steps 11200 --batch-offset 8 -> b09,
# b10). 11,200 attention-only steps cost the T4 time of 6,000 JEPA steps (0.47 vs 0.88 s/step); JEPA s0 at 11,200
# steps shows whether its 6,000-step lead grows or shrinks with training length.
V2_GATE1D_PLAN = [
    ("G1d: attention-only at JEPA's compute, seeds 0-1", [(0, "v2_full_attn"), (1, "v2_full_attn")]),
    ("G1e: attention-only seed 2 + JEPA s0 at 11,200 steps", [(2, "v2_full_attn"), (0, "v2_full_jepa")]),
]
# --plan v2_wave2a: clean SIGReg-free, per-modality-ratio-controlled architecture, compression,
# JEPA, and matched H1 tokenization screen (4 batches -> b11..b14 with --batch-offset 10).
V2_WAVE2A_PLAN = [
    ("W2a-1: hybrid vs attn at cr=6 (no SIGReg, per-mod ratio)", [(0, "v2c_hybrid_cr6"), (0, "v2c_attn_cr6")]),
    ("W2a-2: hybrid vs attn at cr=4 (no SIGReg, per-mod ratio)", [(0, "v2c_hybrid_cr4"), (0, "v2c_attn_cr4")]),
    ("W2a-3: hybrid vs attn + JEPA at cr=4 (no SIGReg)", [(0, "v2c_hybrid_jepa_cr4"), (0, "v2c_attn_jepa_cr4")]),
    ("W2a-4: matched v2 H1 tokenization controls (fixed cr4, single-base)", [(0, "v2c_fixed_chunk_cr4"), (0, "v2c_single_base")]),
]
# --plan v2_wave2b_hybrid / v2_wave2b_attn: clean Leave-One-Out novelty ablation + seeds 1-2 of winner.
V2_WAVE2B_HYBRID_PLAN = [
    ("W2b-1: hybrid cr4 seeds 1,2", [(1, "v2c_hybrid_cr4"), (2, "v2c_hybrid_cr4")]),
    ("W2b-2: LOO modality RC & hourglass refiner", [(0, "v2c_hybrid_cr4_no_modality_rc"), (0, "v2c_hybrid_cr4_no_hourglass")]),
    ("W2b-3: LOO motif FiLM & v2 norms", [(0, "v2c_hybrid_cr4_no_motif_film"), (0, "v2c_hybrid_cr4_no_v2_norms")]),
    ("W2b-4: LOO per-modality ratio & hybrid JEPA seed1", [(0, "v2c_hybrid_cr4_no_per_mod_ratio"), (1, "v2c_hybrid_jepa_cr4")]),
]
V2_WAVE2B_ATTN_PLAN = [
    ("W2b-1: attn cr4 seeds 1,2", [(1, "v2c_attn_cr4"), (2, "v2c_attn_cr4")]),
    ("W2b-2: LOO modality RC & hourglass refiner", [(0, "v2c_attn_cr4_no_modality_rc"), (0, "v2c_attn_cr4_no_hourglass")]),
    ("W2b-3: LOO motif FiLM & v2 norms", [(0, "v2c_attn_cr4_no_motif_film"), (0, "v2c_attn_cr4_no_v2_norms")]),
    ("W2b-4: LOO per-modality ratio & attn fixed-chunk", [(0, "v2c_attn_cr4_no_per_mod_ratio"), (0, "v2c_attn_fixed_chunk_cr4")]),
]
V2_WAVE2D_PLAN = [
    ("W2d-1: hybrid JEPA seed 2 & hybrid cr=3", [(2, "v2c_hybrid_jepa_cr4"), (0, "v2c_hybrid_cr3")]),
]
PLANS = {
    "priority": PRIORITY_PLAN,
    "v2_wave1": V2_WAVE1_PLAN,
    "v2_gate1": V2_GATE1_PLAN,
    "v2_gate1b": V2_GATE1B_PLAN,
    "v2_gate1d": V2_GATE1D_PLAN,
    "v2_wave2a": V2_WAVE2A_PLAN,
    "v2_wave2b_hybrid": V2_WAVE2B_HYBRID_PLAN,
    "v2_wave2b_attn": V2_WAVE2B_ATTN_PLAN,
    "v2_wave2d": V2_WAVE2D_PLAN,
}
# Must match SWEEP_CONDITIONS in helix_ablation_runner.py.
SWEEP_CONDITIONS = {"full", "no_rc_sym_router"}
# Wall-clock estimates (assumptions, replace with probe numbers): the t4_ablation profile is sized to
# 5.5 h for its 15000 steps; per-run evaluation (the runner's EVAL_TASKS, 134 M tokens at the assumed
# 100 k tokens/s plus ~30 s per task start: 20 min for the first 14 tasks, +12 min for the 4 NT tasks) ~32 min,
# the 4-task compression sweep (5 thresholds) ~31 min more; kernel install/start-up ~6 min.
S_PER_STEP_DEFAULT = 5.5 * 3600 / 15000
EVAL_H = 0.53
SWEEP_H = 0.52
STARTUP_H = 0.1
RUNNER_DIR = ROOT / "cloud" / "kaggle" / "helix-ablation-runner"
TEMPLATE = RUNNER_DIR / "helix_ablation_runner.py"
RUNS_RE = re.compile(r"# ==== RUNS BEGIN ====.*?# ==== RUNS END ====", re.S)


def detect_username() -> str:
    out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "username:" in line:
            return line.split("username:")[1].strip()
    sys.exit("cannot detect the Kaggle username; pass --username")


def adjust(cfg_path: Path, max_steps: int | None, ssm_backend: str | None) -> dict:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if ssm_backend:
        cfg.setdefault("model", {}).setdefault("backbone", {})["ssm_backend"] = ssm_backend
    if max_steps:
        cfg.setdefault("train", {})["max_steps"] = max_steps
        cur = cfg.get("curriculum") or []
        if cur:  # keep early stages, stretch the last so the stages sum to max_steps
            head = sum(int(s["steps"]) for s in cur[:-1])
            if head >= max_steps:
                sys.exit(f"max_steps {max_steps} <= pre-final curriculum stages ({head})")
            cur[-1]["steps"] = max_steps - head
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


def run_h(run, s_per_step, by_cond=None):
    """(train_h, eval_h) estimate for one run; by_cond overrides s/step per condition."""
    sps = (by_cond or {}).get(run["condition"], s_per_step)
    return run["max_steps"] * sps / 3600, EVAL_H + (SWEEP_H if run["condition"] in SWEEP_CONDITIONS else 0)


def parse_pairs(items, cast, what):
    out = {}
    for item in items or []:
        key, sep, val = item.partition("=")
        if not sep:
            sys.exit(f"{what}: expected KEY=VALUE, got {item!r}")
        out[key] = cast(val)
    return out


def write_index(args, batches, plan_spec):
    tier_of = {}
    if plan_spec:
        for name, pairs in plan_spec:
            for sd, c in pairs:
                tier_of[(sd, c)] = name.split(":")[0]
    rows, total = [], 0.0
    for bi, runs in enumerate(batches, start=args.batch_offset + 1):
        # the two runs train on separate GPUs, each followed by its own evaluation
        gh = STARTUP_H + max(sum(run_h(r, args.s_per_step, args.sps_cond)) for r in runs)
        total += gh
        tiers = "".join(sorted({tier_of.get((r["seed"], r["condition"]), "-") for r in runs}))
        ids = "<br>".join(f"`{r['run_id']}`" + (" (+sweep)" if r["condition"] in SWEEP_CONDITIONS else "")
                          for r in runs)
        acct = args.assign.get(bi, args.user)
        rows.append(f"| {bi:02d} | `{acct}/{args.prefix}-b{bi:02d}` | {tiers} | {ids} | {runs[0]['max_steps']} "
                    f"| {gh:.1f} |")
    lines = [
        "# Ablation batches (generated by cloud/make_ablation_runs.py; do not edit)", "",
        f"{len(batches)} kernel versions, {sum(len(b) for b in batches)} runs, "
        f"**{total:.1f} estimated GPU-h** (T4x2 session billed once per wall-clock hour).", "",
        f"Estimate per batch = {STARTUP_H} h start-up + max over its runs of (train h + eval h); each run has its "
        f"own GPU. Train h = max_steps x s/step: {args.s_per_step:.3f} by default"
        + (", per condition " + ", ".join(f"{c} {s:.2f}" for c, s in args.sps_cond.items()) if args.sps_cond
           else "") + f" (--s-per-step, --s-per-step-cond). Eval h = {EVAL_H} h per run, +{SWEEP_H} h for the compression "
        "sweep (full, no_rc_sym_router). Both are guesses until the probe has run.", "",
        "| # | kernel | tier | runs | max_steps | est. GPU-h |", "|---|---|---|---|---|---|", *rows, "",
    ]
    if plan_spec:
        lines += ["Tiers: " + "; ".join(n for n, _ in plan_spec), ""]
    (args.out / "INDEX.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"INDEX.md: {len(batches)} batches, {total:.1f} est. GPU-h")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--enable-resume", metavar="BATCH_DIR", help="add the kernel itself to kernel_sources")
    ap.add_argument("--config", default="t4_ablation")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--conditions", nargs="+", default=None, help="default: every config-backed ablation")
    ap.add_argument("--max-steps", type=int, default=None, help="override train.max_steps (from probe_report.json)")
    ap.add_argument("--ssm-backend", choices=["auto", "mamba", "portable"], default=None,
                    help="write the backend explicitly into each config (checkpoints are backend-specific)")
    ap.add_argument("--plan", choices=list(PLANS), default=None,
                    help="priority: 34-run v1 plan; v2_wave1: 10-run (5-batch) HELIX-v2 screen")
    ap.add_argument("--s-per-step", type=float, default=S_PER_STEP_DEFAULT,
                    help="T4 seconds per step used for the GPU-h estimate in INDEX.md (probe_report.json)")
    ap.add_argument("--runs-per-kernel", type=int, default=2)
    ap.add_argument("--batch-offset", type=int, default=0, help="first batch number is offset+1")
    ap.add_argument("--out", type=Path, default=RUNNER_DIR / "batches")
    ap.add_argument("--username", default=None)
    ap.add_argument("--input-owner", default=None,
                    help="owner of helix-mamba-wheels, helix-corpus and helix-eval-data when they are shared "
                         "from another account (default: --username); helix-code stays under --username")
    ap.add_argument("--prefix", default="helix-abl")
    ap.add_argument("--assign", nargs="+", metavar="BATCH=USER", default=None,
                    help="run batch BATCH on account USER (its own helix-code and helix-mamba-wheels-cu13); "
                         "other batches use --username")
    ap.add_argument("--s-per-step-cond", nargs="+", metavar="COND=S", default=None,
                    help="per-condition T4 s/step for the INDEX.md estimate (measured or assumed)")
    args = ap.parse_args()
    user = args.username or detect_username()
    owner = args.input_owner or user
    args.user = user
    args.assign = parse_pairs(args.assign, str, "--assign")
    args.assign = {int(k): v for k, v in args.assign.items()}
    args.sps_cond = parse_pairs(args.s_per_step_cond, float, "--s-per-step-cond")

    if args.enable_resume:
        bdir = Path(args.enable_resume)
        meta_path = bdir / "kernel-metadata.json"
        meta = json.loads(meta_path.read_text())
        me = meta["id"]
        if me not in meta["kernel_sources"]:
            meta["kernel_sources"].append(me)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{me}: kernel_sources now {meta['kernel_sources']}")
        return

    args.out = args.out.resolve()
    tmp_gen = args.out / "_generated"
    tmp_gen.mkdir(parents=True, exist_ok=True)
    plan_spec = PLANS.get(args.plan) if args.plan else None
    plan_order = None
    if plan_spec:
        plan_order = [pair for _, pairs in plan_spec for pair in pairs]
        seeds = sorted({sd for sd, _ in plan_order})
        conds = list(dict.fromkeys(c for _, c in plan_order))
    else:
        seeds, conds = args.seeds, args.conditions
    cmd = [sys.executable, "-m", "helix.cli", "--base-dir", str(tmp_gen / "_base"), "ablation-configs",
           "--config", args.config, "--out", str(tmp_gen), "--seeds", *map(str, seeds)]
    if conds:
        cmd += ["--conditions", *conds]
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT / "helix_model")
    sweep = json.loads((tmp_gen / "sweep_manifest.json").read_text())

    entries = []
    for row in sweep["configs"]:
        cfg_path = Path(row["config"])
        if not cfg_path.is_absolute():
            cfg_path = (ROOT / "helix_model" / cfg_path) if (ROOT / "helix_model" / cfg_path).exists() else cfg_path
        cfg = adjust(cfg_path, args.max_steps, args.ssm_backend)
        entries.append({"run_id": row["run_id"], "condition": row["condition"], "seed": row["seed"],
                        "config": f"{row['run_id']}.yaml", "max_steps": cfg["train"]["max_steps"],
                        "config_yaml": cfg_path.read_text(encoding="utf-8")})
    if plan_order:
        by_key = {(e["seed"], e["condition"]): e for e in entries}
        missing = [k for k in plan_order if k not in by_key]
        if missing:
            sys.exit(f"plan entries without a generated config: {missing}")
        entries = [by_key[k] for k in plan_order]
    else:
        entries.sort(key=lambda e: (e["seed"], e["condition"]))  # seed 0 of every condition finishes first

    template = TEMPLATE.read_text(encoding="utf-8")
    batches = [entries[i:i + args.runs_per_kernel] for i in range(0, len(entries), args.runs_per_kernel)]
    print(f"\n{len(entries)} runs -> {len(batches)} kernel versions\n")
    pushes = []
    for bi, runs in enumerate(batches, start=args.batch_offset + 1):
        slug = f"{args.prefix}-b{bi:02d}"
        bdir = args.out / f"batch-{bi:02d}"
        (bdir / "configs").mkdir(parents=True, exist_ok=True)
        block = ("# ==== RUNS BEGIN ====\n"
                 f"KERNEL_SLUG = {slug!r}\n"
                 f"RUNS = json.loads({json.dumps(json.dumps(runs))})\n"
                 "# ==== RUNS END ====")
        (bdir / "helix_ablation_runner.py").write_text(RUNS_RE.sub(lambda m: block, template), encoding="utf-8",
                                                       newline="\n")
        for r in runs:
            (bdir / "configs" / r["config"]).write_text(r["config_yaml"], encoding="utf-8")
        (bdir / "runs.json").write_text(json.dumps(
            [{k: v for k, v in r.items() if k != "config_yaml"} for r in runs], indent=2) + "\n")
        acct = args.assign.get(bi, user)
        meta = {"id": f"{acct}/{slug}", "title": slug, "code_file": "helix_ablation_runner.py",
                "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
                "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
                # helix-mamba-wheels (+ cu13 sm_75 copy): cached mamba-ssm wheels for T4.
                "dataset_sources": [
                    f"{acct}/helix-code",
                    f"{owner}/helix-mamba-wheels",
                    f"{acct}/helix-mamba-wheels-cu13",
                ],
                "kernel_sources": [f"{owner}/helix-corpus", f"{owner}/helix-eval-data"],
                "competition_sources": [], "model_sources": []}
        (bdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        pushes.append(f'# as {acct}: kaggle kernels push -p "{bdir}" --accelerator NvidiaTeslaT4')
        print(f"{slug}: {[r['run_id'] for r in runs]}")
    write_index(args, batches, plan_spec)
    print("\n# push (first version of each batch):")
    print("\n".join(pushes))
    print("\n# to continue a paused batch: python cloud/make_ablation_runs.py --enable-resume <batch dir>, then push again")


if __name__ == "__main__":
    main()
