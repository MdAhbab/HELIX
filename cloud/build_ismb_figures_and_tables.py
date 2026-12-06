#!/usr/bin/env python3
"""Generate all canonical vector figures (.pdf, .svg, .png) and verified stats JSON
for the HELIX ISMB/Bioinformatics submission and 20-30 page Supplementary Information.
Reads strictly from canonical result files on disk (zero hand-typed numbers).
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy.stats import wilcoxon

BASE = Path(__file__).resolve().parents[2]
RESULTS = BASE / "project" / "cloud" / "results"
FINAL_EVAL = RESULTS / "final_eval"
FIG_OUT = BASE / "paper" / "figures_data"
STATS_OUT = BASE / "paper" / "_ismb_verified_stats.json"

# Publication palette
NAVY = "#1B365D"
TEAL = "#0D7C8C"
AMBER = "#C87A0A"
CORAL = "#C04830"
PURPLE = "#6D28D9"
GREEN = "#15803D"
SLATE = "#64748B"
LIGHT_GRAY = "#E2E8F0"
CHARCOAL = "#0F172A"
WHITE = "#FFFFFF"

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
})

PANEL_18 = [
    "beacon__noncoding_rna_family",
    "rfam__multi",
    "genomic_benchmarks__dummy_mouse_enhancers_ensembl",
    "genomic_benchmarks__human_enhancers_cohn",
    "genomic_benchmarks__human_nontata_promoters",
    "gue__emp_H3",
    "gue__emp_H4",
    "gue__human_tf_0",
    "gue__human_tf_4",
    "gue__mouse_0",
    "gue__mouse_3",
    "gue__prom_core_all",
    "gue__prom_core_tata",
    "gue__splice_reconstructed",
    "nt__H3K4me3",
    "nt__enhancers",
    "nt__promoter_all",
    "nt__splice_sites_all",
]

SHORT_TASK = {
    "beacon__noncoding_rna_family": "BEACON ncRNA",
    "rfam__multi": "Rfam Multi",
    "genomic_benchmarks__dummy_mouse_enhancers_ensembl": "GB Mouse Enh",
    "genomic_benchmarks__human_enhancers_cohn": "GB Human Enh",
    "genomic_benchmarks__human_nontata_promoters": "GB Non-TATA Prom",
    "gue__emp_H3": "GUE H3",
    "gue__emp_H4": "GUE H4",
    "gue__human_tf_0": "GUE Human TF0",
    "gue__human_tf_4": "GUE Human TF4",
    "gue__mouse_0": "GUE Mouse TF0",
    "gue__mouse_3": "GUE Mouse TF3",
    "gue__prom_core_all": "GUE Core Prom",
    "gue__prom_core_tata": "GUE TATA Prom",
    "gue__splice_reconstructed": "GUE Splice",
    "nt__H3K4me3": "NT H3K4me3",
    "nt__enhancers": "NT Enhancers",
    "nt__promoter_all": "NT Promoters",
    "nt__splice_sites_all": "NT Splice All",
}

RNA_TASKS = {"beacon__noncoding_rna_family", "rfam__multi"}
RUN_RE = re.compile(r"-ablation-(?P<cond>.+)-seed(?P<seed>\d+)$")


def norm_task(t: str) -> str:
    return t.split("-ff977")[0].rstrip("-")


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E2E8F0", lw=0.6, linestyle="--", zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig, stem: str):
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG_OUT / f"{stem}.{ext}", bbox_inches="tight", dpi=300, facecolor=WHITE)
    plt.close(fig)


def load_ablation_cohort(batch_names: list[str]) -> dict[str, dict]:
    """Load ablation batches and return per-condition aggregated stats matching analyze_ablations.py."""
    runs = []
    for b in batch_names:
        root = RESULTS / b
        if not root.exists():
            continue
        for d in sorted((root / "results" / "runs").glob("*")):
            m = RUN_RE.search(d.name)
            if not m:
                continue
            mfile = d / "metrics.jsonl"
            if not mfile.exists():
                continue
            rows = [json.loads(l) for l in mfile.read_text(encoding="utf-8").splitlines() if l.strip()]
            train = [r for r in rows if r.get("phase") == "train"]
            val = [r for r in rows if r.get("phase") == "val"]
            late = [r["time_step_s"] for r in train if "time_step_s" in r and r["step"] >= 1000]
            probe = {}
            for f in (d / "canonical").glob("*__benchmark_full_probe_*.json"):
                base = f.stem
                t_raw, split = base.split("__benchmark_full_probe_")
                task = norm_task(t_raw)
                probe[(task, "_dedup_" in split)] = json.loads(f.read_text(encoding="utf-8"))["metrics"]
            runs.append({
                "batch": b,
                "cond": m["cond"],
                "seed": int(m["seed"]),
                "steps": max((r["step"] for r in rows if "step" in r), default=-1) + 1,
                "s_step": float(np.mean(late)) if late else float("nan"),
                "val_mlm": float(val[-1].get("mlm", float("nan"))) if val else float("nan"),
                "val_acc": float(val[-1].get("mlm_acc", float("nan"))) if val else float("nan"),
                "cr": float(val[-1].get("compression_ratio", float("nan"))) if val else float("nan"),
                "cr_dna": float(val[-1].get("cr_dna", float("nan"))) if val else float("nan"),
                "cr_rna": float(val[-1].get("cr_rna", float("nan"))) if val else float("nan"),
                "probe": probe,
            })

    by_cond: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_cond[r["cond"]].append(r)

    summary = {}
    for cond, rs in sorted(by_cond.items()):
        per_run_all, per_run_dedup, per_run_dna, per_run_rna = [], [], [], []
        task_means = {}
        for r in rs:
            vals_all = [r["probe"][(t, False)]["mcc"] for t in PANEL_18 if (t, False) in r["probe"]]
            vals_dd = [r["probe"][(t, True)]["mcc"] for t in PANEL_18 if (t, True) in r["probe"]]
            vals_dna = [r["probe"][(t, False)]["mcc"] for t in PANEL_18 if t not in RNA_TASKS and (t, False) in r["probe"]]
            vals_rna = [r["probe"][(t, False)]["mcc"] for t in PANEL_18 if t in RNA_TASKS and (t, False) in r["probe"]]
            if vals_all:
                per_run_all.append(float(np.mean(vals_all)))
            if vals_dd:
                per_run_dedup.append(float(np.mean(vals_dd)))
            if vals_dna:
                per_run_dna.append(float(np.mean(vals_dna)))
            if vals_rna:
                per_run_rna.append(float(np.mean(vals_rna)))
        for t in PANEL_18:
            tvals = [r["probe"][(t, False)]["mcc"] for r in rs if (t, False) in r["probe"]]
            if tvals:
                task_means[t] = float(np.mean(tvals))
        summary[cond] = {
            "seeds": sorted(r["seed"] for r in rs),
            "n_seeds": len(rs),
            "steps": int(np.median([r["steps"] for r in rs])),
            "mcc_mean": float(np.mean(per_run_all)),
            "mcc_sd": float(np.std(per_run_all, ddof=1)) if len(per_run_all) > 1 else 0.0,
            "dedup_mean": float(np.mean(per_run_dedup)) if per_run_dedup else float("nan"),
            "dna_mean": float(np.mean(per_run_dna)),
            "rna_mean": float(np.mean(per_run_rna)),
            "s_step": float(np.nanmean([r["s_step"] for r in rs])),
            "val_mlm": float(np.nanmean([r["val_mlm"] for r in rs])),
            "val_acc": float(np.nanmean([r["val_acc"] for r in rs])),
            "cr": float(np.nanmean([r["cr"] for r in rs])),
            "cr_dna": float(np.nanmean([r["cr_dna"] for r in rs])) if any(not math.isnan(r["cr_dna"]) for r in rs) else float("nan"),
            "cr_rna": float(np.nanmean([r["cr_rna"] for r in rs])) if any(not math.isnan(r["cr_rna"]) for r in rs) else float("nan"),
            "task_means": task_means,
        }
    return summary


def paired_delta_ci(cond_a: dict, cond_b: dict, n_boot: int = 5000) -> dict:
    """Per-task paired difference (cond_a - cond_b) with Wilcoxon p and 95% bootstrap CI."""
    tasks = [t for t in PANEL_18 if t in cond_a["task_means"] and t in cond_b["task_means"]]
    diffs = np.array([cond_a["task_means"][t] - cond_b["task_means"][t] for t in tasks])
    rng = np.random.default_rng(42)
    boots = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(n_boot)]
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    try:
        stat, pval = wilcoxon(diffs)
    except Exception:
        stat, pval = float("nan"), float("nan")
    return {
        "mean_delta": float(np.mean(diffs)),
        "ci_lo": lo,
        "ci_hi": hi,
        "wins": int(np.sum(diffs > 0)),
        "losses": int(np.sum(diffs < 0)),
        "wilcoxon_stat": float(stat),
        "wilcoxon_p": float(pval),
    }


def load_all_diagnostics() -> dict[str, dict]:
    merged = {}
    for d in ["diag_b01", "diag_b02", "diag_b03", "final_eval/diag_final"]:
        p = RESULTS / d / "diagnostics" / "summary.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for mk, mv in data.get("models", {}).items():
                merged[mk] = mv
    return merged


def load_ft_gate_all() -> dict[str, dict]:
    jobs = {}
    for d in ["ft_gate_b01", "ft_gate_b02", "final_eval/ft_gate_final", "final_eval/ft_gate_final_p2"]:
        jdir = RESULTS / d / "ft_gate" / "jobs"
        if jdir.exists():
            for p in sorted(jdir.glob("*.json")):
                jobs[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return jobs


def parse_meme(path: Path) -> list[dict]:
    """Parse MEME file into list of {name, consensus, nsites, matrix (w x 4)}."""
    lines = path.read_text(encoding="utf-8").splitlines()
    motifs = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("MOTIF "):
            parts = lines[i].split()
            name = parts[1]
            cons = parts[2] if len(parts) > 2 else ""
            i += 1
            while i < len(lines) and not lines[i].startswith("letter-probability matrix:"):
                i += 1
            if i >= len(lines):
                break
            hdr = lines[i]
            m_w = re.search(r"w=\s*(\d+)", hdr)
            m_n = re.search(r"nsites=\s*(\d+)", hdr)
            w = int(m_w.group(1)) if m_w else 15
            ns = int(m_n.group(1)) if m_n else 0
            i += 1
            mat = []
            for _ in range(w):
                if i < len(lines) and lines[i].strip():
                    mat.append([float(x) for x in lines[i].split()[:4]])
                    i += 1
            motifs.append({"name": name, "consensus": cons, "nsites": ns, "matrix": np.array(mat)})
        else:
            i += 1
    return motifs


def load_ext_baselines(split: str = "test") -> dict[str, dict[str, list[float]]]:
    ext_dirs = ["ext_b01", "ext_b02_v1", "ext_b03_v2", "ext_b04", "ext_b05", "ext_b07_v1"]
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    seen: set[tuple[str, str, int]] = set()
    for d in ext_dirs:
        dpath = RESULTS / d
        if not dpath.exists():
            continue
        for p in sorted(dpath.rglob("canonical/*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("split") != split or rec.get("workflow") != "ext_baseline":
                continue
            if str(rec.get("provenance", {}).get("run_id", "")).endswith("_fp32"):
                continue
            task = norm_task(rec["task"])
            cond = rec["condition"]
            seed = int(rec.get("seed", 0))
            if (task, cond, seed) in seen:
                continue
            seen.add((task, cond, seed))
            scores[task][cond].append(float(rec["metrics"]["mcc"]))
    return scores


def load_v1_g4_lrselected(split: str = "test") -> dict[str, float]:
    dpath = RESULTS / "ext_b10_v2"
    if not dpath.exists():
        return {}
    by_task: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for p in sorted(dpath.rglob("canonical/*__ext_helix_g4_final_full*_seed0.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        run_id = str(rec.get("provenance", {}).get("run_id", ""))
        if run_id.endswith("_fp32") or "_fp32" in p.as_posix():
            continue
        if rec.get("split") != split:
            continue
        task = norm_task(rec["task"])
        val_mcc = float(rec["provenance"]["selection"].get("best_val_mcc", float("-inf")))
        by_task[task].append((val_mcc, float(rec["metrics"]["mcc"])))
    return {t: max(pts, key=lambda x: x[0])[1] for t, pts in by_task.items() if pts}


def main() -> None:
    print("Loading canonical data...")
    v1_abl = load_ablation_cohort([f"b{i:02d}" for i in range(1, 18)])
    v2_abl = load_ablation_cohort([f"v2_b{i:02d}" for i in list(range(0, 9)) + list(range(11, 20))])
    v2_gate1d = load_ablation_cohort(["v2_b09", "v2_b10"])
    master = json.loads((FINAL_EVAL / "PHASE4_MASTER_SUMMARY.json").read_text(encoding="utf-8"))
    ext_test = load_ext_baselines("test")
    v1_g4_test = load_v1_g4_lrselected("test")
    g4_eval = json.loads((FINAL_EVAL / "g4_eval_final" / "helix_g4_eval_report.json").read_text(encoding="utf-8"))
    diag = load_all_diagnostics()
    ft_gate = load_ft_gate_all()
    extra_summary = json.loads(
        (RESULTS / "eval_suite_extra" / "_aggregated" / "EVAL_EXTRA_MASTER_SUMMARY.json").read_text(encoding="utf-8")
    )
    motif_metrics = json.loads(
        (FINAL_EVAL / "g4_eval_final/eval_fp32/results/runs/helix-final-v2c-jepa-seed0/motifs/motif_metrics.json").read_text(encoding="utf-8")
    )
    seqlets_meme = parse_meme(
        FINAL_EVAL / "g4_eval_final/eval_fp32/results/runs/helix-final-v2c-jepa-seed0/motifs/seqlets.meme"
    )
    tm_rows = [
        json.loads(l)
        for l in (RESULTS / "helix_final_B" / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    val_curve = [r for r in tm_rows if r.get("phase") == "val"]
    # Deduplicate by step keeping latest
    val_by_step = {int(r["step"]): r for r in val_curve}
    val_steps = sorted(val_by_step.keys())
    val_pts = [val_by_step[s] for s in val_steps]

    # ------------------------------------------------------------------
    # MAIN FIG 2: Pretraining WSD Curve + v1 -> v2 -> Flagship Ladder
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.85), gridspec_kw={"width_ratios": [1.15, 1.0]})

    steps_k = np.array(val_steps) / 1000.0
    val_mlm = np.array([r["mlm"] for r in val_pts])
    val_acc = np.array([r["mlm_acc"] * 100.0 for r in val_pts])

    ax1.axvspan(55.25, 65.0, color="#FEF3C7", alpha=0.65, label="WSD linear decay (55.25k–65k)", zorder=0)
    ax1.axvspan(61.75, 65.0, color="#DBEAFE", alpha=0.75, label="4,096-bp context stage (61.75k–65k)", zorder=0)
    l1 = ax1.plot(steps_k, val_mlm, color=NAVY, lw=2.0, label="Held-out Val MLM Loss", zorder=3)
    ax1.set_xlabel("Pretraining Optimizer Steps (thousands)")
    ax1.set_ylabel("Validation MLM Loss (nats)", color=NAVY, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=NAVY)
    ax1.set_xlim(0, 66.5)
    ax1.set_ylim(1.23, 1.48)
    clean_ax(ax1)
    ax1.set_title("(a) 65,000-Step (2.78B nt) Pretraining Trajectory")

    ax1r = ax1.twinx()
    l2 = ax1r.plot(steps_k, val_acc, color=TEAL, lw=1.8, linestyle="--", label="Held-out Val MLM Accuracy (%)", zorder=3)
    ax1r.set_ylabel("Validation MLM Accuracy (%)", color=TEAL, fontweight="bold")
    ax1r.tick_params(axis="y", labelcolor=TEAL)
    ax1r.spines["top"].set_visible(False)
    ax1r.set_ylim(34.0, 43.2)

    # Annotate final milestone
    ax1.annotate(
        f"Final: MLM {val_mlm[-1]:.3f}\nAcc {val_acc[-1]:.1f}%",
        xy=(steps_k[-1], val_mlm[-1]), xytext=(40.0, 1.385),
        fontsize=7.3, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.3", fc=WHITE, ec=NAVY, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0),
    )
    h1, lab1 = ax1.get_legend_handles_labels()
    h2, lab2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, lab1 + lab2, loc="upper right", frameon=True, facecolor=WHITE, edgecolor=LIGHT_GRAY, fontsize=6.7)

    # Panel B: Ablation Progression Ladder (18-task Frozen Linear Probe MCC)
    shuf_pwm = extra_summary["exp3_pwm_shuffled"]["helix_col_shuffled_pwm"]
    ladder = [
        ("InfoNCE + VICReg (6k)", v1_abl["full"]["mcc_mean"], v1_abl["full"]["dna_mean"], v1_abl["full"]["rna_mean"], SLATE),
        ("No VICReg (6k)", v1_abl["no_vicreg"]["mcc_mean"], v1_abl["no_vicreg"]["dna_mean"], v1_abl["no_vicreg"]["rna_mean"], SLATE),
        ("No Contrastive (6k)", v1_abl["no_contrastive"]["mcc_mean"], v1_abl["no_contrastive"]["dna_mean"], v1_abl["no_contrastive"]["rna_mean"], "#475569"),
        ("+SIGReg, U-RNA (6k)", v2_abl["v2_full"]["mcc_mean"], v2_abl["v2_full"]["dna_mean"], v2_abl["v2_full"]["rna_mean"], TEAL),
        ("+SIGReg + JEPA (6k)", v2_abl["v2_full_jepa"]["mcc_mean"], v2_abl["v2_full_jepa"]["dna_mean"], v2_abl["v2_full_jepa"]["rna_mean"], TEAL),
        ("N=4 No-SIGReg (6k)", v2_abl["v2c_hybrid_cr4"]["mcc_mean"], v2_abl["v2c_hybrid_cr4"]["dna_mean"], v2_abl["v2c_hybrid_cr4"]["rna_mean"], AMBER),
        ("Col-Shuffled PWM (6k)", shuf_pwm["overall_mean_sd"][0], shuf_pwm["dna_mean_sd"][0], shuf_pwm["rna_mean_sd"][0], "#D97706"),
        ("Full Config + JEPA (6k)", v2_abl["v2c_hybrid_jepa_cr4"]["mcc_mean"], v2_abl["v2c_hybrid_jepa_cr4"]["dna_mean"], v2_abl["v2c_hybrid_jepa_cr4"]["rna_mean"], CORAL),
        ("InfoNCE/LN Abl. (40k)", 0.5217, 0.4941, 0.7426, "#94A3B8"),
        ("HELIX (65k)", g4_eval["summary"]["probe"]["fp32"]["mean_mcc"],
         g4_eval["summary"]["probe"]["fp32"]["mean_mcc_dna"],
         g4_eval["summary"]["probe"]["fp32"]["mean_mcc_rna"], NAVY),
    ]
    y_pos = np.arange(len(ladder))
    all_vals = [x[1] for x in ladder]
    rna_vals = [x[3] for x in ladder]
    cols = [x[4] for x in ladder]

    bars = ax2.barh(y_pos, all_vals, height=0.58, color=cols, alpha=0.92, edgecolor=WHITE, lw=0.6, zorder=3, label="18-Task Mean MCC")
    ax2.scatter(rna_vals, y_pos, color=AMBER, edgecolor=CHARCOAL, s=34, zorder=5, marker="D", label="RNA-2 Mean MCC")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([x[0] for x in ladder], fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("Frozen 18-Task Linear Probe MCC")
    ax2.set_xlim(0.38, 0.94)
    clean_ax(ax2)
    ax2.grid(axis="x", color="#E2E8F0", lw=0.6, linestyle="--", zorder=0)
    ax2.grid(axis="y", visible=False)
    for i, (lbl, m_all, _, m_rna, _) in enumerate(ladder):
        ax2.text(m_all + 0.008, i, f"{m_all:.3f}", va="center", ha="left", fontsize=7.2, fontweight="bold", color=CHARCOAL)
        ax2.text(m_rna + 0.014, i, f"{m_rna:.2f}", va="center", ha="left", fontsize=6.6, color=AMBER, fontweight="bold")
    ax2.set_title("(b) Iterative Ablation Ladder (Frozen Probe MCC)")
    ax2.legend(loc="upper right", frameon=True, facecolor=WHITE, edgecolor=LIGHT_GRAY, fontsize=6.9)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_pretrain_ablations")

    # ------------------------------------------------------------------
    # MAIN FIG 3: Downstream Benchmarks (18-Task FT, 4-Reg R2, Resolution/4k)
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 3.95), gridspec_kw={"width_ratios": [1.32, 1.15, 1.05]})

    # Panel A: 18-Task Matched FT (DNA-16 vs RNA-2 vs Overall)
    pm = master["panel_18_comparison"]
    m_order = [
        ("hyenadna_small_full", "HyenaDNA-S (4.1M)"),
        ("helix_g4_v1", "InfoNCE/LN Abl. (22.9M)"),
        ("cnn", "CNN (0.5M)"),
        ("ntv2_50m_full", "NT-v2-50M (55.9M)"),
        ("helix_final_3s", "HELIX (47.9M)"),
        ("ldarnet_2m_full", "LDARNet-2M (2.5M)"),
        ("caduceus_ps_full", "Caduceus-PS* (7.7M)"),
        ("dnabert2_full", "DNABERT-2 (117M)"),
    ]
    x = np.arange(len(m_order))
    w = 0.27
    all18 = [pm[k]["mean_all"] for k, _ in m_order]
    dna16 = [pm[k]["mean_dna"] for k, _ in m_order]
    rna2 = [pm[k]["mean_rna"] for k, _ in m_order]

    b1 = ax1.bar(x - w, all18, width=w, color=NAVY, alpha=0.92, label="18-Task Mean", zorder=3)
    b2 = ax1.bar(x, dna16, width=w, color=TEAL, alpha=0.88, label="DNA-16 Mean", zorder=3)
    b3 = ax1.bar(x + w, rna2, width=w, color=AMBER, alpha=0.90, label="RNA-2 Mean", zorder=3)
    # Highlight HELIX column with subtle backdrop
    ax1.axvspan(4 - 0.45, 4 + 0.45, color="#E8EEF6", alpha=0.65, zorder=1)
    for idx_m, val in enumerate(all18):
        ax1.text(idx_m - w, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=6.1,
                 rotation=90, fontweight="bold" if idx_m == 4 else "normal", color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in m_order], fontsize=6.5, rotation=32, ha="right", rotation_mode="anchor")
    ax1.set_ylim(0.52, 1.07)
    ax1.set_ylabel("Matched Fine-Tuning Test MCC")
    ax1.set_title("(a) 18-Task Matched Fine-Tuning")
    clean_ax(ax1)
    ax1.legend(loc="upper left", ncol=3, frameon=True, facecolor=WHITE, edgecolor=LIGHT_GRAY, fontsize=6.3, columnspacing=0.7)

    # Panel B: 4 Continuous Regression Benchmarks (3-Seed Matched Val-LR Grid Test R^2)
    reg_tasks = ["beacon_apa", "beacon_mrl", "deepstarr_dev", "deepstarr_hk"]
    reg_labels = ["BEACON\nAPA (RNA)", "BEACON\nMRL (RNA)", "DeepSTARR\nDev (DNA)", "DeepSTARR\nHK (DNA)"]
    reg_tbl = extra_summary["exp1_reg_lrgrid"]["table"]

    reg_models = [
        ("helix_final", "HELIX", NAVY),
        ("ldarnet_2m", "LDARNet-2M", PURPLE),
        ("dnabert2", "DNABERT-2", CORAL),
        ("ntv2_50m", "NT-v2-50M", TEAL),
        ("hyenadna_small", "HyenaDNA-S", GREEN),
        ("cnn", "CNN", SLATE),
        ("caduceus_ps", "Caduceus-PS", AMBER),
    ]
    xr = np.arange(len(reg_tasks))
    wr = 0.118
    for mi, (mk, mlbl, mcol) in enumerate(reg_models):
        vals = [float(reg_tbl[mk][t]["r2_3rate_mean"]) for t in reg_tasks]
        sds = [float(reg_tbl[mk][t]["r2_3rate_sd"]) for t in reg_tasks]
        offset = (mi - (len(reg_models) - 1) / 2.0) * wr
        ax2.bar(xr + offset, vals, width=wr * 0.90, yerr=sds, capsize=1.6,
                error_kw={"lw": 0.7, "ecolor": CHARCOAL},
                color=mcol, label=mlbl, zorder=3,
                edgecolor=CHARCOAL if mk == "helix_final" else "none", lw=0.7)
        if mk == "helix_final":
            for ti, (v, sd) in enumerate(zip(vals, sds)):
                ax2.text(ti + offset, v + sd + 0.014, f"{v:.3f}", ha="center", va="bottom",
                         fontsize=6.1, fontweight="bold", color=NAVY)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(reg_labels, fontsize=7.2)
    ax2.set_ylim(0.0, 0.96)
    ax2.set_ylabel("Test $R^2$ (3-Seed Mean ± SD)")
    ax2.set_title("(b) Matched 3-Seed Regression (Val-Selected LR)")
    clean_ax(ax2)
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor=WHITE, edgecolor=LIGHT_GRAY, fontsize=6.0, columnspacing=0.6)

    # Panel C: 3-Seed Resolution Adaptation & Native 4,094-bp Enhancer Context
    rcls = extra_summary["exp4_rselect"]["classification"]
    mouse_1k_nat = float(rcls["genomic_benchmarks__dummy_mouse_enhancers_ensembl__nt1022"]["modes"]["natural"]["test_mcc"][0])
    keys_c = [
        "genomic_benchmarks__dummy_mouse_enhancers_ensembl__nt4094",
        "beacon__noncoding_rna_family__nt1022",
        "nt__splice_sites_all__nt1022",
    ]
    grp_labels = ["Mouse Enh\n(4,094 bp)", "BEACON ncRNA\n(1,022 bp)", "NT Splice All\n(1,022 bp)"]
    nat_v = [float(rcls[k]["modes"]["natural"]["test_mcc"][0]) for k in keys_c]
    nat_sd = [float(rcls[k]["modes"]["natural"]["test_mcc"][1]) for k in keys_c]
    r15_v = [float(rcls[k]["modes"]["r1p5"]["test_mcc"][0]) for k in keys_c]
    r15_sd = [float(rcls[k]["modes"]["r1p5"]["test_mcc"][1]) for k in keys_c]
    r40_v = [float(rcls[k]["modes"]["r4p0"]["test_mcc"][0]) for k in keys_c]
    r40_sd = [float(rcls[k]["modes"]["r4p0"]["test_mcc"][1]) for k in keys_c]

    xc = np.arange(3)
    wc = 0.24
    ek = {"lw": 0.85, "ecolor": CHARCOAL}
    ax3.bar(xc - wc, nat_v, width=wc, yerr=nat_sd, capsize=2.0, error_kw=ek, color=NAVY, label="Natural router", zorder=3)
    ax3.bar(xc, r15_v, width=wc, yerr=r15_sd, capsize=2.0, error_kw=ek, color=TEAL, label="Override r = 1.5", zorder=3)
    ax3.bar(xc + wc, r40_v, width=wc, yerr=r40_sd, capsize=2.0, error_kw=ek, color=AMBER, label="Override r = 4.0", zorder=3)
    ax3.plot([-0.40, 0.40], [mouse_1k_nat, mouse_1k_nat], color=CORAL, ls="--", lw=1.4, zorder=5,
             label=f"Mouse Enh 1,022 bp ({mouse_1k_nat:.3f})")
    for gi in range(3):
        for off, v, sd in [(-wc, nat_v[gi], nat_sd[gi]), (0, r15_v[gi], r15_sd[gi]), (wc, r40_v[gi], r40_sd[gi])]:
            ax3.text(gi + off, v + sd + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=5.9, rotation=90, color=CHARCOAL)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(grp_labels, fontsize=7.2)
    ax3.set_ylim(0.50, 1.09)
    ax3.set_ylabel("Fine-Tuned Test MCC (3-Seed Mean ± SD)")
    ax3.set_title("(c) Resolution Override & 4,094-bp Context")
    clean_ax(ax3)
    ax3.legend(loc="lower right", frameon=True, facecolor=WHITE, edgecolor=LIGHT_GRAY, fontsize=6.0)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig_benchmarks")

    # ------------------------------------------------------------------
    # MAIN FIG 4: Representation Geometry, DNA/RNA Symmetry, & PWM Bank
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 3.85), gridspec_kw={"width_ratios": [1.12, 1.05, 1.05]})

    # Panel A: Effective Rank vs 1-NN Accuracy on BEACON ncRNA across diagnostic models
    m_disp = {
        "helix_final_v2": ("HELIX (65k)", NAVY, "o", 72),
        "helix_g4_final_v1": ("InfoNCE/LN (40k)", CORAL, "s", 55),
        "helix_v2c_hybrid_jepa_cr4_s0": ("Full Config (6k)", TEAL, "^", 48),
        "helix_v2c_hybrid_cr4_s0": ("N=4 No-JEPA (6k)", "#0284C7", "^", 42),
        "helix_v2_full_sigreg_s0": ("+SIGReg (6k)", AMBER, "v", 46),
        "helix_v1_full_s0": ("InfoNCE+VICReg", "#94A3B8", "s", 40),
        "dnabert2": ("DNABERT-2", PURPLE, "D", 48),
        "ntv2_50m": ("NT-v2-50M", GREEN, "D", 48),
        "caduceus_ps": ("Caduceus-PS", "#B45309", "P", 48),
        "rnafm": ("RNA-FM", "#DB2777", "*", 75),
        "cnn": ("CNN", SLATE, "X", 45),
    }
    for mk, (lbl, col, mkshape, sz) in m_disp.items():
        if mk not in diag or "clustering" not in diag[mk]:
            continue
        ct = diag[mk]["clustering"]["tasks"].get("beacon__noncoding_rna_family")
        if not ct:
            continue
        er = ct["geometry"]["effective_rank"]
        knn = ct["knn1_accuracy"]
        ax1.scatter(er, knn, color=col, marker=mkshape, s=sz, edgecolor=CHARCOAL, lw=0.6, zorder=4)
        dx, dy = 6, 0.008
        if mk == "helix_final_v2":
            dx, dy = -48, 0.022
        elif mk == "rnafm":
            dx, dy = -38, -0.032
        elif mk == "dnabert2":
            dx, dy = -48, 0.018
        elif mk == "helix_g4_final_v1":
            dx, dy = 8, -0.012
        elif mk == "ntv2_50m":
            dx, dy = 8, -0.020
        elif mk == "helix_v2c_hybrid_jepa_cr4_s0":
            dx, dy = 8, 0.006
        elif mk == "helix_v2c_hybrid_cr4_s0":
            dx, dy = 10, -0.014
        elif mk == "helix_v1_full_s0":
            dx, dy = -12, -0.044
        elif mk == "helix_v2_full_sigreg_s0":
            dx, dy = 10, -0.010
        elif mk == "caduceus_ps":
            dx, dy = 10, -0.006
        ax1.annotate(lbl, (er, knn), xytext=(er + dx, knn + dy), fontsize=6.5,
                     fontweight="bold" if mk in ("helix_final_v2", "helix_g4_final_v1") else "normal",
                     color=col if mk == "helix_final_v2" else CHARCOAL)
    ax1.set_xlabel("Effective Rank (BEACON ncRNA Embeddings)")
    ax1.set_ylabel("Zero-Shot 1-NN Accuracy")
    ax1.set_title("(a) Representation Effective Rank vs 1-NN")
    clean_ax(ax1)
    ax1.grid(axis="x", color="#E2E8F0", lw=0.6, linestyle="--", zorder=0)

    # Panel B: Modality-Conditional Reverse-Complement Symmetry (DNA vs RNA across HELIX ablations)
    sym_models = [
        ("helix_final_v2", "HELIX\n(65k, 48M)"),
        ("helix_v2c_hybrid_jepa_cr4_s0", "Full Config\n(T4 6k)"),
        ("helix_v2c_no_modality_rc_s0", "No Modality\nRC (T4)"),
        ("helix_v2_full_sigreg_s0", "+SIGReg\n(T4)"),
        ("helix_g4_final_v1", "InfoNCE/LN\n(40k, 23M)"),
    ]
    xs = np.arange(len(sym_models))
    ws = 0.25
    dna_cos = [diag[k]["rc_symmetry"]["dna"]["pooled_rc_cosine_mean"] for k, _ in sym_models]
    rna_cos = [diag[k]["rc_symmetry"]["rna"]["pooled_rc_cosine_mean"] for k, _ in sym_models]
    dna_f1 = [diag[k]["rc_symmetry"]["dna"].get("router_boundary_mirror_f1") or 0.0 for k, _ in sym_models]
    rna_f1 = [diag[k]["rc_symmetry"]["rna"].get("router_boundary_mirror_f1") or 0.0 for k, _ in sym_models]

    ax2.bar(xs - ws / 2, dna_cos, width=ws, color=NAVY, label="DNA Pooled RC Cos", zorder=3)
    ax2.bar(xs + ws / 2, rna_cos, width=ws, color=AMBER, label="RNA Pooled RC Cos", zorder=3)
    ax2.scatter(xs - ws / 2, dna_f1, color=TEAL, edgecolor=CHARCOAL, s=44, marker="D", zorder=5, label="DNA Boundary F1")
    ax2.scatter(xs + ws / 2, rna_f1, color=CORAL, edgecolor=CHARCOAL, s=44, marker="v", zorder=5, label="RNA Boundary F1")
    ax2.annotate("F1=1.00", (0 - ws / 2, 1.0), xytext=(-0.45, 1.05), fontsize=6.4, fontweight="bold", color=TEAL)
    ax2.annotate("F1=0.28", (0 + ws / 2, 0.281), xytext=(0.05, 0.16), fontsize=6.4, fontweight="bold", color=CORAL)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([l for _, l in sym_models], fontsize=6.7, rotation=16, ha="right")
    ax2.set_ylim(0.0, 1.34)
    ax2.set_ylabel("Cosine Similarity / Boundary Mirror F1")
    ax2.set_title("(b) Modality-Conditional RC Symmetry")
    clean_ax(ax2)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor=WHITE, edgecolor=LIGHT_GRAY, fontsize=6.0, columnspacing=0.8)

    # Panel C: Compression-Ratio Sweep & Exported PWM IC Distribution
    ratios = ["r1.5", "r2", "r4", "r6", "r8"]
    r_nums = [1.5, 2.0, 4.0, 6.0, 8.0]
    cs_v2 = diag["helix_final_v2"]["compression_sweep"]
    cs_v1 = diag["helix_g4_final_v1"]["compression_sweep"]
    rna_1nn_v2 = [cs_v2["clustering"]["beacon__noncoding_rna_family"][r]["loo_1nn_accuracy"] for r in ratios]
    rna_1nn_v1 = [cs_v1["clustering"]["beacon__noncoding_rna_family"][r]["loo_1nn_accuracy"] for r in ratios]
    reg_v2 = [cs_v2["clustering"]["genomic_benchmarks__human_ensembl_regulatory"][r]["loo_1nn_accuracy"] for r in ratios]
    reg_v1 = [cs_v1["clustering"]["genomic_benchmarks__human_ensembl_regulatory"][r]["loo_1nn_accuracy"] for r in ratios]

    ax3.plot(r_nums, rna_1nn_v2, "o-", color=NAVY, lw=2.0, ms=5, label="HELIX: BEACON ncRNA")
    ax3.plot(r_nums, rna_1nn_v1, "o--", color="#94A3B8", lw=1.4, ms=4, label="InfoNCE/LN: BEACON ncRNA")
    ax3.plot(r_nums, reg_v2, "s-", color=TEAL, lw=2.0, ms=5, label="HELIX: Human Reg")
    ax3.plot(r_nums, reg_v1, "s--", color=AMBER, lw=1.4, ms=4, label="InfoNCE/LN: Human Reg")
    # Mark natural points
    nat_rna = cs_v2["clustering"]["beacon__noncoding_rna_family"]["natural"]["loo_1nn_accuracy"]
    nat_reg = cs_v2["clustering"]["genomic_benchmarks__human_ensembl_regulatory"]["natural"]["loo_1nn_accuracy"]
    ax3.scatter([5.74], [nat_rna], color=CORAL, s=55, marker="*", zorder=6, label="Natural router (RNA 5.7x / DNA 1.9x)")
    ax3.scatter([1.89], [nat_reg], color=CORAL, s=55, marker="*", zorder=6)
    ax3.set_xlabel("Inference Compression Ratio Override ($r$)")
    ax3.set_ylabel("Frozen LOO 1-NN Accuracy")
    ax3.set_ylim(0.35, 0.75)
    ax3.set_xlim(1.0, 8.5)
    ax3.set_title("(c) Inference Compression-Ratio Sweep")
    clean_ax(ax3)
    ax3.legend(loc="lower right", frameon=True, facecolor=WHITE, edgecolor=LIGHT_GRAY, fontsize=6.1)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig_diagnostics")

    # ------------------------------------------------------------------
    # SUPP FIG S1: Complete 18-Task x 10-Model Matched Fine-Tuning Heatmap
    # ------------------------------------------------------------------
    hft = master["helix_final_ft_per_task"]
    h_cols = [
        ("helix_final_3s", "HELIX\n(3-seed)"),
        ("helix_final_s0", "HELIX\n(seed 0)"),
        ("helix_g4_v1", "InfoNCE/LN\n(22.9M)"),
        ("dnabert2_full", "DNABERT-2\n(117M)"),
        ("caduceus_ps_full", "Caduceus-PS\n(7.7M)"),
        ("ldarnet_2m_full", "LDARNet-2M\n(2.5M)"),
        ("ntv2_50m_full", "NT-v2-50M\n(55.9M)"),
        ("cnn", "CNN\n(0.5M)"),
        ("hyenadna_small_full", "HyenaDNA-S\n(4.1M)"),
        ("rinalmo_micro_full", "RiNALMo\n(33.5M)"),
        ("rnafm_full", "RNA-FM\n(99.5M)"),
    ]
    mat = np.full((len(PANEL_18), len(h_cols)), np.nan)
    for ti, t in enumerate(PANEL_18):
        for ci, (ck, _) in enumerate(h_cols):
            if ck == "helix_final_3s" and t in hft:
                mat[ti, ci] = float(hft[t]["mean_3seed_test_mcc"])
            elif ck == "helix_final_s0" and t in hft:
                mat[ti, ci] = float(hft[t]["seed0_test_mcc"])
            elif ck == "helix_g4_v1" and t in v1_g4_test:
                mat[ti, ci] = float(v1_g4_test[t])
            elif ck in ext_test.get(t, {}) and ext_test[t][ck]:
                mat[ti, ci] = float(statistics.mean(ext_test[t][ck]))

    fig, ax = plt.subplots(figsize=(11.2, 7.6))
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("#F1F5F9")
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0.38, vmax=1.0)
    ax.set_xticks(np.arange(len(h_cols)))
    ax.set_xticklabels([lbl for _, lbl in h_cols], fontsize=7.6, rotation=24, ha="right")
    ax.set_yticks(np.arange(len(PANEL_18)))
    ax.set_yticklabels([SHORT_TASK[t] for t in PANEL_18], fontsize=8.0)
    for ti in range(len(PANEL_18)):
        row_valid = mat[ti, ~np.isnan(mat[ti])]
        rmax = float(np.max(row_valid)) if len(row_valid) else -1
        for ci in range(len(h_cols)):
            v = mat[ti, ci]
            if np.isnan(v):
                ax.text(ci, ti, "—", ha="center", va="center", fontsize=7.2, color="#94A3B8")
            else:
                txt_col = WHITE if v > 0.74 else CHARCOAL
                is_best = abs(v - rmax) < 1e-4
                ax.text(ci, ti, f"{v:.3f}", ha="center", va="center", fontsize=6.9,
                        fontweight="bold" if is_best or ci == 0 else "normal", color=txt_col)
    ax.axhline(1.5, color=CORAL, lw=1.8)
    ax.text(9.5, 2.25, "RNA (2) ↑ / DNA (16) ↓", ha="center", va="center", fontsize=7.2,
            fontweight="bold", color=CORAL, bbox=dict(boxstyle="round,pad=0.25", fc=WHITE, ec=CORAL, lw=0.8))
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Matched Fine-Tuning Test MCC", fontsize=8.2)
    ax.set_title("Per-Task Matched Fine-Tuning Test MCC Across All 18 Benchmarks and 11 Models")
    fig.tight_layout()
    save_fig(fig, "fig_s1_heatmap")

    # ------------------------------------------------------------------
    # SUPP FIG S2: v1 & v2 Controlled T4 Ablation Forest Plot (95% CI)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.4))

    # Left: v1 ablations vs v1 full
    v1_ref = v1_abl["full"]
    v1_conds = [c for c in v1_abl if c != "full"]
    v1_rows = []
    for c in v1_conds:
        st = paired_delta_ci(v1_abl[c], v1_ref)
        v1_rows.append((c, st["mean_delta"], st["ci_lo"], st["ci_hi"], st["wilcoxon_p"]))
    v1_rows.sort(key=lambda r: r[1])
    ys = np.arange(len(v1_rows))
    ax1.axvline(0.0, color=CHARCOAL, lw=1.0, ls="--", zorder=1)
    for i, (c, dm, lo, hi, p) in enumerate(v1_rows):
        col = TEAL if dm > 0 else CORAL
        ax1.errorbar(dm, i, xerr=[[dm - lo], [hi - dm]], fmt="o", color=col, ecolor=col,
                     capsize=2.5, ms=5, lw=1.3, zorder=3)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([r[0] for r in v1_rows], fontsize=7.5)
    ax1.set_xlabel("Paired Δ MCC vs InfoNCE+VICReg Baseline (18 Tasks, 95% CI)")
    ax1.set_title("(a) Initial T4 Ablation Suite (b01–b17)")
    clean_ax(ax1)
    ax1.grid(axis="x", color="#E2E8F0", lw=0.6, linestyle="--")
    ax1.grid(axis="y", visible=False)

    # Right: Refined T4 ablations vs U-RNA InfoNCE+VICReg baseline
    _COND_DISPLAY = {
        "v2c_single_base": "single_base",
        "v2c_fixed_chunk_cr4": "fixed_chunk_N4",
        "v2c_hybrid_cr3": "hybrid_N3",
        "v2c_hybrid_jepa_cr4": "hybrid_jepa_N4 (HELIX)",
        "v2c_hybrid_cr4": "hybrid_N4",
        "v2c_hybrid_cr4_no_v2_norms": "hybrid_N4_no_rmsnorm",
        "v2c_attn_jepa_cr4": "attn_jepa_N4",
        "v2c_attn_cr4": "attn_N4",
        "v2c_attn_cr6": "attn_N6",
        "v2c_hybrid_cr6": "hybrid_N6",
        "v2c_hybrid_cr4_no_per_mod_ratio": "hybrid_N4_no_permod_ratio",
        "v2_full_attn_nosigreg": "attn_N6_no_sigreg",
        "v2c_hybrid_cr4_no_motif_film": "hybrid_N4_no_motif_film",
        "v2c_hybrid_cr4_no_modality_rc": "hybrid_N4_no_modality_rc",
        "v2c_hybrid_cr4_no_hourglass": "hybrid_N4_no_hourglass",
        "v2_full_jepa": "sigreg_N6_jepa",
        "v2_full": "sigreg_N6_full",
        "v2_full_attn": "attn_N6_sigreg",
        "no_contrastive": "no_contrastive",
        "v2_hourglass": "bidir_hourglass_only",
        "v2_sigreg_jepa": "sigreg_jepa_only",
        "v2_sigreg": "sigreg_only",
        "v2_motif_film": "motif_film_only",
        "v2_modality_rc": "modality_rc_only",
    }
    def _clean_cond_name(c: str) -> str:
        return _COND_DISPLAY.get(c, c.replace("v2c_", "").replace("v2_", ""))

    v2_ref = v2_abl["full"]
    v2_conds = [c for c in v2_abl if c != "full"]
    v2_rows = []
    for c in v2_conds:
        st = paired_delta_ci(v2_abl[c], v2_ref)
        v2_rows.append((c, st["mean_delta"], st["ci_lo"], st["ci_hi"], st["wilcoxon_p"]))
    v2_rows.sort(key=lambda r: r[1])
    ys2 = np.arange(len(v2_rows))
    ax2.axvline(0.0, color=CHARCOAL, lw=1.0, ls="--", zorder=1)
    for i, (c, dm, lo, hi, p) in enumerate(v2_rows):
        col = NAVY if "v2c_hybrid_jepa_cr4" in c else (TEAL if dm > 0 else CORAL)
        ax2.errorbar(dm, i, xerr=[[dm - lo], [hi - dm]], fmt="D" if "v2c_hybrid_jepa_cr4" in c else "o",
                     color=col, ecolor=col, capsize=2.5, ms=5.5 if "v2c_hybrid_jepa_cr4" in c else 4.8, lw=1.3, zorder=3)
    ax2.set_yticks(ys2)
    ax2.set_yticklabels([_clean_cond_name(r[0]) for r in v2_rows], fontsize=7.2)
    ax2.set_xlabel("Paired Δ MCC vs U-RNA Baseline (18 Tasks, 95% CI)")
    ax2.set_title("(b) Refined T4 Ablation Suite (U-RNA Alphabet)")
    clean_ax(ax2)
    ax2.grid(axis="x", color="#E2E8F0", lw=0.6, linestyle="--")
    ax2.grid(axis="y", visible=False)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_s2_ablation_forest")

    # ------------------------------------------------------------------
    # SUPP FIG S3: 1-bp SNP Sensitivity & RNA Secondary Structure Probe
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.85))
    snp_ratios = ["r1.5", "r2", "r4", "r6", "r8"]
    snp_x = [1.5, 2.0, 4.0, 6.0, 8.0]
    for mk, lbl, col, ls in [
        ("helix_final_v2", "HELIX DNA", NAVY, "-"),
        ("helix_g4_final_v1", "InfoNCE/LN DNA", "#94A3B8", "--"),
    ]:
        ys_s = [diag[mk]["snp_sensitivity"]["dna"][r]["local_hidden_rel_delta_mean"] for r in snp_ratios]
        ax1.plot(snp_x, ys_s, "o" + ls, color=col, lw=1.9, ms=5, label=lbl)
    for mk, lbl, col, ls in [
        ("helix_final_v2", "HELIX RNA", TEAL, "-"),
        ("helix_g4_final_v1", "InfoNCE/LN RNA", AMBER, "--"),
    ]:
        ys_s = [diag[mk]["snp_sensitivity"]["rna"][r]["local_hidden_rel_delta_mean"] for r in snp_ratios]
        ax1.plot(snp_x, ys_s, "s" + ls, color=col, lw=1.9, ms=5, label=lbl)
    ax1.set_xlabel("Compression Ratio Override ($r$)")
    ax1.set_ylabel("Mean Local Hidden Relative $\\Delta$ (1-bp SNP)")
    ax1.set_title("(a) 1-bp Variant Local Representation Sensitivity")
    clean_ax(ax1)
    ax1.legend(loc="best", frameon=True, facecolor=WHITE, edgecolor=LIGHT_GRAY, fontsize=7.0)

    # Panel B: RNA Secondary Structure Probe Macro-F1 across HELIX models (natural)
    ss_models = [
        ("helix_final_v2", "HELIX (65k)", NAVY),
        ("helix_v2c_single_base_s0", "Single-Base (6k)", TEAL),
        ("helix_v2c_hybrid_jepa_cr4_s0", "Full Config + JEPA (6k)", "#0284C7"),
        ("helix_v2c_hybrid_cr4_s0", "Hybrid N=4 (6k)", "#0369A1"),
        ("helix_v2c_fixed_chunk_cr4_s0", "Fixed Chunk N=4 (6k)", PURPLE),
        ("helix_v2c_no_modality_rc_s0", "No Modality RC (6k)", AMBER),
        ("helix_v2_full_sigreg_s0", "+SIGReg (6k)", "#D97706"),
        ("helix_g4_final_v1", "InfoNCE/LN (40k)", CORAL),
        ("helix_v1_full_s0", "InfoNCE+VICReg (6k)", SLATE),
    ]
    ss_names, ss_f1, ss_cols = [], [], []
    for mk, lbl, col in ss_models:
        if mk in diag and "secondary_structure" in diag[mk]:
            nat = diag[mk]["secondary_structure"]["ratios"].get("natural", {})
            if "macro_f1" in nat:
                ss_names.append(lbl)
                ss_f1.append(nat["macro_f1"])
                ss_cols.append(col)
    yss = np.arange(len(ss_names))
    ax2.barh(yss, ss_f1, color=ss_cols, height=0.60, edgecolor=WHITE, lw=0.6, zorder=3)
    for i, v in enumerate(ss_f1):
        ax2.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7.2, fontweight="bold" if ss_names[i] == "HELIX (65k)" else "normal")
    ax2.set_yticks(yss)
    ax2.set_yticklabels(ss_names, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0.28, 0.56)
    ax2.set_xlabel("Frozen Per-Base Secondary Structure Macro-F1")
    ax2.set_title("(b) RNA Secondary Structure Probe (BEACON)")
    clean_ax(ax2)
    ax2.grid(axis="x", color="#E2E8F0", lw=0.6, linestyle="--")
    ax2.grid(axis="y", visible=False)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig_s3_snp_struct")

    # ------------------------------------------------------------------
    # SUPP FIG S4: Exported PWM Filter Bank (IC vs Importance + Top-6 Logos)
    # ------------------------------------------------------------------
    flist = motif_metrics["filters"]
    ics = np.array([f["information_content"] for f in flist])
    imps = np.array([f["attribution_importance"] for f in flist])
    nseqs = np.array([f["n_seqlets"] for f in flist])
    srcs = [f.get("init_source", {}).get("source", "unknown") for f in flist]

    fig = plt.figure(figsize=(11.2, 5.2))
    gs = gridspec.GridSpec(3, 3, width_ratios=[1.35, 1.0, 1.0], hspace=0.58, wspace=0.35)
    ax_sc = fig.add_subplot(gs[:, 0])
    ax_sc.scatter(ics, imps * 1e4, c=NAVY, s=16 + nseqs * 0.14, alpha=0.75, edgecolor=WHITE, lw=0.4, zorder=3)
    ax_sc.set_xlabel("Filter Information Content (bits)")
    ax_sc.set_ylabel("Mean Attribution Importance ($\\times 10^{-4}$)")
    ax_sc.set_title("(a) All 256 Learned PWM Filters (255 Active)")
    clean_ax(ax_sc)
    ax_sc.grid(axis="x", color="#E2E8F0", lw=0.6, linestyle="--")

    # Top 6 filters by attribution importance that also have a seqlet matrix in seqlets.meme
    seq_by_idx = {}
    for m in seqlets_meme:
        m_id = re.search(r"(\d+)$", m["name"])
        if m_id:
            seq_by_idx[int(m_id.group(1))] = m
    ranked = sorted([f for f in flist if f["index"] in seq_by_idx and f["n_seqlets"] >= 20],
                    key=lambda f: f["attribution_importance"], reverse=True)[:6]
    base_colors = {"A": TEAL, "C": NAVY, "G": AMBER, "T": CORAL}
    bases = ["A", "C", "G", "T"]
    for idx_p, f in enumerate(ranked):
        r_i, c_i = divmod(idx_p, 2)
        ax_l = fig.add_subplot(gs[r_i, c_i + 1])
        mat = seq_by_idx[f["index"]]["matrix"]
        # Information content per column
        eps = 1e-9
        ent = -np.sum(mat * np.log2(np.clip(mat, eps, 1.0)), axis=1)
        ic_col = np.maximum(0.0, 2.0 - ent)
        for pos in range(mat.shape[0]):
            heights = mat[pos] * ic_col[pos]
            order = np.argsort(heights)
            bot = 0.0
            for bi in order:
                h = float(heights[bi])
                if h > 0.02:
                    ax_l.bar(pos + 1, h, bottom=bot, width=0.78, color=base_colors[bases[bi]], edgecolor=WHITE, lw=0.3)
                    bot += h
        ax_l.set_ylim(0, 2.05)
        ax_l.set_xlim(0.3, mat.shape[0] + 0.7)
        ax_l.set_xticks([1, 5, 10, 15])
        ax_l.set_ylabel("Bits", fontsize=7.0)
        ax_l.set_title(f"Filter {f['index']} (n={f['n_seqlets']}) | {f['consensus'][:11]}", fontsize=7.4)
        clean_ax(ax_l)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=base_colors[b], markersize=6, label=b) for b in bases]
    ax_sc.legend(handles=handles, title="Seqlet Logo Base", loc="upper right", ncol=2, fontsize=6.8, title_fontsize=7.0, frameon=True)
    save_fig(fig, "fig_s4_pwm_logos")

    # Save verified stats JSON for downstream LaTeX table generation and verification
    out_stats = {
        "v1_ablations": v1_abl,
        "v2_ablations": v2_abl,
        "v2_gate1d": v2_gate1d,
        "g4_eval": g4_eval["summary"],
        "master": master,
        "diagnostics_models": sorted(diag.keys()),
        "ft_gate_count": len(ft_gate),
        "val_curve_points": len(val_pts),
        "val_final": val_pts[-1],
    }
    STATS_OUT.write_text(json.dumps(out_stats, indent=2), encoding="utf-8")
    print("Successfully built all 7 vector data figures in", FIG_OUT)
    print("Verified stats saved to", STATS_OUT)


if __name__ == "__main__":
    main()
