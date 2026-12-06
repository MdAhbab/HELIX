#!/usr/bin/env python3
"""Generate Main Manuscript Figure 5 (fig_task_delta_and_motifs.{pdf,svg,png}):
(a) Per-task matched fine-tuning MCC delta across all 18 tasks (HELIX vs InfoNCE/LN ablation and NT-v2-50M).
(b) 1-bp SNP local sensitivity across compression overrides (top) + top 4 exported PWM seqlet logos (bottom).
"""
from __future__ import annotations

import json
import re
import shutil
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from build_ismb_figures_and_tables import (
    BASE,
    FINAL_EVAL,
    FIG_OUT,
    PANEL_18,
    RNA_TASKS,
    SHORT_TASK,
    NAVY,
    TEAL,
    AMBER,
    CORAL,
    SLATE,
    CHARCOAL,
    LIGHT_GRAY,
    WHITE,
    clean_ax,
    load_all_diagnostics,
    load_ext_baselines,
    load_v1_g4_lrselected,
    parse_meme,
)

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.8,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def main() -> None:
    master = json.loads((FINAL_EVAL / "PHASE4_MASTER_SUMMARY.json").read_text(encoding="utf-8"))
    hft = master["helix_final_ft_per_task"]
    ext_test = load_ext_baselines("test")
    v1_test = load_v1_g4_lrselected("test")
    diag = load_all_diagnostics()
    motif_metrics = json.loads(
        (FINAL_EVAL / "g4_eval_final/eval_fp32/results/runs/helix-final-v2c-jepa-seed0/motifs/motif_metrics.json").read_text(encoding="utf-8")
    )
    seqlets_meme = parse_meme(
        FINAL_EVAL / "g4_eval_final/eval_fp32/results/runs/helix-final-v2c-jepa-seed0/motifs/seqlets.meme"
    )

    rows = []
    for t in PANEL_18:
        hf = float(hft[t]["mean_3seed_test_mcc"])
        v1 = float(v1_test[t])
        nt = float(statistics.mean(ext_test[t]["ntv2_50m_full"]))
        rows.append({
            "task": t,
            "label": SHORT_TASK[t] + (" *" if t in RNA_TASKS else ""),
            "is_rna": t in RNA_TASKS,
            "d_v1": hf - v1,
            "d_nt": hf - nt,
        })
    rows.sort(key=lambda r: r["d_v1"], reverse=True)

    fig = plt.figure(figsize=(12.4, 4.75), dpi=300)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.28)

    # --- PANEL A: 18-Task Diverging Delta Plot ---
    ax_a = fig.add_subplot(outer[0])
    ys = np.arange(len(rows))
    ax_a.axvline(0.0, color=CHARCOAL, lw=1.0, ls="--", zorder=1)

    for i, r in enumerate(rows):
        if r["is_rna"]:
            ax_a.axhspan(i - 0.42, i + 0.42, color="#FEF5E7", alpha=0.75, zorder=0)
        # Stem for HELIX - InfoNCE/LN ablation
        col_v1 = NAVY if r["d_v1"] >= 0 else CORAL
        ax_a.plot([0.0, r["d_v1"]], [i - 0.14, i - 0.14], color=col_v1, lw=1.6, zorder=2)
        ax_a.scatter([r["d_v1"]], [i - 0.14], color=col_v1, s=30, zorder=4,
                     label="vs InfoNCE/LN Abl. (16/18 wins, p=0.0003)" if i == 0 else None)
        # Stem + marker for HELIX - NT-v2-50M
        ax_a.plot([0.0, r["d_nt"]], [i + 0.15, i + 0.15], color=TEAL, lw=1.1, ls=":", zorder=2)
        ax_a.scatter([r["d_nt"]], [i + 0.15], facecolors=WHITE, edgecolors=TEAL, lw=1.3, s=28, marker="D", zorder=4,
                     label="vs NT-v2-50M (9/18 wins, +0.012 mean)" if i == 0 else None)

    # Annotate top outlier splice gain directly
    ax_a.annotate("+0.396", xy=(rows[0]["d_v1"], -0.14), xytext=(0.30, 0.25),
                  fontsize=7.0, fontweight="bold", color=NAVY)
    ax_a.annotate("+0.208", xy=(rows[2]["d_nt"], 2.15), xytext=(0.225, 2.30),
                  fontsize=6.8, fontweight="bold", color=TEAL)

    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([r["label"] for r in rows], fontsize=7.2)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.22, 0.44)
    ax_a.set_xlabel("Matched Fine-Tuning Test MCC Difference (HELIX minus Baseline)")
    ax_a.set_title("(a) Per-Task Fine-Tuning Gains Across All 18 Benchmarks (* RNA)")
    clean_ax(ax_a)
    ax_a.grid(axis="x", color="#E2E8F0", lw=0.6, linestyle="--")
    ax_a.grid(axis="y", visible=False)
    ax_a.legend(loc="lower right", frameon=True, facecolor=WHITE, edgecolor=LIGHT_GRAY, fontsize=6.7)

    # --- PANEL B (Right side: top SNP sensitivity, bottom 2x2 PWM logos) ---
    right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.05, 1.25], hspace=0.42)

    # Top-right: 1-bp SNP Sensitivity
    ax_b = fig.add_subplot(right[0])
    snp_ratios = ["r1.5", "r2", "r4", "r6", "r8"]
    snp_x = [1.5, 2.0, 4.0, 6.0, 8.0]
    for mk, lbl, col, ls, mksh in [
        ("helix_final_v2", "HELIX DNA", NAVY, "-", "o"),
        ("helix_g4_final_v1", "InfoNCE/LN DNA", "#94A3B8", "--", "o"),
        ("helix_final_v2", "HELIX RNA", TEAL, "-", "s"),
        ("helix_g4_final_v1", "InfoNCE/LN RNA", AMBER, "--", "s"),
    ]:
        mod = "dna" if "DNA" in lbl else "rna"
        yv = [diag[mk]["snp_sensitivity"][mod][rk]["local_hidden_rel_delta_mean"] for rk in snp_ratios]
        ax_b.plot(snp_x, yv, mksh + ls, color=col, lw=1.7, ms=4.5, label=lbl)
    ax_b.set_xlabel("Compression Override ($r$)")
    ax_b.set_ylabel("1-bp Local Hidden $\\Delta$")
    ax_b.set_ylim(0.46, 0.98)
    ax_b.set_xlim(1.2, 8.3)
    ax_b.set_title("(b) Local 1-bp Variant Sensitivity Across Compression Ratios")
    clean_ax(ax_b)
    ax_b.legend(loc="center right", ncol=2, frameon=True, facecolor=WHITE, edgecolor=LIGHT_GRAY, fontsize=6.3, columnspacing=0.7)

    # Bottom-right: Top 4 Exported PWM Seqlet Logos (2x2 grid)
    logo_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=right[1], hspace=0.62, wspace=0.28)
    seq_by_idx = {}
    for m in seqlets_meme:
        m_id = re.search(r"(\d+)$", m["name"])
        if m_id:
            seq_by_idx[int(m_id.group(1))] = m
    ranked = sorted(
        [f for f in motif_metrics["filters"] if f["index"] in seq_by_idx and f["n_seqlets"] >= 20],
        key=lambda f: f["attribution_importance"],
        reverse=True,
    )[:4]
    base_colors = {"A": TEAL, "C": NAVY, "G": AMBER, "T": CORAL}
    bases = ["A", "C", "G", "T"]
    for idx_p, fl in enumerate(ranked):
        r_i, c_i = divmod(idx_p, 2)
        ax_l = fig.add_subplot(logo_gs[r_i, c_i])
        mat = seq_by_idx[fl["index"]]["matrix"]
        eps = 1e-9
        ent = -np.sum(mat * np.log2(np.clip(mat, eps, 1.0)), axis=1)
        ic_col = np.maximum(0.0, 2.0 - ent)
        for pos in range(mat.shape[0]):
            heights = mat[pos] * ic_col[pos]
            bot = 0.0
            for bi in np.argsort(heights):
                h = float(heights[bi])
                if h > 0.02:
                    ax_l.bar(pos + 1, h, bottom=bot, width=0.78, color=base_colors[bases[bi]], edgecolor=WHITE, lw=0.25)
                    bot += h
        ax_l.set_ylim(0, 2.0)
        ax_l.set_xlim(0.3, 15.7)
        ax_l.set_xticks([1, 5, 10, 15])
        ax_l.set_yticks([0, 1, 2])
        if c_i == 0:
            ax_l.set_ylabel("Bits", fontsize=6.8)
        prefix = "(c) " if idx_p == 0 else ""
        ax_l.set_title(f"{prefix}Filter {fl['index']} | {fl['consensus'][:10]}", fontsize=7.1, fontweight="bold")
        clean_ax(ax_l)
        if idx_p == 1:
            from matplotlib.lines import Line2D
            handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=base_colors[b], markersize=4.8, label=b) for b in bases]
            ax_l.legend(handles=handles, loc="upper right", ncol=4, fontsize=5.8, handletextpad=0.2, columnspacing=0.4, frameon=True)

    FIG_OUT.mkdir(parents=True, exist_ok=True)
    ov_fig = BASE / "paper" / "overleaf_ismb" / "figures"
    for ext in ("pdf", "svg", "png"):
        outp = FIG_OUT / f"fig_task_delta_and_motifs.{ext}"
        fig.savefig(outp, bbox_inches="tight", dpi=300, facecolor=WHITE)
        if ext == "pdf":
            shutil.copy2(outp, ov_fig / outp.name)
    plt.close(fig)
    print("Built Figure 5: fig_task_delta_and_motifs.{pdf,svg,png}")


if __name__ == "__main__":
    main()
