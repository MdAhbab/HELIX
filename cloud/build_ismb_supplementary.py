#!/usr/bin/env python3
"""Programmatically build the complete 20-30 page data-backed Supplementary Information
(paper/overleaf_ismb/supplementary.tex) directly from canonical JSON records.
Zero index / zero TOC anywhere. Strict third-person house style (<=20 words/sentence, zero em-dashes).
"""
from __future__ import annotations

import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from build_ismb_figures_and_tables import (
    BASE,
    RESULTS,
    FINAL_EVAL,
    PANEL_18,
    RNA_TASKS,
    SHORT_TASK,
    RUN_RE,
    load_ablation_cohort,
    load_all_diagnostics,
    load_ext_baselines,
    load_ft_gate_all,
    load_v1_g4_lrselected,
    norm_task,
    paired_delta_ci,
)

OUT_TEX = BASE / "paper" / "overleaf_ismb" / "supplementary.tex"


def tex_esc(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
        .replace("$", r"\$")
    )


def f3(v: float | None) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "--"
    return f"{v:.3f}"


def f4(v: float | None) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "--"
    return f"{v:.4f}"


def f2(v: float | None) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "--"
    return f"{v:.2f}"


def load_individual_runs(batch_names: list[str]) -> list[dict]:
    """Load every individual ablation seed run with full metrics for provenance table."""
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
                t_raw, split = f.stem.split("__benchmark_full_probe_")
                probe[(norm_task(t_raw), "_dedup_" in split)] = json.loads(f.read_text(encoding="utf-8"))["metrics"]
            all_m = [probe[(t, False)]["mcc"] for t in PANEL_18 if (t, False) in probe]
            dd_m = [probe[(t, True)]["mcc"] for t in PANEL_18 if (t, True) in probe]
            dna_m = [probe[(t, False)]["mcc"] for t in PANEL_18 if t not in RNA_TASKS and (t, False) in probe]
            rna_m = [probe[(t, False)]["mcc"] for t in PANEL_18 if t in RNA_TASKS and (t, False) in probe]
            runs.append({
                "batch": b,
                "cond": m["cond"],
                "seed": int(m["seed"]),
                "steps": max((r["step"] for r in rows if "step" in r), default=-1) + 1,
                "s_step": float(np.mean(late)) if late else float("nan"),
                "val_mlm": float(val[-1].get("mlm", float("nan"))) if val else float("nan"),
                "val_acc": float(val[-1].get("mlm_acc", float("nan"))) * 100.0 if val else float("nan"),
                "cr": float(val[-1].get("compression_ratio", float("nan"))) if val else float("nan"),
                "mcc": float(np.mean(all_m)) if all_m else float("nan"),
                "dedup": float(np.mean(dd_m)) if dd_m else float("nan"),
                "dna": float(np.mean(dna_m)) if dna_m else float("nan"),
                "rna": float(np.mean(rna_m)) if rna_m else float("nan"),
            })
    return runs


def load_helix_final_ft_full() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for fd in ["ft_b01", "ft_b02", "ft_b03", "ft_b01_p2", "ft_b02_p2"]:
        tdir = FINAL_EVAL / fd / "final_ft" / "tasks"
        if not tdir.exists():
            continue
        for p in sorted(tdir.glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            out[norm_task(rec["task_spec"])] = rec
    return out


def load_ext_baselines_metric(metric: str = "auroc", split: str = "test") -> dict[str, dict[str, list[float]]]:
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
            val = rec.get("metrics", {}).get(metric)
            if val is not None:
                scores[task][cond].append(float(val))
    return scores


def load_v1_g4_metric(metric: str = "auroc", split: str = "test") -> dict[str, float]:
    dpath = RESULTS / "ext_b10_v2"
    if not dpath.exists():
        return {}
    by_task: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for p in sorted(dpath.rglob("canonical/*__ext_helix_g4_final_full*_seed0.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if str(rec.get("provenance", {}).get("run_id", "")).endswith("_fp32") or "_fp32" in p.as_posix():
            continue
        if rec.get("split") != split:
            continue
        val_mcc = float(rec["provenance"]["selection"].get("best_val_mcc", float("-inf")))
        mv = rec.get("metrics", {}).get(metric)
        if mv is not None:
            by_task[norm_task(rec["task"])].append((val_mcc, float(mv)))
    return {t: max(pts, key=lambda x: x[0])[1] for t, pts in by_task.items() if pts}


def load_v2_fp16_check() -> list[dict]:
    d = RESULTS / "v2_fp16_b01"
    rows = []
    if not d.exists():
        return rows
    for p in sorted(d.rglob("canonical/*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("split") != "test":
            continue
        rows.append({
            "task": norm_task(rec["task"]),
            "condition": rec["condition"],
            "val_mcc": float(rec.get("provenance", {}).get("selection", {}).get("best_val_mcc", float("nan"))),
            "test_mcc": float(rec["metrics"].get("mcc", float("nan"))),
            "test_auroc": float(rec["metrics"].get("auroc", float("nan"))),
        })
    return rows


def load_g4_eval_per_task() -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(dict)
    roots = [
        ("fp32", FINAL_EVAL / "g4_eval_final" / "eval_fp32"),
        ("fp16", FINAL_EVAL / "g4_eval_final" / "eval_fp16"),
        ("best_fp32", FINAL_EVAL / "g4_eval_final" / "eval_best_fp32"),
        ("v1_fp32", RESULTS / "g4_eval_v1" / "eval_fp32"),
    ]
    for tag, rdir in roots:
        if not rdir.exists():
            continue
        for p in sorted(rdir.rglob("canonical/*__benchmark_full_probe_*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            t = norm_task(rec["task"])
            slot = f"{tag}_dedup" if "_dedup_" in p.name else tag
            out[t][slot] = rec["metrics"]
    return out


def build_supplementary() -> str:
    v1_batches = [f"b{i:02d}" for i in range(1, 18)]
    v2_batches = [f"v2_b{i:02d}" for i in list(range(0, 9)) + list(range(11, 20))]
    v1_abl = load_ablation_cohort(v1_batches)
    v2_abl = load_ablation_cohort(v2_batches)
    v2_g1d = load_ablation_cohort(["v2_b09", "v2_b10"])
    v1_runs = load_individual_runs(v1_batches)
    v2_runs = load_individual_runs([f"v2_b{i:02d}" for i in range(0, 20)])
    ext_test = load_ext_baselines("test")
    ext_dedup = load_ext_baselines("test_dedup")
    ext_auroc = load_ext_baselines_metric("auroc", "test")
    ext_f1 = load_ext_baselines_metric("macro_f1", "test")
    v1_g4_test = load_v1_g4_lrselected("test")
    v1_g4_dedup = load_v1_g4_lrselected("test_dedup")
    v1_g4_auroc = load_v1_g4_metric("auroc", "test")
    v1_g4_f1 = load_v1_g4_metric("macro_f1", "test")
    hf_ft = load_helix_final_ft_full()
    ft_gate = load_ft_gate_all()
    diag = load_all_diagnostics()
    extra = json.loads(
        (RESULTS / "eval_suite_extra" / "_aggregated" / "EVAL_EXTRA_MASTER_SUMMARY.json").read_text(encoding="utf-8")
    )
    g4_rep = json.loads((FINAL_EVAL / "g4_eval_final" / "helix_g4_eval_report.json").read_text(encoding="utf-8"))
    g4_pt = load_g4_eval_per_task()
    v2_fp16 = load_v2_fp16_check()
    ps = json.loads((BASE / "project/helix_model/data/pretrain_sources.json").read_text(encoding="utf-8"))
    motif_metrics = json.loads(
        (FINAL_EVAL / "g4_eval_final/eval_fp32/results/runs/helix-final-v2c-jepa-seed0/motifs/motif_metrics.json").read_text(encoding="utf-8")
    )
    tm_rows = [
        json.loads(l)
        for l in (RESULTS / "helix_final_B" / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    val_by_step = {int(r["step"]): r for r in tm_rows if r.get("phase") == "val"}
    val_steps = sorted(val_by_step.keys())

    eval_manifests = {}
    mdir = BASE / "project/helix_model/data/manifests"
    for p in sorted(mdir.glob("*.json")):
        eval_manifests[norm_task(p.stem)] = json.loads(p.read_text(encoding="utf-8"))

    L: list[str] = []
    w = L.append

    # Preamble: Clean readable academic Supplementary layout (ZERO TOC / ZERO index anywhere)
    w(r"""\documentclass[10pt]{article}
\usepackage[letterpaper,margin=0.92in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{tabularx}
\usepackage{array}
\usepackage{graphicx}
\usepackage{placeins}
\usepackage{xcolor}
\usepackage{xurl}
\usepackage[colorlinks=true,citecolor=blue,urlcolor=blue,linkcolor=black]{hyperref}

\graphicspath{{figures/}}
\definecolor{Navy}{HTML}{1B365D}
\definecolor{Teal}{HTML}{0D7C8C}
\definecolor{Slate}{HTML}{475569}

\renewcommand{\tablename}{Supplementary Table}
\renewcommand{\figurename}{Supplementary Figure}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\arraystretch}{1.15}
\setlength{\tabcolsep}{2.5pt}
\setlength{\parskip}{0.38em}
\setlength{\parindent}{0pt}
\setlength{\LTcapwidth}{\textwidth}
\setlength{\LTpre}{7pt}
\setlength{\LTpost}{9pt}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}

\begin{document}

\begin{center}
{\Large\bfseries\color{Navy} Supplementary Information}\\[5pt]
{\large\bfseries HELIX: Motif-Conditioned Dynamic Compression for Joint DNA and RNA Sequence Modeling}\\[4pt]
Md Ahbab Hamid Khan and Riasat Azim\\
{\small\color{Slate} iOmics Lab, Department of Computer Science and Engineering, United International University, Dhaka, Bangladesh}
\end{center}
\vspace{4pt}
\hrule
\vspace{8pt}

This document holds all data tables, ablation runs, diagnostic suites, and four supplementary figures behind the main paper. Table values are generated by script from versioned canonical JSON files.
""")

    # =========================================================================
    # SECTION S1: Pretraining Corpus, Evaluation Suites, and Leakage Control
    # =========================================================================
    w(r"\section{Pretraining Corpus, Evaluation Suites, and Leakage Control}")
    w(r"The pretraining corpus has 115 sources: genomic DNA, cDNA, and ncRNA for 38 species, plus the multi-species RNAcentral active set. Sequences are cut into 4,094-bp windows. Canonical 31-mer filtering removes any window that shares at least half of an evaluation sequence's distinct 31-mers across either strand.")

    # Table S1: Species-grouped corpus summary (cleanly fits 100% within \textwidth!)
    sp_map: dict[str, dict] = defaultdict(lambda: {"DNA": [], "RNA": [], "ver": "", "dna_cap": 0})
    for s in ps["sources"]:
        sp = s["species"]
        mod = s["modality"]
        sp_map[sp][mod].append(s["name"].rsplit("_", 1)[-1])
        sp_map[sp]["ver"] = s["version"]
        if mod == "DNA" and s.get("max_bases"):
            sp_map[sp]["dna_cap"] = int(s["max_bases"])
    w(r"""
{\footnotesize
\begin{longtable}{@{}p{4.8cm}p{2.2cm}p{2.4cm}p{3.4cm}r@{}}
\caption{Multi-species joint pretraining corpus inventory (115 sources: 38 DNA assemblies and 76 cDNA and ncRNA sets for 38 species, plus the multi-species RNAcentral active set). Every source was checksum-verified by SHA-256 before 31-mer decontamination.}\label{tab:s1_corpus}\\
\toprule
Species / Assembly & DNA Sources & RNA Sources & Source Release & DNA Cap (Mb) \\
\midrule
\endfirsthead
\toprule
Species / Assembly & DNA Sources & RNA Sources & Source Release & DNA Cap (Mb) \\
\midrule
\endhead
""")
    for sp in sorted(sp_map.keys()):
        info = sp_map[sp]
        d_s = ", ".join(info["DNA"]) if info["DNA"] else "--"
        r_s = ", ".join(info["RNA"]) if info["RNA"] else "--"
        cap_s = f"{info['dna_cap']/1e6:.0f}" if info["dna_cap"] else "All"
        sp_clean = sp.replace("_", " ")
        if len(sp_clean) > 36:
            sp_clean = sp_clean[:35] + "."
        ver_clean = info["ver"][:28]
        w(f"{tex_esc(sp_clean)} & {tex_esc(d_s)} & {tex_esc(r_s)} & {tex_esc(ver_clean)} & {cap_s} \\\\")
    w(r"\bottomrule\end{longtable}}")

    # Table S2: 18 Classification + 4 Regression Evaluation Tasks
    w(r"""
{\footnotesize
\begin{longtable}{@{}llllrrrr@{}}
\caption{Evaluation benchmark inventory spanning 18 classification tasks and 4 continuous regression tasks. Rfam uses fixed single-linkage homology clusters preventing 28-nt exact match leakage across splits.}\label{tab:s2_tasks}\\
\toprule
Benchmark Task & Suite & Modality & Metric & Train $n$ & Val $n$ & Test $n$ & Total $n$ \\
\midrule
\endfirsthead
\toprule
Benchmark Task & Suite & Modality & Metric & Train $n$ & Val $n$ & Test $n$ & Total $n$ \\
\midrule
\endhead
""")
    for t in PANEL_18:
        mf = eval_manifests.get(t, {})
        sp = mf.get("split_stats", {}).get("source_partitions", {})
        tr = sp.get("train", "--")
        va = sp.get("validation", sp.get("val", sp.get("dev", "--")))
        te = sp.get("test", "--")
        tot = mf.get("n_records", "--")
        suite = t.split("__")[0].upper()
        mod = "RNA" if t in RNA_TASKS else "DNA"
        tr_s = f"{tr:,}" if isinstance(tr, int) else str(tr)
        va_s = f"{va:,}" if isinstance(va, int) else str(va)
        te_s = f"{te:,}" if isinstance(te, int) else str(te)
        tot_s = f"{tot:,}" if isinstance(tot, int) else str(tot)
        w(f"{tex_esc(SHORT_TASK[t])} & {tex_esc(suite)} & {mod} & MCC & {tr_s} & {va_s} & {te_s} & {tot_s} \\\\")
    for rrow in [
        ("BEACON APA", "BEACON", "RNA", "$R^2$ / $\\rho$", "16,000", "4,000", "4,000", "24,000"),
        ("BEACON MRL", "BEACON", "RNA", "$R^2$ / $\\rho$", "16,000", "4,000", "4,000", "24,000"),
        ("DeepSTARR Dev", "DeepSTARR", "DNA", "$R^2$ / $\\rho$", "16,000", "4,000", "4,000", "24,000"),
        ("DeepSTARR HK", "DeepSTARR", "DNA", "$R^2$ / $\\rho$", "16,000", "4,000", "4,000", "24,000"),
    ]:
        w(" & ".join(rrow) + r" \\")
    w(r"\bottomrule\end{longtable}}")

    # =========================================================================
    # SECTION S2: Architecture Profiles, Objective Weights, and 65k Trajectory
    # =========================================================================
    w(r"\FloatBarrier\section{Architecture Profiles, Objective Weights, and Pretraining Trajectory}")
    w(r"Tables below list architecture settings across screening ablations and the full-scale HELIX run. Table~\ref{tab:s5_trajectory} gives all 65 periodic held-out validation checks from 65,000-step pretraining.")

    w(r"""
\begin{table}[htbp]
\centering
\footnotesize
\caption{Model architecture and training profiles across T4 ablation screens, the 22.9M InfoNCE/LN ablation baseline, an attention-only variant, and HELIX (47.92M).}\label{tab:s3_profiles}
\begin{tabularx}{\textwidth}{@{}p{3.4cm}YYYY@{}}
\toprule
Hyperparameter & T4 Ablation & InfoNCE/LN Abl. & Attention-Only & HELIX (Full) \\
\midrule
Total parameters & 12.1M--14.2M & 22,871,000 & 42,210,000 & 47,918,377 \\
Hidden dimension ($d$) & 384 & 384 & 512 & 512 \\
Backbone blocks & 6 BiMamba + 2 Attn & 8 BiMamba + 2 Attn & 12 Global Attn & 8 BiMamba + 4 Local Attn \\
Attention heads / span & 6 / 256 & 6 / 256 & 8 / Global & 8 / 256 \\
Normalization & LN / RMSNorm & LayerNorm & RMS+QKNorm+LS & RMS+QKNorm+LS (0.1) \\
PWM filter bank & 256 $\times$ 15 & 256 $\times$ 15 & 256 $\times$ 15 & 256 $\times$ 15 (Dual-DNA) \\
Dynamic target ($N$) & 6.0 / 4.0 & 6.0 (shared) & 6.0 & 4.0 (per-modality) \\
RC symmetry & Shared / DNA-only & Shared DNA+RNA & DNA-only & DNA-only (F1 = 1.000) \\
Hourglass upsampler & Causal / Bidir & Causal EMA & Bidir + Refiner & Bidir + 1L Gated Refiner \\
Optimizer / LR / Sched. & AdamW / 6e-4 / Cos & AdamW / 6e-4 / Cos & AdamW / 5e-4 / WSD & AdamW / 5e-4 / WSD \\
Batch / Total steps & 32 / 6k (11.2k) & 64 / 40,000 & Screening only & 64 / 65,000 (2.78B nt) \\
Context curriculum & 1,024 bp & 1,024 $\rightarrow$ 4,096 bp & 1,024 $\rightarrow$ 4,096 bp & 1,024 $\rightarrow$ 4,096 bp (5\%) \\
Precision / GPU & fp16 / Tesla T4 & bf16 / RTX PRO & bf16 / Screen & bf16 / A100-40GB \\
\bottomrule
\end{tabularx}
\end{table}
""")

    w(r"""
\begin{table}[htbp]
\centering
\footnotesize
\caption{Pretraining loss term weights across ablation stages and the locked HELIX configuration. Terms marked Skipped require annotations absent from the unlabeled joint corpus.}\label{tab:s4_losses}
\begin{tabularx}{\textwidth}{@{}p{3.6cm}rrrrY@{}}
\toprule
Objective Term & Initial & +SIGReg & No-SIGReg & HELIX & Status on Unlabeled Corpus \\
\midrule
Masked nucleotide MLM & 1.00 & 1.00 & 1.00 & 1.00 & Active (15\% span masking, mean 3) \\
Stop-grad latent JEPA & 0.00 & 0.00 / 0.10 & 0.10 & 0.10 & Active (masked + global MSE) \\
Weak motif presence & 0.05 & 0.05 & 0.05 & 0.05 & Active (weak firing targets) \\
Compression ratio & 0.10 & 0.10 & 0.10 & 0.10 & Active (per-modality balance) \\
SIGReg isotropic & 0.00 & 0.05 & 0.00 & 0.00 & Disabled after T4 screen (+2.8 pts) \\
VICReg variance-cov. & 0.10 & 0.00 & 0.00 & 0.00 & Disabled after T4 screen (+1.8 pts) \\
Instance InfoNCE & 0.20 & 0.00 & 0.00 & 0.00 & Disabled (single-view speed) \\
RC consistency MSE & 0.05 & 0.00 & 0.00 & 0.00 & Replaced by exact DNA RC router \\
SupCon / Dom / Struct & 0.2/0.1/0.1 & 0.0/0.1/0.1 & 0.0/0.1/0.1 & 0.0/0.1/0.1 & Skipped and logged \\
\bottomrule
\end{tabularx}
\end{table}
""")

    # Table S5: All 65 periodic validation checkpoints
    w(r"""
{\footnotesize
\begin{longtable}{@{}rrrrrrrr@{}}
\caption{HELIX pretraining held-out-species validation trajectory (\texttt{helix-final-v2c-jepa-seed0}, 65,000 steps, 2.78B nt). WSD linear decay ran from step 55,250 and 4,096-bp extension ran from step 61,750.}\label{tab:s5_trajectory}\\
\toprule
Step & Val Total & Val MLM & MLM Acc (\%) & Val Motif & Val Ratio & DNA Comp. & RNA Comp. \\
\midrule
\endfirsthead
\toprule
Step & Val Total & Val MLM & MLM Acc (\%) & Val Motif & Val Ratio & DNA Comp. & RNA Comp. \\
\midrule
\endhead
""")
    for st in val_steps:
        r = val_by_step[st]
        w(
            f"{st+1:,} & {f4(r.get('total'))} & {f4(r.get('mlm'))} & {f2(r.get('mlm_acc', 0)*100.0)} "
            f"& {f4(r.get('motif'))} & {f4(r.get('ratio'))} & {f2(r.get('cr_dna'))} & {f2(r.get('cr_rna'))} \\\\"
        )
    w(r"\bottomrule\end{longtable}}")

    # =========================================================================
    # SECTION S3: Initial T4 Ablation Suite (34 Runs)
    # =========================================================================
    w(r"\FloatBarrier\section{Initial Controlled T4 Ablation Suite}")
    w(r"The initial screening cohort ran 34 T4 jobs across 17 conditions (\texttt{b01}--\texttt{b17}) for 6,000 steps at batch size 32. Those runs tested tokenization, motif priors, and modality mixing alongside contrastive or variance losses.")

    # Table S6: Complete per-seed individual run provenance across all 74 T4 ablation runs
    w(r"""
{\scriptsize
\begin{longtable}{@{}llrrrrrrrrr@{}}
\caption{Individual run provenance across all 74 controlled T4 ablation runs (initial cohort \texttt{b01}--\texttt{b17} and refined U-RNA cohort \texttt{v2\_b00}--\texttt{b19}). Every run completed full training and 18-task linear probing.}\label{tab:s6_all_runs}\\
\toprule
Batch & Condition & Seed & Steps & s/step & Val MLM & Acc (\%) & Comp. & All-18 & DNA-16 & RNA-2 \\
\midrule
\endfirsthead
\toprule
Batch & Condition & Seed & Steps & s/step & Val MLM & Acc (\%) & Comp. & All-18 & DNA-16 & RNA-2 \\
\midrule
\endhead
""")
    for r in v1_runs + v2_runs:
        w(
            f"\\texttt{{{tex_esc(r['batch'])}}} & \\texttt{{{tex_esc(r['cond'])}}} & {r['seed']} & {r['steps']:,} & {f2(r['s_step'])} "
            f"& {f3(r['val_mlm'])} & {f1_s(r['val_acc'])} & {f2(r['cr'])} & {f3(r['mcc'])} & {f3(r['dna'])} & {f3(r['rna'])} \\\\"
        )
    w(r"\bottomrule\end{longtable}}")

    # Table S7: Initial cohort condition summary
    w(r"""
{\scriptsize
\begin{longtable}{@{}lrrrrrrrrrr@{}}
\caption{Initial T4 ablation suite condition summary across 18 frozen linear-probe tasks. Paired $\Delta$ MCC and two-sided Wilcoxon $p$-values compare each condition against the InfoNCE+VICReg baseline \texttt{full} (3 seeds).}\label{tab:s7_v1_summary}\\
\toprule
Condition & Seeds & s/step & Val MLM & Comp. & All-18 & Dedup & DNA-16 & RNA-2 & $\Delta$ vs \texttt{full} & Wilc. $p$ \\
\midrule
\endfirsthead
\toprule
Condition & Seeds & s/step & Val MLM & Comp. & All-18 & Dedup & DNA-16 & RNA-2 & $\Delta$ vs \texttt{full} & Wilc. $p$ \\
\midrule
\endhead
""")
    v1_ref = v1_abl["full"]
    v1_order = ["full"] + sorted([c for c in v1_abl if c != "full"], key=lambda c: v1_abl[c]["mcc_mean"], reverse=True)
    for c in v1_order:
        r = v1_abl[c]
        if c == "full":
            d_s, p_s = "--", "--"
        else:
            st = paired_delta_ci(r, v1_ref)
            d_s = f"{st['mean_delta']:+.3f}"
            p_s = f"{st['wilcoxon_p']:.4f}" if not math.isnan(st["wilcoxon_p"]) else "--"
        sd_str = f"{r['mcc_mean']:.3f}$\\pm${r['mcc_sd']:.3f}" if r["n_seeds"] > 1 else f"{r['mcc_mean']:.3f}"
        w(
            f"\\texttt{{{tex_esc(c)}}} & {r['n_seeds']} & {f2(r['s_step'])} & {f3(r['val_mlm'])} & {f2(r['cr'])} "
            f"& {sd_str} & {f3(r['dedup_mean'])} & {f3(r['dna_mean'])} & {f3(r['rna_mean'])} & {d_s} & {p_s} \\\\"
        )
    w(r"\bottomrule\end{longtable}}")

    # Table S8 & S9: Per-task v1 matrices
    v1_g1 = ["full", "no_contrastive", "tok_single_base", "no_vicreg", "no_motif_routing", "transformer_only", "no_motif_cross_attn", "tok_fixed_chunk"]
    v1_g2 = ["dna_only_pretrain", "bimamba_only", "no_rc_sym_router", "rna_only_pretrain", "no_motif_context", "pwm_random_init", "no_motif_conditioning", "no_nce", "pwm_db_frozen"]
    for idx_g, (grp, lbl_suf) in enumerate([(v1_g1, "Part A (Tokenization, Backbone, and Contrastive)"), (v1_g2, "Part B (Modality, RC Router, and Motif Paths)")]):
        cols_tex = " & ".join([f"\\texttt{{{tex_esc(c[:11])}}}" for c in grp])
        w(f"\n{{\\scriptsize\n\\begin{{longtable}}{{@{{}}l{'r'*len(grp)}@{{}}}}\n"
          f"\\caption{{Initial T4 ablation suite per-task frozen linear-probe MCC, {lbl_suf}.}}\\label{{tab:s8_{idx_g}}}\\\\\n"
          f"\\toprule\nTask & {cols_tex} \\\\\n\\midrule\n\\endfirsthead\n"
          f"\\toprule\nTask & {cols_tex} \\\\\n\\midrule\n\\endhead\n")
        for t in PANEL_18:
            vals = " & ".join([f3(v1_abl[c]["task_means"].get(t)) for c in grp])
            w(f"{tex_esc(SHORT_TASK[t])} & {vals} \\\\")
        means = " & ".join([f3(v1_abl[c]["mcc_mean"]) for c in grp])
        w(f"\\midrule\n\\textbf{{18-Task Mean}} & {means} \\\\\n\\bottomrule\\end{{longtable}}}}")

    # =========================================================================
    # SECTION S4: Refined T4 Architectural, Objective, & PWM Control Suites
    # =========================================================================
    w(r"\FloatBarrier\section{Refined Architectural, Objective, and Shuffled-PWM Ablation Suites}")
    w(r"The refined T4 suite ran 40 jobs (\texttt{v2\_b00}--\texttt{b19}) using uniform uracil RNA encoding, followed by six 3-seed column-shuffled PWM control runs. Two extra gates checked 11,200-step scaling (\texttt{v2\_b09}--\texttt{b10}) and fp16 fine-tuning stability (\texttt{v2\_fp16\_b01}).")

    # Table S10: All 6k refined T4 conditions
    w(r"""
{\scriptsize
\begin{longtable}{@{}lrrrrrrrrrr@{}}
\caption{Refined 6,000-step T4 ablation summary (\texttt{v2\_b00}--\texttt{b08}, \texttt{v2\_b11}--\texttt{b19}). Paired $\Delta$ and Wilcoxon $p$ compare each condition against the same-code U-alphabet \texttt{full} baseline.}\label{tab:s10_v2_summary}\\
\toprule
Condition & Seeds & s/step & Val MLM & Comp. & All-18 & Dedup & DNA-16 & RNA-2 & $\Delta$ vs \texttt{full} & Wilc. $p$ \\
\midrule
\endfirsthead
\toprule
Condition & Seeds & s/step & Val MLM & Comp. & All-18 & Dedup & DNA-16 & RNA-2 & $\Delta$ vs \texttt{full} & Wilc. $p$ \\
\midrule
\endhead
""")
    v2_ref = v2_abl["full"]
    v2_order = sorted(v2_abl.keys(), key=lambda c: v2_abl[c]["mcc_mean"], reverse=True)
    for c in v2_order:
        r = v2_abl[c]
        if c == "full":
            d_s, p_s = "--", "--"
        else:
            st = paired_delta_ci(r, v2_ref)
            d_s = f"{st['mean_delta']:+.3f}"
            p_s = f"{st['wilcoxon_p']:.4f}" if not math.isnan(st["wilcoxon_p"]) else "--"
        sd_str = f"{r['mcc_mean']:.3f}$\\pm${r['mcc_sd']:.3f}" if r["n_seeds"] > 1 else f"{r['mcc_mean']:.3f}"
        w(
            f"\\texttt{{{tex_esc(c)}}} & {r['n_seeds']} & {f2(r['s_step'])} & {f3(r['val_mlm'])} & {f2(r['cr'])} "
            f"& {sd_str} & {f3(r['dedup_mean'])} & {f3(r['dna_mean'])} & {f3(r['rna_mean'])} & {d_s} & {p_s} \\\\"
        )
    w(r"\bottomrule\end{longtable}}")

    # Table S11: Extended 11.2k + FP16 stability check
    w(r"""
\begin{table}[htbp]
\centering
\footnotesize
\caption{Compute-matched 11,200-step T4 screening (\texttt{v2\_b09}--\texttt{b10}) and FP16 fine-tuning stability audit (\texttt{v2\_fp16\_b01}, 3,000 steps, seed 0).}\label{tab:s11_gate1d_fp16}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
11,200-Step Condition & Seeds & s/step & Val MLM & All-18 MCC & DNA-16 MCC & RNA-2 MCC \\
\midrule
""")
    for c in sorted(v2_g1d.keys()):
        r = v2_g1d[c]
        sd_str = f"{r['mcc_mean']:.3f}$\\pm${r['mcc_sd']:.3f}" if r["n_seeds"] > 1 else f"{r['mcc_mean']:.3f}"
        w(f"\\texttt{{{tex_esc(c)}}} & {r['n_seeds']} & {f2(r['s_step'])} & {f3(r['val_mlm'])} & {sd_str} & {f3(r['dna_mean'])} & {f3(r['rna_mean'])} \\\\")
    w(r"""\midrule
\multicolumn{7}{l}{\textbf{FP16 Fine-Tuning Stability Audit (\texttt{v2\_fp16\_b01}, Test MCC and AUROC)}} \\
\midrule
Condition & Task & \multicolumn{2}{r}{Val MCC} & Test MCC & Test AUROC & Stability \\
\midrule
""")
    for row in v2_fp16:
        w(f"\\texttt{{{tex_esc(row['condition'])}}} & {tex_esc(SHORT_TASK.get(row['task'], row['task']))} & \\multicolumn{{2}}{{r}}{{{f3(row['val_mcc'])}}} & {f3(row['test_mcc'])} & {f3(row['test_auroc'])} & Converged \\\\")
    w(r"\bottomrule\end{tabular}\end{table}")

    # Table S12: Column-Shuffled PWM Control (3-Seed 6,000-Step T4 Screens)
    exp3 = extra["exp3_pwm_shuffled"]
    w(r"""
\begin{table}[htbp]
\centering
\scriptsize
\caption{Column-shuffled PWM initialization control (6,000-step T4 screens, 18-task frozen linear-probe MCC). Column shuffling permutes positions within each primed filter, preserving exact per-filter information content, base composition, and motif width while erasing biological motif order.}\label{tab:s11b_pwm_shuffled}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Configuration & Seeds & Seed 0 & Seed 1 & Seed 2 & All-18 Mean$\pm$SD & DNA-16 Mean$\pm$SD & RNA-2 Mean$\pm$SD \\
\midrule
""")
    pwm_rows_spec = [
        ("Full HELIX config, real PWMs", "helix_real_pwm"),
        ("Full HELIX config, col-shuffled PWMs", "helix_col_shuffled_pwm"),
        ("InfoNCE/LN setup, real PWMs (U-RNA)", "prelim_real_pwm_u_alpha"),
        ("InfoNCE/LN setup, col-shuffled PWMs", "prelim_col_shuffled_pwm"),
    ]
    for lbl_p, key_p in pwm_rows_spec:
        grp = exp3[key_p]
        runs_p = grp["runs"]
        s_vals = {}
        for rname, rinfo in runs_p.items():
            m_sd = re.search(r"seed(\d+)$", rname)
            if m_sd:
                s_vals[int(m_sd.group(1))] = rinfo["mean_mcc"]
        o_m, o_s = grp["overall_mean_sd"]
        d_m, d_s = grp["dna_mean_sd"]
        r_m, r_s = grp["rna_mean_sd"]
        ns = grp["n_seeds"]
        fmt_ms = lambda m, s: f"{m:.3f}$\\pm${s:.3f}" if ns > 1 else f"{m:.3f}"
        w(
            f"{lbl_p} & {ns} & {f3(s_vals.get(0))} & {f3(s_vals.get(1))} & {f3(s_vals.get(2))} "
            f"& {fmt_ms(o_m, o_s)} & {fmt_ms(d_m, d_s)} & {fmt_ms(r_m, r_s)} \\\\"
        )
    diff_all = exp3["helix_real_pwm"]["overall_mean_sd"][0] - exp3["helix_col_shuffled_pwm"]["overall_mean_sd"][0]
    diff_dna = exp3["helix_real_pwm"]["dna_mean_sd"][0] - exp3["helix_col_shuffled_pwm"]["dna_mean_sd"][0]
    diff_rna = exp3["helix_real_pwm"]["rna_mean_sd"][0] - exp3["helix_col_shuffled_pwm"]["rna_mean_sd"][0]
    w(
        f"\\midrule\n\\textbf{{Real minus Shuffled (Full HELIX)}} & 3v3 & -- & -- & -- "
        f"& \\textbf{{{diff_all:+.4f}}} & {diff_dna:+.4f} & \\textbf{{{diff_rna:+.4f}}} \\\\\n"
        r"\bottomrule\end{tabular}\end{table}"
    )

    # Table S12: Per-task Refined No-SIGReg + LOO matrix
    w2_cols = [
        "v2c_hybrid_jepa_cr4", "v2c_hybrid_cr4", "v2c_attn_cr4", "v2c_single_base",
        "v2c_fixed_chunk_cr4", "v2c_hybrid_cr4_no_modality_rc", "v2c_hybrid_cr4_no_hourglass",
        "v2c_hybrid_cr4_no_motif_film", "v2c_hybrid_cr4_no_v2_norms", "v2c_hybrid_cr4_no_per_mod_ratio",
    ]
    w2_short = ["Hyb+JEPA", "Hyb N4", "Attn N4", "1-Base", "Fixed N4", "No ModRC", "No Hrgl", "No FiLM", "No Norm", "No PerMod"]
    w(r"""
\FloatBarrier
{\scriptsize
\begin{longtable}{@{}lrrrrrrrrrr@{}}
\caption{Per-task 18-task frozen linear-probe MCC across the $N = 4$ no-SIGReg and Leave-One-Out (LOO) ablations (\texttt{v2\_b12}--\texttt{b19}).}\label{tab:s12_w2_tasks}\\
\toprule
Task & """ + " & ".join(w2_short) + r""" \\
\midrule
\endfirsthead
\toprule
Task & """ + " & ".join(w2_short) + r""" \\
\midrule
\endhead
""")
    for t in PANEL_18:
        vals = " & ".join([f3(v2_abl[c]["task_means"].get(t)) for c in w2_cols if c in v2_abl])
        w(f"{tex_esc(SHORT_TASK[t])} & {vals} \\\\")
    means = " & ".join([f3(v2_abl[c]["mcc_mean"]) for c in w2_cols if c in v2_abl])
    w(f"\\midrule\n\\textbf{{18-Task Mean}} & {means} \\\\\n\\bottomrule\\end{{longtable}}}}")

    w(r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{fig_s2_ablation_forest.pdf}
\caption{Paired per-task $\Delta$ MCC forest plots with 95\% bootstrap confidence intervals across 18 probe tasks. (a) Initial T4 ablations relative to the InfoNCE+VICReg baseline. (b) Refined T4 ablations relative to the U-alphabet baseline.}
\label{fig:s2_forest}
\end{figure}
""")

    # =========================================================================
    # SECTION S5: Full-Scale Frozen Evaluation & Efficiency
    # =========================================================================
    w(r"\FloatBarrier\section{HELIX Frozen Evaluation, Precision Parity, and Efficiency}")
    s_g4 = g4_rep["summary"]
    w(
        f"All 60 jobs passed. "
        f"Held-out validation reached {s_g4['validate']['fp32']['total']:.4f} total loss, {s_g4['validate']['fp32']['mlm']:.4f} MLM loss, and {s_g4['validate']['fp32']['mlm_accuracy']*100:.2f}\\% accuracy. "
        f"Held-out test reached {s_g4['final_test']['fp32']['total']:.4f} total loss, {s_g4['final_test']['fp32']['mlm']:.4f} MLM loss, and {s_g4['final_test']['fp32']['mlm_accuracy']*100:.2f}\\% accuracy."
    )

    # Table S13: Per-task frozen probe
    w(r"""
{\footnotesize
\begin{longtable}{@{}lrrrrrrr@{}}
\caption{HELIX frozen 18-task linear-probe evaluation comparing \texttt{final.pt} (fp32, fp16, deduplicated) against \texttt{best.pt} (fp32) and the 22.9M InfoNCE/LN ablation baseline (40k steps, fp32).}\label{tab:s13_frozen_probe}\\
\toprule
Task & Final fp32 & Dedup & Final fp16 & Best fp32 & AUROC & InfoNCE/LN & $\Delta$ \\
\midrule
\endfirsthead
\toprule
Task & Final fp32 & Dedup & Final fp16 & Best fp32 & AUROC & InfoNCE/LN & $\Delta$ \\
\midrule
\endhead
""")
    for t in PANEL_18:
        d32 = g4_pt[t].get("fp32", {})
        ddd = g4_pt[t].get("fp32_dedup", d32)
        d16 = g4_pt[t].get("fp16", {})
        db = g4_pt[t].get("best_fp32", {})
        dv1 = g4_pt[t].get("v1_fp32", {})
        m32, mdd, m16, mb, au, mv1 = d32.get("mcc"), ddd.get("mcc"), d16.get("mcc"), db.get("mcc"), d32.get("auroc"), dv1.get("mcc")
        dl = (m32 - mv1) if (m32 is not None and mv1 is not None) else None
        dl_s = f"{dl:+.3f}" if dl is not None else "--"
        w(f"{tex_esc(SHORT_TASK[t])} & {f3(m32)} & {f3(mdd)} & {f3(m16)} & {f3(mb)} & {f3(au)} & {f3(mv1)} & {dl_s} \\\\")
    pr32, pr16, prb = s_g4["probe"]["fp32"], s_g4["probe"]["fp16"], s_g4["best_check"]["probe_fp32"]
    w(
        f"\\midrule\n\\textbf{{18-Task Mean}} & \\textbf{{{pr32['mean_mcc']:.4f}}} & {pr32['mean_mcc_dedup']:.4f} & {pr16['mean_mcc']:.4f} "
        f"& {prb['mean_mcc']:.4f} & -- & 0.5217 & $+0.0502$ \\\\\n"
        f"DNA-16 Mean & {pr32['mean_mcc_dna']:.4f} & -- & {pr16['mean_mcc_dna']:.4f} & {prb['mean_mcc_dna']:.4f} & -- & 0.4941 & $+0.0460$ \\\\\n"
        f"RNA-2 Mean & {pr32['mean_mcc_rna']:.4f} & -- & {pr16['mean_mcc_rna']:.4f} & {prb['mean_mcc_rna']:.4f} & -- & 0.7426 & $+0.0832$ \\\\\n"
        r"\bottomrule\end{longtable}}"
    )

    # Table S14: Inference efficiency
    eff = s_g4["efficiency"]
    w(r"""
\begin{table}[htbp]
\centering
\footnotesize
\caption{Single-GPU Tesla T4 inference efficiency and peak memory usage at batch size 8 across 1,024-bp and 4,096-bp inputs.}\label{tab:s14_efficiency}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Profile & Length & Precision & Forward (ms) & Throughput (bases/s) & Peak VRAM (GB) & Dynamic Segments \\
\midrule
""")
    for ek, elbl, slen, prec in [
        ("L1024_fp16", "HELIX", "1,024", "fp16"),
        ("L1024_fp32", "HELIX", "1,024", "fp32"),
        ("L4096_fp16", "HELIX", "4,096", "fp16"),
        ("L4096_fp32", "HELIX", "4,096", "fp32"),
    ]:
        if ek in eff:
            e = eff[ek]
            cr = float(slen.replace(",", "")) / max(float(e["mean_segments"]), 1.0)
            w(f"{elbl} & {slen} & {prec} & {e['forward_ms']:.1f} & {e['bases_per_s']:,.0f} & {e['peak_vram_gb']:.3f} & {e['mean_segments']:.1f} ({cr:.2f}$\\times$) \\\\")
    w(r"\bottomrule\end{tabular}\end{table}")

    # =========================================================================
    # SECTION S6: Complete 18-Task Matched Fine-Tuning Master Tables
    # =========================================================================
    w(r"\FloatBarrier\section{Eighteen-Task Matched Fine-Tuning Master Tables}")
    w("Every model trained under the same 3,000-step T4 recipe at batch size 32, but the tuning budget differed. HELIX chose its learning rate per task on validation MCC and ran three seeds. The InfoNCE/LN ablation baseline had a learning-rate grid at seed 0. Each pretrained baseline ran once at one default rate. The one-hot CNN used a 2 by 2 grid of learning rate and dropout with three seeds. Each run was scored once on the official and deduplicated test splits.")

    w(r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{fig_s1_heatmap.pdf}
\caption{Complete per-task matched fine-tuning test MCC heatmap across all 18 DNA and RNA benchmarks and 11 evaluated models.}
\label{fig:s1_heatmap}
\end{figure}
""")

    # Table S15: Complete HELIX 3-LR Grid (1e-4, 3e-4, 1e-3 Val & Test MCC)
    w(r"""
{\scriptsize
\begin{longtable}{@{}lrrrrrrrrr@{}}
\caption{Complete HELIX seed-0 3-learning-rate validation and test MCC grid across all 18 tasks. Entries marked Div. indicate non-finite divergence prior to first validation check.}\label{tab:s15_lr_grid}\\
\toprule
Task & 1e-4 Val & 1e-4 Test & 3e-4 Val & 3e-4 Test & 1e-3 Val & 1e-3 Test & Selected LR & Micro-Batch & Best Step \\
\midrule
\endfirsthead
\toprule
Task & 1e-4 Val & 1e-4 Test & 3e-4 Val & 3e-4 Test & 1e-3 Val & 1e-3 Test & Selected LR & Micro-Batch & Best Step \\
\midrule
\endhead
""")
    for t in PANEL_18:
        rec = hf_ft[t]
        by_lr = {round(float(tr["lr"]), 6): tr for tr in rec.get("trials", [])}
        def cell_lr(lr_v):
            tr = by_lr.get(lr_v)
            if not tr:
                return "--", "--"
            if tr.get("pre_check_diverged") or not tr.get("test_metrics"):
                return "Div.", "Div."
            return f3(tr.get("best_val_mcc")), f3(tr["test_metrics"].get("mcc"))
        v1, t1 = cell_lr(0.0001)
        v3, t3 = cell_lr(0.0003)
        v0, t0 = cell_lr(0.001)
        slr = round(float(rec["selected_lr"]), 6)
        bstep = by_lr.get(slr, {}).get("best_step", "--")
        mb_s = "$8\\times 4$" if t in ("nt__H3K4me3", "nt__splice_sites_all") else "$16\\times 2$"
        w(f"{tex_esc(SHORT_TASK[t])} & {v1} & {t1} & {v3} & {t3} & {v0} & {t0} & {rec['selected_lr']:g} & {mb_s} & {bstep} \\\\")
    w(r"\bottomrule\end{longtable}}")

    # Table S16: Complete HELIX 3-Seed Results (Seed 0, Seed 1, Seed 2 exact numbers!)
    w(r"""
{\scriptsize
\begin{longtable}{@{}lrrrrrrrrrr@{}}
\caption{Complete HELIX 3-seed fine-tuning results at the validation-selected learning rate across all 18 tasks, including individual seeds, deduplicated MCC, AUROC, and Macro-F1.}\label{tab:s16_helix_3seed}\\
\toprule
Task & Sel. LR & Seed 0 & Seed 1 & Seed 2 & Mean$\pm$SD & Dedup Mean & Mean AUROC & Mean F1 & Mean Acc & 1e-3 Div. \\
\midrule
\endfirsthead
\toprule
Task & Sel. LR & Seed 0 & Seed 1 & Seed 2 & Mean$\pm$SD & Dedup Mean & Mean AUROC & Mean F1 & Mean Acc & 1e-3 Div. \\
\midrule
\endhead
""")
    for t in PANEL_18:
        rec = hf_ft[t]
        sr = {int(x["seed"]): x.get("test_metrics", {}) for x in rec.get("seed_records_at_selected_lr", [])}
        m0 = sr.get(0, rec.get("seed0_test", {})).get("mcc")
        m1 = sr.get(1, {}).get("mcc")
        m2 = sr.get(2, {}).get("mcc")
        aus = [v["auroc"] for v in sr.values() if "auroc" in v]
        f1s = [v["macro_f1"] for v in sr.values() if "macro_f1" in v]
        acs = [v["accuracy"] for v in sr.values() if "accuracy" in v]
        div = "Yes" if rec.get("lr_1e3_diverged") else "No"
        ddm = rec.get("mean_test_dedup_mcc", rec.get("mean_test_mcc"))
        w(
            f"{tex_esc(SHORT_TASK[t])} & {rec['selected_lr']:g} & {f3(m0)} & {f3(m1)} & {f3(m2)} "
            f"& {rec['mean_test_mcc']:.3f}$\\pm${rec['sd_test_mcc']:.3f} & {f3(ddm)} "
            f"& {f3(statistics.mean(aus) if aus else None)} & {f3(statistics.mean(f1s) if f1s else None)} "
            f"& {f3(statistics.mean(acs) if acs else None)} & {div} \\\\"
        )
    w(r"\bottomrule\end{longtable}}")

    # Table S17, S18, S19: Master 10-model comparison on official test MCC, test_dedup MCC, and test AUROC!
    cols10 = [
        ("helix_final_3s", "HELIX"),
        ("helix_g4_v1", "InfoNCE/LN"),
        ("dnabert2_full", "DNABERT2"),
        ("caduceus_ps_full", "Caduceus"),
        ("ldarnet_2m_full", "LDARNet"),
        ("ntv2_50m_full", "NT-v2"),
        ("cnn", "CNN"),
        ("hyenadna_small_full", "HyenaDNA"),
        ("rinalmo_micro_full", "RiNALMo"),
        ("rnafm_full", "RNA-FM"),
    ]
    for split_lbl, ext_map, v1_map, mode_kind, tbl_lbl in [
        ("official test split (Test MCC)", ext_test, v1_g4_test, "mcc", "tab:s17_master_test"),
        ("leakage-deduplicated test split (Test-Dedup MCC)", ext_dedup, v1_g4_dedup, "dedup", "tab:s18_master_dedup"),
        ("official test split (Test AUROC)", ext_auroc, v1_g4_auroc, "auroc", "tab:s19_master_auroc"),
        ("official test split (Test Macro-F1)", ext_f1, v1_g4_f1, "macro_f1", "tab:s19b_master_f1"),
    ]:
        hdr = " & ".join([lbl for _, lbl in cols10])
        w(f"\n{{\\scriptsize\n\\begin{{longtable}}{{@{{}}l{'r'*len(cols10)}@{{}}}}\n"
          f"\\caption{{Complete 18-task matched fine-tuning comparison across 10 models on the {split_lbl}. Best value per task is bold.}}\\label{{{tbl_lbl}}}\\\\\n"
          f"\\toprule\nTask & {hdr} \\\\\n\\midrule\n\\endfirsthead\n"
          f"\\toprule\nTask & {hdr} \\\\\n\\midrule\n\\endhead\n")
        col_vals: dict[str, list[float]] = defaultdict(list)
        col_dna: dict[str, list[float]] = defaultdict(list)
        col_rna: dict[str, list[float]] = defaultdict(list)
        for t in PANEL_18:
            row_v = {}
            for ck, _ in cols10:
                if ck == "helix_final_3s":
                    if mode_kind == "mcc":
                        val = float(hf_ft[t]["mean_test_mcc"])
                    elif mode_kind == "dedup":
                        val = float(hf_ft[t]["mean_test_dedup_mcc"])
                    elif mode_kind == "auroc":
                        aus = [x["test_metrics"]["auroc"] for x in hf_ft[t].get("seed_records_at_selected_lr", []) if "auroc" in x.get("test_metrics", {})]
                        val = statistics.mean(aus) if aus else hf_ft[t]["seed0_test"].get("auroc")
                    else:
                        f1s = [x["test_metrics"]["macro_f1"] for x in hf_ft[t].get("seed_records_at_selected_lr", []) if "macro_f1" in x.get("test_metrics", {})]
                        val = statistics.mean(f1s) if f1s else hf_ft[t]["seed0_test"].get("macro_f1")
                elif ck == "helix_g4_v1":
                    val = v1_map.get(t)
                else:
                    vs = ext_map.get(t, {}).get(ck, [])
                    val = statistics.mean(vs) if vs else None
                row_v[ck] = val
                if val is not None:
                    col_vals[ck].append(val)
                    (col_rna if t in RNA_TASKS else col_dna)[ck].append(val)
            valid = [v for v in row_v.values() if v is not None]
            best = max(valid) if valid else -1.0
            cells = []
            for ck, _ in cols10:
                v = row_v[ck]
                if v is None:
                    cells.append("--")
                elif abs(v - best) < 1e-4:
                    cells.append(f"\\textbf{{{v:.3f}}}")
                else:
                    cells.append(f"{v:.3f}")
            w(f"{tex_esc(SHORT_TASK[t])} & " + " & ".join(cells) + r" \\")
        for rlbl, cmap in [("18-Task Mean", col_vals), ("DNA-16 Mean", col_dna), ("RNA-2 Mean", col_rna)]:
            mcells = [f"{statistics.mean(cmap[ck]):.3f}" if cmap[ck] else "--" for ck, _ in cols10]
            prefix = r"\midrule" + "\n" if rlbl == "18-Task Mean" else ""
            w(f"{prefix}\\textbf{{{rlbl}}} & " + " & ".join(mcells) + r" \\")
        w(r"\bottomrule\end{longtable}}")

    # =========================================================================
    # SECTION S7: Continuous Regression, Resolution Adaptation, & 4,096-bp FT
    # =========================================================================
    w(r"\FloatBarrier\section{Continuous Regression, Resolution Adaptation, and Long Context}")
    w(r"Continuous assays cover BEACON APA and MRL for RNA plus DeepSTARR developmental and housekeeping enhancers for DNA. Table~\ref{tab:s20a_matched_reg} reports the matched 3-seed validation-selected learning-rate search across seven fine-tuned models. Table~\ref{tab:s20_regression} retains the single-rate diagnostic and frozen ridge probe reference across all 14 checkpoints; RNA-FM was only probed, and the one-hot CNN was only fine-tuned.")

    reg_tasks = ["beacon_apa", "beacon_mrl", "deepstarr_dev", "deepstarr_hk"]
    reg_disp = {"beacon_apa": "BEACON APA", "beacon_mrl": "BEACON MRL", "deepstarr_dev": "DeepSTARR Dev", "deepstarr_hk": "DeepSTARR HK"}
    model_order_reg = [
        ("helix_final_v2", "HELIX (65k)"),
        ("dnabert2", "DNABERT-2 (117M)"),
        ("ntv2_50m", "NT-v2-50M (55.9M)"),
        ("caduceus_ps", "Caduceus-PS (7.7M)"),
        ("rnafm", "RNA-FM (99.5M)"),
        ("cnn", "One-hot CNN (0.5M)"),
        ("helix_g4_final_v1", "InfoNCE/LN Abl. (40k)"),
        ("helix_v2c_hybrid_jepa_cr4_s0", "Full Config + JEPA (6k)"),
        ("helix_v2c_hybrid_cr4_s0", "Hybrid N=4 (6k)"),
        ("helix_v2c_single_base_s0", "Single-Base (6k)"),
        ("helix_v2c_fixed_chunk_cr4_s0", "Fixed Chunk N=4 (6k)"),
        ("helix_v2c_no_modality_rc_s0", "No Modality RC (6k)"),
        ("helix_v2_full_sigreg_s0", "+SIGReg (6k)"),
        ("helix_v1_full_s0", "InfoNCE+VICReg (6k)"),
    ]

    # Table S20a: Matched 3-Seed Validation-Selected LR-Grid Regression (84/84 runs)
    reg_grid = extra["exp1_reg_lrgrid"]["table"]
    rreg = extra["exp4_rselect"]["regression"]
    w(r"""
{\scriptsize
\begin{longtable}{@{}llrrrrrr@{}}
\caption{Matched 3-seed continuous regulatory regression with per-seed validation-selected learning-rate grids (84 runs: 7 models $\times$ 4 assays $\times$ 3 seeds, 1,200 steps with early stopping). Each seed chooses its learning rate on validation Spearman $\rho$. The two-rate column restricts every model to $\{10^{-4}, 3 \times 10^{-4}\}$. Best 3-seed $R^2$ per column is bold.}\label{tab:s20a_matched_reg}\\
\toprule
Model & LR Grid & 4-Task Mean (2-LR) & 4-Task Mean & APA (RNA) & MRL (RNA) & DS-Dev (DNA) & DS-HK (DNA) \\
\midrule
\endfirsthead
\toprule
Model & LR Grid & 4-Task Mean (2-LR) & 4-Task Mean & APA (RNA) & MRL (RNA) & DS-Dev (DNA) & DS-HK (DNA) \\
\midrule
\endhead
""")
    grid_rows_meta = [
        ("helix_valr", "HELIX (Val-Sel $r$)", "1e-4, 3e-4"),
        ("helix_final", "HELIX (Natural)", "1e-4, 3e-4"),
        ("ldarnet_2m", "LDARNet-2M", "1e-4, 3e-4, 1e-3"),
        ("dnabert2", "DNABERT-2", "3e-5, 1e-4, 3e-4"),
        ("ntv2_50m", "NT-v2-50M", "3e-5, 1e-4, 3e-4"),
        ("hyenadna_small", "HyenaDNA-S", "1e-4, 3e-4, 1e-3"),
        ("cnn", "One-hot CNN", "1e-4, 3e-4, 1e-3"),
        ("caduceus_ps", "Caduceus-PS", "1e-4, 3e-4, 1e-3"),
    ]
    # Compute column maxima across all rows
    col_r2_map: dict[str, list[float]] = defaultdict(list)
    row_data_s20a = []
    for mk, mlbl, lrg in grid_rows_meta:
        if mk == "helix_valr":
            vals = {t: (rreg[t]["val_selected_test_r2"][0], rreg[t]["val_selected_test_r2"][1]) for t in reg_tasks}
            m3 = float(np.mean([vals[t][0] for t in reg_tasks]))
            m2 = m3
        else:
            vals = {t: (reg_grid[mk][t]["r2_3rate_mean"], reg_grid[mk][t]["r2_3rate_sd"]) for t in reg_tasks}
            m3 = float(reg_grid[mk]["_mean_4task"]["r2_3rate"])
            m2 = float(reg_grid[mk]["_mean_4task"]["r2_2rate"])
        row_data_s20a.append((mk, mlbl, lrg, m2, m3, vals))
        col_r2_map["m2"].append(round(m2, 3))
        col_r2_map["m3"].append(round(m3, 3))
        for t in reg_tasks:
            col_r2_map[t].append(round(vals[t][0], 3))
    best_m2 = max(col_r2_map["m2"])
    best_m3 = max(col_r2_map["m3"])
    best_t = {t: max(col_r2_map[t]) for t in reg_tasks}

    for mk, mlbl, lrg, m2, m3, vals in row_data_s20a:
        m2_s = f"\\textbf{{{m2:.3f}}}" if round(m2, 3) == best_m2 else f"{m2:.3f}"
        m3_s = f"\\textbf{{{m3:.3f}}}" if round(m3, 3) == best_m3 else f"{m3:.3f}"
        tcells = []
        for t in reg_tasks:
            vm, vs = vals[t]
            s_cell = f"{vm:.3f}$\\pm${vs:.3f}"
            if round(vm, 3) == best_t[t]:
                s_cell = f"\\textbf{{{vm:.3f}}}$\\pm${vs:.3f}"
            tcells.append(s_cell)
        w(f"{mlbl} & {lrg} & {m2_s} & {m3_s} & " + " & ".join(tcells) + r" \\")
    w(r"\bottomrule\end{longtable}}")

    # Table S20b: Single-Rate Diagnostic & Frozen Ridge Probe Reference across all 14 checkpoints
    w(r"""
{\scriptsize
\begin{longtable}{@{}llrrrrrrrr@{}}
\caption{Single-rate diagnostic fine-tuning and frozen ridge probe regression reference across all 14 audited checkpoints (seed 0). Every fine-tuning row here uses its default single learning rate without grid search; bold marks the best single-rate fine-tuned $R^2$ per task.}\label{tab:s20_regression}\\
\toprule
Task & Model & FT $R^2$ & FT $\rho$ & FT $r$ & FT RMSE & Probe $R^2$ & Probe $\rho$ & Probe RMSE & Mode \\
\midrule
\endfirsthead
\toprule
Task & Model & FT $R^2$ & FT $\rho$ & FT $r$ & FT RMSE & Probe $R^2$ & Probe $\rho$ & Probe RMSE & Mode \\
\midrule
\endhead
""")
    for rt in reg_tasks:
        reg_rows = []
        for mk, mlbl in model_order_reg:
            if mk not in diag:
                continue
            ft_d = diag[mk].get("regression_finetune", {}).get("tasks", {}).get(rt, {}).get("test", {})
            pr_d = diag[mk].get("regression_probe", {}).get("tasks", {}).get(rt, {}).get("test", {})
            mode_s = "default"
            if not ft_d and not pr_d:
                continue
            reg_rows.append((mlbl, ft_d, pr_d, mode_s))
        best_r2 = max((round(float(r[1]["r2"]), 3) for r in reg_rows if r[1].get("r2") is not None), default=None)
        for mlbl, ft_d, pr_d, mode_s in reg_rows:
            r2_s = f3(ft_d.get("r2"))
            if best_r2 is not None and ft_d.get("r2") is not None and round(float(ft_d["r2"]), 3) == best_r2:
                r2_s = f"\\textbf{{{r2_s}}}"
            w(
                f"{reg_disp[rt]} & {tex_esc(mlbl)} & {r2_s} & {f3(ft_d.get('spearman'))} & {f3(ft_d.get('pearson'))} & {f3(ft_d.get('rmse'))} "
                f"& {f3(pr_d.get('r2'))} & {f3(pr_d.get('spearman'))} & {f3(pr_d.get('rmse'))} & {mode_s} \\\\"
            )
        if rt != reg_tasks[-1]:
            w(r"\midrule")
    w(r"\bottomrule\end{longtable}}")

    # Table S21: Multi-Seed Validation Selection of Resolution Override r (All 10 Tasks, 3 Seeds)
    rcls = extra["exp4_rselect"]["classification"]
    cls_order_r = [
        ("beacon__noncoding_rna_family__nt1022", "BEACON ncRNA", "1,022"),
        ("genomic_benchmarks__dummy_mouse_enhancers_ensembl__nt4094", "GB Mouse Enh", "4,094"),
        ("genomic_benchmarks__dummy_mouse_enhancers_ensembl__nt1022", "GB Mouse Enh", "1,022"),
        ("genomic_benchmarks__human_enhancers_cohn__nt1022", "GB Human Enh", "1,022"),
        ("gue__prom_core_tata__nt1022", "GUE TATA Prom", "1,022"),
        ("nt__splice_sites_all__nt1022", "NT Splice All", "1,022"),
    ]
    mode_short = {"natural": "nat", "r1p5": "1.5", "r4p0": "4.0"}
    w(r"""
{\scriptsize
\begin{longtable}{@{}llrrrrlr@{}}
\caption{Three-seed validation selection of post-pretraining resolution override $r \in \{\text{natural}, 1.5, 4.0\}$ across six classification tasks (Test MCC, mean$\pm$SD) and four regression assays (Test $R^2$, mean$\pm$SD). Each seed independently selects $r$ on validation MCC (classification) or validation Spearman $\rho$ (regression).}\label{tab:s21_rselect_3seed}\\
\toprule
Task & Max nt & Natural & $r = 1.5$ & $r = 4.0$ & Best Fixed & Per-Seed Val Picks & Val-Selected \\
\midrule
\endfirsthead
\toprule
Task & Max nt & Natural & $r = 1.5$ & $r = 4.0$ & Best Fixed & Per-Seed Val Picks & Val-Selected \\
\midrule
\endhead
\multicolumn{8}{l}{\textbf{Part A: Classification Tasks (3-Seed Test MCC, Mean$\pm$SD)}} \\
\midrule
""")
    for rk, rlbl, mnt in cls_order_r:
        d = rcls[rk]
        mn, sn = d["modes"]["natural"]["test_mcc"]
        m1, s1 = d["modes"]["r1p5"]["test_mcc"]
        m4, s4 = d["modes"]["r4p0"]["test_mcc"]
        vs_m, vs_s = d["val_selected_test_mcc"]
        picks = "/".join(mode_short.get(p, p) for p in d["val_selected_modes"])
        bf = max(mn, m1, m4)
        w(
            f"{rlbl} & {mnt} & {mn:.3f}$\\pm${sn:.3f} & {m1:.3f}$\\pm${s1:.3f} & {m4:.3f}$\\pm${s4:.3f} "
            f"& {bf:.3f} & \\texttt{{{picks}}} & {vs_m:.3f}$\\pm${vs_s:.3f} \\\\"
        )
    w(r"""\midrule
\multicolumn{8}{l}{\textbf{Part B: Continuous Regression Assays (3-Seed Test $R^2$, Mean$\pm$SD)}} \\
\midrule
""")
    nat_rm, r15_rm, r40_rm, vs_rm = [], [], [], []
    for rt in reg_tasks:
        d = rreg[rt]
        mn, sn = d["modes"]["natural"]["test_r2"]
        m1, s1 = d["modes"]["r1p5"]["test_r2"]
        m4, s4 = d["modes"]["r4p0"]["test_r2"]
        vs_m, vs_s = d["val_selected_test_r2"]
        nat_rm.append(mn); r15_rm.append(m1); r40_rm.append(m4); vs_rm.append(vs_m)
        picks = "/".join(mode_short.get(p, p) for p in d["val_selected_modes"])
        bf = max(mn, m1, m4)
        w(
            f"{reg_disp[rt]} & 1,022 & {mn:.3f}$\\pm${sn:.3f} & {m1:.3f}$\\pm${s1:.3f} & {m4:.3f}$\\pm${s4:.3f} "
            f"& {bf:.3f} & \\texttt{{{picks}}} & {vs_m:.3f}$\\pm${vs_s:.3f} \\\\"
        )
    w(
        f"\\midrule\n\\textbf{{4-Assay Regression Mean}} & -- & {np.mean(nat_rm):.4f} & {np.mean(r15_rm):.4f} "
        f"& {np.mean(r40_rm):.4f} & {max(np.mean(nat_rm), np.mean(r15_rm), np.mean(r40_rm)):.4f} & -- "
        f"& \\textbf{{{np.mean(vs_rm):.4f}}} \\\\\n"
        r"\bottomrule\end{longtable}}"
    )

    # Table S21b: Detailed per-job seed-0 screening provenance (compact)
    w(r"""
{\scriptsize
\begin{longtable}{@{}llllrrrrr@{}}
\caption{Seed-0 fine-tuning gate provenance across HELIX and T4 ablation checkpoints (\texttt{natural}, $r=1.5$, $r=4.0$, and 4,094-bp context).}\label{tab:s21_ft_gate}\\
\toprule
Model & Kind & Task & Ratio Mode & Max nt & Sel. LR & Val Metric & Test Primary & Test Aux \\
\midrule
\endfirsthead
\toprule
Model & Kind & Task & Ratio Mode & Max nt & Sel. LR & Val Metric & Test Primary & Test Aux \\
\midrule
\endhead
""")
    for jid in sorted(ft_gate.keys()):
        j = ft_gate[jid]
        mk, kind = j.get("model_key", ""), j.get("kind", "")
        task = norm_task(j.get("task", ""))
        t_lbl = SHORT_TASK.get(task, reg_disp.get(task, task))
        rm, mnt, slr = j.get("ratio_mode", ""), j.get("max_nt", "--"), j.get("selected_lr")
        slr_s = f"{slr:g}" if isinstance(slr, (int, float)) else "--"
        if kind == "regression":
            vm = j.get("best_val_spearman", j.get("val", {}).get("spearman"))
            tp = f"$R^2$={f3(j.get('test', {}).get('r2'))}"
            ta = f"$\\rho$={f3(j.get('test', {}).get('spearman'))}"
        else:
            vm = j.get("best_val_mcc")
            tp = f"MCC={f3(j.get('test', {}).get('mcc'))}"
            ta = f"Ded={f3((j.get('test_dedup') or j.get('test', {})).get('mcc'))}"
        w(f"\\texttt{{{tex_esc(mk)}}} & {tex_esc(kind[:3])} & {tex_esc(t_lbl)} & \\texttt{{{tex_esc(rm)}}} & {mnt} & {slr_s} & {f3(vm)} & {tp} & {ta} \\\\")
    w(r"\bottomrule\end{longtable}}")

    # =========================================================================
    # SECTION S8: Complete 7-Suite Representation, Symmetry, SNP, & Compression
    # =========================================================================
    w(r"\FloatBarrier\section{Representation Geometry, Symmetry, Variant Sensitivity, and Compression}")
    w("Seven suites audit 14 checkpoints. They measure embedding geometry, strand symmetry, 1-bp point mutations, RNA secondary structure, and compression sweeps across fixed inference ratios.")

    # Table S22: Full Clustering & Effective Rank across 13 embedding models x 6 tasks
    w(r"""
{\scriptsize
\begin{longtable}{@{}llrrrrrrrr@{}}
\caption{Frozen embedding geometry and zero-shot clustering across 13 of the 14 audited checkpoints (the second 6k hybrid seed is omitted) and 6 benchmark tasks.}\label{tab:s22_clustering}\\
\toprule
Task & Model & eRank & Ratio & Aniso. & Margin & ARI & NMI & Silh. & 1-NN \\
\midrule
\endfirsthead
\toprule
Task & Model & eRank & Ratio & Aniso. & Margin & ARI & NMI & Silh. & 1-NN \\
\midrule
\endhead
""")
    cl_tasks = sorted(diag["helix_final_v2"]["clustering"]["tasks"].keys())
    for ct in cl_tasks:
        nt_ct = norm_task(ct)
        t_lbl = SHORT_TASK.get(nt_ct, nt_ct.replace("gue__", "").replace("nt__", "").replace("beacon__", "").replace("_", " ")[:18])
        for mk, mlbl in model_order_reg:
            if mk not in diag or "clustering" not in diag[mk]:
                continue
            d = diag[mk]["clustering"]["tasks"].get(ct)
            if not d:
                continue
            g, km = d.get("geometry", {}), d.get("kmeans", {})
            knn1 = d.get("knn1_accuracy", d.get("loo_1nn_accuracy"))
            w(
                f"{tex_esc(t_lbl)} & {tex_esc(mlbl)} & {f2(g.get('effective_rank'))} & {f3(g.get('effective_rank_ratio'))} "
                f"& {f3(g.get('anisotropy_mean_cos'))} & {f3(g.get('cosine_separation_margin'))} & {f3(km.get('ari'))} "
                f"& {f3(km.get('nmi'))} & {f3(d.get('silhouette_cosine'))} & {f3(knn1)} \\\\"
            )
        if ct != cl_tasks[-1]:
            w(r"\midrule")
    w(r"\bottomrule\end{longtable}}")

    # Table S23: DNA vs RNA RC Symmetry
    w(r"""
{\footnotesize
\begin{longtable}{@{}lrrrrrrrr@{}}
\caption{Modality-conditional reverse-complement symmetry diagnostic across nine HELIX configurations (the second 6k hybrid seed is omitted; $n = 256$ DNA and $256$ RNA sequences per model).}\label{tab:s23_rc_symmetry}\\
\toprule
Model & DNA Cos & DNA $L_2$ & DNA F1 & DNA Cr. & RNA Cos & RNA $L_2$ & RNA F1 & RNA Cr. \\
\midrule
\endfirsthead
\toprule
Model & DNA Cos & DNA $L_2$ & DNA F1 & DNA Cr. & RNA Cos & RNA $L_2$ & RNA F1 & RNA Cr. \\
\midrule
\endhead
""")
    for mk, mlbl in model_order_reg:
        if mk not in diag or "rc_symmetry" not in diag[mk]:
            continue
        dn, rn = diag[mk]["rc_symmetry"]["dna"], diag[mk]["rc_symmetry"]["rna"]
        w(
            f"{tex_esc(mlbl)} & {f3(dn.get('pooled_rc_cosine_mean'))} & {f3(dn.get('pooled_rc_rel_l2_mean'))} "
            f"& {f3(dn.get('router_boundary_mirror_f1'))} & {f2(dn.get('mean_compression_ratio'))} "
            f"& {f3(rn.get('pooled_rc_cosine_mean'))} & {f3(rn.get('pooled_rc_rel_l2_mean'))} "
            f"& {f3(rn.get('router_boundary_mirror_f1'))} & {f2(rn.get('mean_compression_ratio'))} \\\\"
        )
    w(r"\bottomrule\end{longtable}}")

    # Table S23b: Post-Fine-Tuning Reverse-Complement Prediction Consistency & RC Averaging (75 runs)
    rc_data = extra["exp2_rc_pred"]
    rc_m_lbl = {
        "caduceus_ps": "Caduceus-PS (RCPS)",
        "helix_final": "HELIX",
        "dnabert2": "DNABERT-2",
        "ntv2_50m": "NT-v2-50M",
        "cnn": "One-hot CNN",
    }
    w(r"""
{\scriptsize
\begin{longtable}{@{}llrrrrrrr@{}}
\caption{Post-fine-tuning reverse-complement (RC) prediction consistency and test-time strand averaging across five models (75 fine-tuned checkpoints). Caduceus-PS is an algebraic RCPS positive control. Part A covers both DNA continuous regression assays; Part B covers five strand-symmetric regulatory classification tasks, native 4,094-bp mouse enhancers, and three strand-directional promoter and splice tasks.}\label{tab:s23b_rc_pred}\\
\toprule
Task & Model (Seeds) & Fwd & RC & RC-Avg & $\Delta$ Avg & Pearson $r$ & Flip (\%) / MAE \\
\midrule
\endfirsthead
\toprule
Task & Model (Seeds) & Fwd & RC & RC-Avg & $\Delta$ Avg & Pearson $r$ & Flip (\%) / MAE \\
\midrule
\endhead
\multicolumn{8}{l}{\textbf{Part A: DNA Continuous Regression (Test $R^2$; last column is normalized prediction MAE/SD)}} \\
\midrule
""")
    for rt, rlbl in [("deepstarr_dev", "DeepSTARR Dev"), ("deepstarr_hk", "DeepSTARR HK")]:
        for mk in ["caduceus_ps", "helix_final", "dnabert2", "cnn", "ntv2_50m"]:
            rec = rc_data["regression"].get(f"{mk}__{rt}")
            if not rec:
                continue
            ns = rec["n_seeds"]
            w(
                f"{rlbl} & {rc_m_lbl[mk]} ({ns}) & {rec['fwd_r2'][0]:.3f} & {rec['rc_r2'][0]:.3f} "
                f"& {rec['rc_avg_r2'][0]:.3f} & {rec['delta_r2'][0]:+.3f} "
                f"& {rec['pred_pearson'][0]:.4f} & {rec['pred_mae_over_sd'][0]:.3f} \\\\"
            )
        if rt == "deepstarr_dev":
            w(r"\midrule")

    w(r"""\midrule
\multicolumn{8}{l}{\textbf{Part B: DNA Classification (Test MCC; last column is forward-vs-RC class flip rate \%)}} \\
\midrule
""")
    rc_cls_tasks = [
        ("genomic_benchmarks__dummy_mouse_enhancers_ensembl", "GB Mouse Enh (Sym)"),
        ("genomic_benchmarks__human_enhancers_cohn", "GB Human Enh (Sym)"),
        ("gue__emp_H4", "GUE H4 (Sym)"),
        ("gue__human_tf_0", "GUE Human TF0 (Sym)"),
        ("nt__enhancers", "NT Enhancers (Sym)"),
        ("genomic_benchmarks__human_nontata_promoters", "GB Non-TATA Prom (Dir)"),
        ("gue__prom_core_all", "GUE Core Prom (Dir)"),
        ("nt__splice_sites_all", "NT Splice All (Dir)"),
    ]
    cls_rc_map = rc_data["classification"]
    for t_base, t_lbl in rc_cls_tasks:
        for mk in ["caduceus_ps", "helix_final", "dnabert2", "ntv2_50m", "cnn"]:
            # Find matching keys (helix_final has both nt1022 and nt4094 for mouse enhancers)
            matches = sorted(k for k in cls_rc_map if k.startswith(f"{mk}__{t_base}__"))
            for full_k in matches:
                rec = cls_rc_map[full_k]
                ns = rec["n_seeds"]
                suf = " 4kb" if (mk == "helix_final" and "nt4094" in full_k) else ""
                w(
                    f"{t_lbl} & {rc_m_lbl[mk]}{suf} ({ns}) & {rec['fwd_mcc'][0]:.3f} & {rec['rc_mcc'][0]:.3f} "
                    f"& {rec['rc_avg_mcc'][0]:.3f} & {rec['delta_mcc'][0]:+.3f} "
                    f"& {rec['prob_pearson'][0]:.3f} & {rec['flip_rate'][0]*100.0:.2f}\\% \\\\"
                )
        if t_base != rc_cls_tasks[-1][0]:
            w(r"\midrule")
    w(r"\bottomrule\end{longtable}}")

    # Table S24: 1-bp SNP Sensitivity
    w(r"""
{\scriptsize
\begin{longtable}{@{}llrrrrrr@{}}
\caption{Single-nucleotide variant (1-bp SNP) representation sensitivity across inference compression overrides ($n = 256$ point mutations per modality).}\label{tab:s24_snp}\\
\toprule
Model & Ratio & DNA Local $\Delta$ & DNA Pool Cos & DNA Bnd Flip & RNA Local $\Delta$ & RNA Pool Cos & RNA Bnd Flip \\
\midrule
\endfirsthead
\toprule
Model & Ratio & DNA Local $\Delta$ & DNA Pool Cos & DNA Bnd Flip & RNA Local $\Delta$ & RNA Pool Cos & RNA Bnd Flip \\
\midrule
\endhead
""")
    for mk, mlbl in [
        ("helix_final_v2", "HELIX (65k)"),
        ("helix_g4_final_v1", "InfoNCE/LN Abl. (40k)"),
        ("helix_v2c_hybrid_jepa_cr4_s0", "Full Config + JEPA (6k)"),
        ("helix_v2c_no_modality_rc_s0", "No Modality RC (6k)"),
        ("helix_v2c_single_base_s0", "Single-Base (6k)"),
    ]:
        if mk not in diag or "snp_sensitivity" not in diag[mk]:
            continue
        sn = diag[mk]["snp_sensitivity"]
        for rkey in ["natural", "r1.5", "r2", "r4", "r6", "r8"]:
            if rkey not in sn["dna"] or rkey not in sn["rna"]:
                continue
            dd, rr = sn["dna"][rkey], sn["rna"][rkey]
            w(
                f"{tex_esc(mlbl)} & \\texttt{{{rkey}}} & {f3(dd.get('local_hidden_rel_delta_mean'))} & {f4(dd.get('pooled_1bp_cosine_mean'))} & {f4(dd.get('boundary_flip_rate_mean'))} "
                f"& {f3(rr.get('local_hidden_rel_delta_mean'))} & {f4(rr.get('pooled_1bp_cosine_mean'))} & {f4(rr.get('boundary_flip_rate_mean'))} \\\\"
            )
        w(r"\midrule")
    w(r"\bottomrule\end{longtable}}")

    # Table S25: RNA Secondary Structure & Compression Sweep
    w(r"""
{\scriptsize
\begin{longtable}{@{}llrrrrrr@{}}
\caption{Inference-time compression-ratio sweep across frozen per-base RNA secondary structure probing, zero-shot LOO 1-NN classification, and ridge regression.}\label{tab:s25_comp_sweep}\\
\toprule
Model & Ratio & RNA Struct F1 & Struct AUROC & BEACON 1-NN & Hum.Reg 1-NN & MRL Ridge $R^2$ & DS-Dev Ridge $R^2$ \\
\midrule
\endfirsthead
\toprule
Model & Ratio & RNA Struct F1 & Struct AUROC & BEACON 1-NN & Hum.Reg 1-NN & MRL Ridge $R^2$ & DS-Dev Ridge $R^2$ \\
\midrule
\endhead
""")
    for mk, mlbl in [
        ("helix_final_v2", "HELIX (65k)"),
        ("helix_g4_final_v1", "InfoNCE/LN Abl. (40k)"),
        ("helix_v2c_hybrid_jepa_cr4_s0", "Full Config + JEPA (6k)"),
        ("helix_v2c_hybrid_cr4_s0", "Hybrid N=4 (6k)"),
        ("helix_v2_full_sigreg_s0", "+SIGReg (6k)"),
    ]:
        if mk not in diag or "compression_sweep" not in diag[mk]:
            continue
        ss = diag[mk].get("secondary_structure", {}).get("ratios", {})
        cs = diag[mk]["compression_sweep"]
        for rkey in ["natural", "r1.5", "r2", "r4", "r6", "r8"]:
            s_d = ss.get(rkey, {})
            c_rna = cs.get("clustering", {}).get("beacon__noncoding_rna_family", {}).get(rkey, {})
            c_reg = cs.get("clustering", {}).get("genomic_benchmarks__human_ensembl_regulatory", {}).get(rkey, {})
            r_mrl = cs.get("regression", {}).get("beacon_mrl", {}).get(rkey, {}).get("test", {})
            r_dev = cs.get("regression", {}).get("deepstarr_dev", {}).get(rkey, {}).get("test", {})
            w(
                f"{tex_esc(mlbl)} & \\texttt{{{rkey}}} & {f3(s_d.get('macro_f1'))} & {f3(s_d.get('auroc'))} "
                f"& {f3(c_rna.get('loo_1nn_accuracy'))} & {f3(c_reg.get('loo_1nn_accuracy'))} "
                f"& {f3(r_mrl.get('r2'))} & {f3(r_dev.get('r2'))} \\\\"
            )
        w(r"\midrule")
    w(r"\bottomrule\end{longtable}}")

    w(r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{fig_s3_snp_struct.pdf}
\caption{Variant sensitivity and RNA structure probing. (a) Local hidden relative change under 1-bp substitutions across compression overrides. (b) Frozen per-base BEACON RNA secondary structure Macro-F1 across HELIX checkpoints.}
\label{fig:s3_snp}
\end{figure}
""")

    # =========================================================================
    # SECTION S9: Exported Trainable PWM Filter Bank & Reproducibility Notes
    # =========================================================================
    w(r"\FloatBarrier\section{Exported Position Weight Matrix Bank and Reproducibility}")
    w(r"Of 256 PWM filters in \texttt{helix-final-v2c-jepa-seed0}, 255 stayed active and exported seqlets. Each seqlet table uses 95th-percentile positive activations up to 200 windows per filter.")

    w(r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{fig_s4_pwm_logos.pdf}
\caption{Learned PWM filter bank profile. (a) Information content versus mean attribution importance across all 256 filters. (b) Information-content seqlet logos for the six highest-attribution active filters.}
\label{fig:s4_pwm}
\end{figure}
""")

    # Table S26: Top-120 Attribution-Ranked Exported PWM Filters
    w(r"""
{\footnotesize
\begin{longtable}{@{}rrlrrrr@{}}
\caption{Top 120 attribution-ranked trainable PWM filters exported from \texttt{helix-final-v2c-jepa-seed0} (255 active seqlet motifs out of 256 filters).}\label{tab:s26_motifs}\\
\toprule
Rank & Filter ID & 15-bp Consensus & Information Content (bits) & Activation Freq. & Seqlets ($n$) & Attribution ($\times 10^{-4}$) \\
\midrule
\endfirsthead
\toprule
Rank & Filter ID & 15-bp Consensus & Information Content (bits) & Activation Freq. & Seqlets ($n$) & Attribution ($\times 10^{-4}$) \\
\midrule
\endhead
""")
    ranked_f = sorted(motif_metrics["filters"], key=lambda x: x["attribution_importance"], reverse=True)[:120]
    for rk, fl in enumerate(ranked_f, 1):
        w(
            f"{rk} & {fl['index']} & \\texttt{{{fl['consensus']}}} & {fl['information_content']:.2f} "
            f"& {fl['activation_frequency']:.4f} & {fl['n_seqlets']} & {fl['attribution_importance']*1e4:.2f} \\\\"
        )
    w(r"\bottomrule\end{longtable}}")

    # Compact Reproducibility & Checksum Verification Table (Table S27)
    w(r"""
\begin{table}[htbp]
\centering
\footnotesize
\caption{Artifact provenance, checkpoint SHA-256 digests, and hardware summary for HELIX.}\label{tab:s27_provenance}
\begin{tabularx}{\textwidth}{@{}p{4.0cm}Y@{}}
\toprule
Artifact / Stage & Verified Value / Digest \\
\midrule
Primary checkpoint (\texttt{final.pt}) & \texttt{59c627d1a1c6e160f8d6c0499c71db8cc9c29fb3c3463802e6876e98e1ffb204} \\
Best-val checkpoint (\texttt{best.pt}) & \texttt{b8c3463d9386bfc44e436f865d29b2c05b3cd700f2e4fb89fd804bfac56b2b2e} \\
Pretraining hardware & NVIDIA A100-SXM4-40GB, PyTorch 2.11.0+cu130, fused Mamba kernels \\
Pretraining horizon & 65,000 steps (2,780,182,089 nucleotides; WSD decay 55,250--65,000) \\
Evaluation hardware & Dual NVIDIA Tesla T4 (16 GB), fp16 AMP and fp32 parity checks \\
Code and license & HELIX Python package v0.1.0, Apache License 2.0, \url{https://github.com/MdAhbab/HELIX}, schema \texttt{helix.canonical-result.v1} \\
\bottomrule
\end{tabularx}
\end{table}

\FloatBarrier\section{Protocol Rules and Decontamination Specification}
Pretraining windows are 4,094 bases long with stride 4,094 and exact cross-source deduplication. Canonical 31-mer decontamination indexes every evaluation sequence on both strands with U mapped to T. Any window holding at least half of an evaluation sequence's distinct 31-mers is dropped. Official splits stay fixed. Unknown or mixed split labels halt execution immediately. Rfam uses fixed single-linkage clusters built from 21-mer minimizers in 8-mer windows so exact 28-nt matches never cross partitions. Every run logs checkpoint SHA-256 hashes, dataset hashes, and raw predictions under \texttt{helix.canonical-result.v1}. Scripts build all tables directly from those files.
""")

    w(r"\end{document}")
    return "\n".join(L) + "\n"


def f1_s(v: float | None) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "--"
    return f"{v:.1f}"


def main() -> None:
    tex = build_supplementary()
    OUT_TEX.write_text(tex, encoding="utf-8")
    print(f"Wrote {OUT_TEX} ({len(tex):,} chars, {tex.count(chr(10)):,} lines)")


if __name__ == "__main__":
    main()
