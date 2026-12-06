#!/usr/bin/env python3
"""Aggregate all Phase 4 Flagship evaluations and compare head-to-head against all external baselines & v1/v2 models."""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "cloud" / "results"
FINAL_EVAL = RESULTS / "final_eval"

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
RNA_TASKS = {"beacon__noncoding_rna_family", "rfam__multi"}


def norm_task(t: str) -> str:
    return t.split("-ff977")[0].rstrip("-")


def load_ext_baselines(split: str = "test") -> dict[str, dict[str, list[float]]]:
    """task -> model_cond -> list of seed MCCs from ext_b01..ext_b07_v1."""
    ext_dirs = ["ext_b01", "ext_b02_v1", "ext_b03_v2", "ext_b04", "ext_b05", "ext_b07_v1"]
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    seen_seed: set[tuple[str, str, int]] = set()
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
            if (task, cond, seed) in seen_seed:
                continue
            seen_seed.add((task, cond, seed))
            scores[task][cond].append(float(rec["metrics"]["mcc"]))
    return scores


def load_v1_g4_lrselected(split: str = "test") -> dict[str, float]:
    """Validation-selected LR test MCC for v1 `helix_g4_final` from `ext_b10_v2`."""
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
        test_mcc = float(rec["metrics"]["mcc"])
        by_task[task].append((val_mcc, test_mcc))
    return {t: max(pts, key=lambda x: x[0])[1] for t, pts in by_task.items() if pts}


def load_helix_final_ft() -> dict[str, dict]:
    """Load `helix_final` matched FT results across `ft_b01..b03` (plus optional `ft_b01_p2`, `ft_b02_p2`),
    falling back cleanly to completed seed-0 canonical JSONs for any task awaiting patch completion."""
    out: dict[str, dict] = {}
    ft_dirs = ["ft_b01", "ft_b02", "ft_b03", "ft_b01_p2", "ft_b02_p2"]
    # First pass: complete task JSONs (`final_ft/tasks/*.json`)
    for fd in ft_dirs:
        tdir = FINAL_EVAL / fd / "final_ft" / "tasks"
        if not tdir.exists():
            continue
        for p in sorted(tdir.glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            task = norm_task(rec["task_spec"])
            out[task] = {
                "status": "complete_3seed",
                "selected_lr": float(rec["selected_lr"]),
                "seed0_val_mcc": float(rec["seed0_best_val_mcc"]),
                "seed0_test_mcc": float(rec["seed0_test"]["mcc"]),
                "seed0_dedup_mcc": float((rec.get("seed0_test_dedup") or rec["seed0_test"])["mcc"]),
                "mean_3seed_test_mcc": float(rec["mean_test_mcc"]),
                "sd_3seed_test_mcc": float(rec["sd_test_mcc"]),
                "mean_3seed_dedup_mcc": float(rec.get("mean_test_dedup_mcc") or rec["mean_test_mcc"]),
                "sd_3seed_dedup_mcc": float(rec.get("sd_test_dedup_mcc", 0.0)),
                "lr_1e3_diverged": bool(rec.get("lr_1e3_diverged", False)),
                "n_seeds": len(rec.get("seeds_evaluated", [0, 1, 2])),
            }

    # Second pass: for any task not yet in `out`, inspect completed seed-0 canonical JSONs
    for fd in ft_dirs:
        cdir = FINAL_EVAL / fd / "results" / "runs" / "ext_helix_final" / "canonical"
        if not cdir.exists():
            continue
        by_task_lr: dict[str, dict[float, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
        for p in sorted(cdir.glob("*_seed0.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            task = norm_task(rec["task"])
            if task in out:
                continue
            cond = rec["condition"]
            lr = 1e-4 if cond == "helix_final_full" else float(cond.rsplit("_lr", 1)[1])
            by_task_lr[task][lr][rec["split"]] = rec
        for task, lr_map in by_task_lr.items():
            if task in out or not lr_map:
                continue
            best_lr = max(
                lr_map,
                key=lambda lr: float(lr_map[lr]["test"]["provenance"]["selection"].get("best_val_mcc", float("-inf"))),
            )
            r_test = lr_map[best_lr]["test"]
            r_dedup = lr_map[best_lr].get("test_dedup", r_test)
            out[task] = {
                "status": f"partial_seed0_lrs_{sorted(lr_map.keys())}",
                "selected_lr": best_lr,
                "seed0_val_mcc": float(r_test["provenance"]["selection"]["best_val_mcc"]),
                "seed0_test_mcc": float(r_test["metrics"]["mcc"]),
                "seed0_dedup_mcc": float(r_dedup["metrics"]["mcc"]),
                "mean_3seed_test_mcc": float(r_test["metrics"]["mcc"]),
                "sd_3seed_test_mcc": None,
                "mean_3seed_dedup_mcc": float(r_dedup["metrics"]["mcc"]),
                "sd_3seed_dedup_mcc": None,
                "lr_1e3_diverged": None,
                "n_seeds": 1,
            }
    return out


def main() -> None:
    ext_test = load_ext_baselines("test")
    v1_test = load_v1_g4_lrselected("test")
    hf_ft = load_helix_final_ft()

    g4_rep_path = FINAL_EVAL / "g4_eval_final" / "helix_g4_eval_report.json"
    g4_rep = json.loads(g4_rep_path.read_text(encoding="utf-8")) if g4_rep_path.exists() else {}

    # Merge ft_gate_final + optional ft_gate_final_p2
    gate_jobs: dict[str, dict] = {}
    for gd in ("ft_gate_final", "ft_gate_final_p2"):
        jdir = FINAL_EVAL / gd / "ft_gate" / "jobs"
        if jdir.exists():
            for p in sorted(jdir.glob("*.json")):
                gate_jobs[p.stem] = json.loads(p.read_text(encoding="utf-8"))

    # Build 18-task comparison table
    models_cols = [
        ("helix_final_3s", "HELIX-Final (3s/s0)"),
        ("helix_final_s0", "HELIX-Final (s0)"),
        ("helix_g4_v1", "HELIX-v1 (22.9M)"),
        ("dnabert2_full", "DNABERT-2 (117M)"),
        ("caduceus_ps_full", "Caduceus-PS"),
        ("ldarnet_2m_full", "LDARNet-2M"),
        ("ntv2_50m_full", "NT-v2-50M"),
        ("cnn", "CNN"),
        ("hyenadna_small_full", "HyenaDNA-S"),
        ("rnafm_full", "RNA-FM"),
        ("rinalmo_micro_full", "RiNALMo"),
    ]

    per_task_table: dict[str, dict[str, float]] = {}
    for t in PANEL_18:
        row: dict[str, float] = {}
        if t in hf_ft:
            row["helix_final_3s"] = hf_ft[t]["mean_3seed_test_mcc"]
            row["helix_final_s0"] = hf_ft[t]["seed0_test_mcc"]
        if t in v1_test:
            row["helix_g4_v1"] = v1_test[t]
        for cond, _ in models_cols[3:]:
            if cond in ext_test.get(t, {}) and ext_test[t][cond]:
                row[cond] = statistics.mean(ext_test[t][cond])
        per_task_table[t] = row

    lines = [
        "# HELIX Phase 4 Flagship Master Evaluation Summary",
        "",
        "## 1. Frozen Pretraining & 18-Task Linear Probe (`helix-g4-eval-final`)",
        "",
    ]
    if g4_rep:
        s = g4_rep["summary"]
        pr32 = s["probe"]["fp32"]
        pr16 = s["probe"]["fp16"]
        val32 = s["validate"]["fp32"]
        tst32 = s["final_test"]["fp32"]
        eff = s["efficiency"]
        lines.extend([
            f"- **Items completed:** `{g4_rep['final_states'].get('done')}` (`failed_items = {g4_rep['failed_items']}`, `nonfinite_items = {g4_rep['nonfinite_items']}`)",
            f"- **Held-out species `validate` (fp32):** total `{val32['total']:.4f}`, MLM `{val32['mlm']:.4f}`, acc `{val32['mlm_accuracy']*100:.2f}%`, motif `{val32['motif']:.4f}`",
            f"- **Held-out species `final_test` (fp32):** total `{tst32['total']:.4f}`, MLM `{tst32['mlm']:.4f}`, acc `{tst32['mlm_accuracy']*100:.2f}%`, motif `{tst32['motif']:.4f}`",
            f"- **18-Task Frozen Linear Probe (`final.pt`, fp32):** Mean MCC **`{pr32['mean_mcc']:.4f}`** (dedup `{pr32['mean_mcc_dedup']:.4f}`, DNA-16 `{pr32['mean_mcc_dna']:.4f}`, RNA-2 `{pr32['mean_mcc_rna']:.4f}`)",
            f"- **18-Task Frozen Linear Probe (`final.pt`, fp16):** Mean MCC **`{pr16['mean_mcc']:.4f}`** (`fp16 - fp32 = {s['probe_fp16_minus_fp32']['mean']:+.4f}`)",
            f"- **`best.pt` vs `final.pt` Check:** Mean MCC **`{s['best_check']['probe_fp32']['mean_mcc']:.4f}`** (`final - best = {s['best_check']['final_minus_best_mcc']['mean']:+.4f}`)",
            f"- **Motif Export:** `{s['motif_export']['n_seqlet_motifs']} / {s['motif_export']['n_filters']}` active database-primed seqlet filters exported",
            "- **Inference Efficiency (`batch=8`, T4 GPU):**",
            f"  - `L=1024 fp16`: `{eff['L1024_fp16']['bases_per_s']:,.0f}` bases/s (`{eff['L1024_fp16']['forward_ms']:.1f}` ms, `{eff['L1024_fp16']['peak_vram_gb']:.3f}` GB VRAM, `{eff['L1024_fp16']['mean_segments']:.1f}` dynamic segments)",
            f"  - `L=4096 fp16`: `{eff['L4096_fp16']['bases_per_s']:,.0f}` bases/s (`{eff['L4096_fp16']['forward_ms']:.1f}` ms, `{eff['L4096_fp16']['peak_vram_gb']:.3f}` GB VRAM, `{eff['L4096_fp16']['mean_segments']:.1f}` dynamic segments)",
            "",
        ])

    lines.extend([
        "## 2. 18-Task Matched Fine-Tuning (`test` Split MCC)",
        "",
        "| Task | Mod | Sel LR | Seeds | HELIX-Final (3s) | HELIX-Final (s0) | HELIX-v1 | DNABERT-2 | Caduceus | LDARNet | NT-v2-50M | CNN | HyenaDNA | RNA-FM | RiNALMo |",
        "|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for t in PANEL_18:
        r = per_task_table[t]
        hf = hf_ft.get(t, {})
        mod = "RNA" if t in RNA_TASKS else "DNA"
        sd = hf.get("sd_3seed_test_mcc")
        s3_cell = f"{hf['mean_3seed_test_mcc']:.3f}+-{sd:.3f}" if sd is not None else f"{hf.get('mean_3seed_test_mcc', float('nan')):.3f}*"
        def _fmt(k: str, row_map: dict[str, float] = r) -> str:
            return f"{row_map[k]:.3f}" if k in row_map and math.isfinite(row_map[k]) else "-"
        lines.append(
            f"| `{t}` | {mod} | {hf.get('selected_lr', 0):g} | {hf.get('n_seeds', 0)} | {s3_cell} | {_fmt('helix_final_s0')} "
            f"| {_fmt('helix_g4_v1')} | {_fmt('dnabert2_full')} | {_fmt('caduceus_ps_full')} | {_fmt('ldarnet_2m_full')} "
            f"| {_fmt('ntv2_50m_full')} | {_fmt('cnn')} | {_fmt('hyenadna_small_full')} | {_fmt('rnafm_full')} | {_fmt('rinalmo_micro_full')} |"
        )

    lines.append("")
    lines.append("### Panel & Modality Means + Paired Comparisons (`HELIX-Final` vs Baselines)")
    lines.append("")
    lines.append("| Model | 18-Task Mean | DNA-16 Mean | RNA-2 Mean | HELIX Wins/Total | Paired Mean Delta (HELIX - Model) | Wilcoxon p |")
    lines.append("|---|---:|---:|---:|:---:|---:|---:|")

    ref_key = "helix_final_3s"
    summary_stats: dict[str, dict] = {}
    for key, label in models_cols:
        all_v = [per_task_table[t][key] for t in PANEL_18 if key in per_task_table[t]]
        dna_v = [per_task_table[t][key] for t in PANEL_18 if t not in RNA_TASKS and key in per_task_table[t]]
        rna_v = [per_task_table[t][key] for t in PANEL_18 if t in RNA_TASKS and key in per_task_table[t]]
        shared = [t for t in PANEL_18 if ref_key in per_task_table[t] and key in per_task_table[t]]
        if key == ref_key or not shared:
            wins_s, delta_s, p_s = "-", "-", "-"
            delta_val, p_val, wins = 0.0, None, None
        else:
            diffs = [per_task_table[t][ref_key] - per_task_table[t][key] for t in shared]
            wins = sum(1 for d in diffs if d > 0)
            delta_val = statistics.mean(diffs)
            try:
                p_val = float(wilcoxon(diffs).pvalue) if len(diffs) >= 6 else None
            except ValueError:
                p_val = 1.0
            wins_s = f"{wins}/{len(shared)}"
            delta_s = f"{delta_val:+.4f}"
            p_s = f"{p_val:.4f}" if p_val is not None else "n/a"

        m_all = statistics.mean(all_v) if all_v else float("nan")
        m_dna = statistics.mean(dna_v) if dna_v else float("nan")
        m_rna = statistics.mean(rna_v) if rna_v else float("nan")
        summary_stats[key] = {
            "label": label,
            "n_all": len(all_v),
            "mean_all": round(m_all, 4) if all_v else None,
            "mean_dna": round(m_dna, 4) if dna_v else None,
            "mean_rna": round(m_rna, 4) if rna_v else None,
            "helix_wins": wins,
            "n_shared": len(shared),
            "paired_delta": round(delta_val, 4),
            "wilcoxon_p": round(p_val, 5) if p_val is not None else None,
        }
        lines.append(
            f"| {label} | {f'{m_all:.4f} ({len(all_v)})' if all_v else '-'} "
            f"| {f'{m_dna:.4f} ({len(dna_v)})' if dna_v else '-'} "
            f"| {f'{m_rna:.4f} ({len(rna_v)})' if rna_v else '-'} "
            f"| {wins_s} | {delta_s} | {p_s} |"
        )

    # Section 3: Continuous Regression & Long-Context FT
    lines.extend([
        "",
        "## 3. Resolution-Adaptive Continuous Regression & Native `4,096`-bp Long-Context FT",
        "",
        "| Task | Modality | `natural` Spearman / R2 | `r=1.5` Spearman / R2 | `r=4.0` Spearman / R2 | Best External Baseline (Spearman / R2) |",
        "|---|---|---|---|---|---|",
    ])
    ext_reg_best = {
        "beacon_apa": "NT-v2-50M (`0.869 / 0.780`), Caduceus (`0.828 / 0.716`), DNABERT-2 (`0.816 / 0.699`)",
        "beacon_mrl": "DNABERT-2 (`0.778 / 0.683`), CNN (`0.756 / 0.637`), NT-v2-50M (`0.744 / 0.609`)",
        "deepstarr_dev": "DNABERT-2 (`0.496 / 0.070`), Caduceus (`0.460 / 0.193`), NT-v2-50M (`0.454 / 0.192`)",
        "deepstarr_hk": "DNABERT-2 (`0.494 / 0.432`), Caduceus (`0.462 / 0.371`), NT-v2-50M (`0.446 / 0.373`)",
    }
    for rtask in ("beacon_apa", "beacon_mrl", "deepstarr_dev", "deepstarr_hk"):
        mod = "RNA" if rtask.startswith("beacon") else "DNA"
        cells = []
        for mode in ("natural", "r1p5", "r4p0"):
            j = gate_jobs.get(f"reg__helix_final__{rtask}__{mode}")
            if j:
                cells.append(f"`{j['test']['spearman']:.4f}` / **`{j['test']['r2']:.4f}`**")
            else:
                cells.append("-")
        lines.append(f"| `{rtask}` | {mod} | {cells[0]} | {cells[1]} | {cells[2]} | {ext_reg_best[rtask]} |")

    lines.extend([
        "",
        "### Long-Context `4,096`-bp Enhancer Fine-Tuning (`dummy_mouse_enhancers_ensembl`)",
        "",
    ])
    for mode in ("natural", "r1p5", "r4p0"):
        j4k = gate_jobs.get(f"cls__helix_final__genomic_benchmarks__dummy_mouse_enhancers_ensembl__{mode}__nt4094")
        if j4k:
            lines.append(
                f"- `max_nt=4094`, mode=`{mode}` (val-selected `lr={j4k['selected_lr']:g}`): "
                f"Val MCC `{j4k['best_val_mcc']:.4f}`, **Test MCC `{j4k['test']['mcc']:.4f}`** "
                f"(vs `max_nt=1022` seed-0 `{hf_ft['genomic_benchmarks__dummy_mouse_enhancers_ensembl']['seed0_test_mcc']:.4f}`)"
            )

    lines.extend([
        "",
        "### Resolution-Adaptive Classification (`max_nt=1022`, Seed-0 Val-Selected LR)",
        "",
        "| Task | `natural` Test MCC | `r=1.5` Test MCC | `r=4.0` Test MCC |",
        "|---|---:|---:|---:|",
    ])
    for ctask in (
        "beacon__noncoding_rna_family",
        "nt__splice_sites_all",
        "gue__prom_core_tata",
        "genomic_benchmarks__dummy_mouse_enhancers_ensembl",
        "genomic_benchmarks__human_enhancers_cohn",
    ):
        nat_v = hf_ft.get(ctask, {}).get("seed0_test_mcc")
        j15 = gate_jobs.get(f"cls__helix_final__{ctask}__r1p5__nt1022")
        j40 = gate_jobs.get(f"cls__helix_final__{ctask}__r4p0__nt1022")
        c_nat = f"{nat_v:.4f}" if isinstance(nat_v, float) else "-"
        c_15 = f"{j15['test']['mcc']:.4f}" if j15 else "-"
        c_40 = f"{j40['test']['mcc']:.4f}" if j40 else "-"
        lines.append(f"| `{ctask}` | {c_nat} | {c_15} | {c_40} |")

    master_json = {
        "g4_eval_summary": g4_rep.get("summary") if g4_rep else {},
        "helix_final_ft_per_task": hf_ft,
        "panel_18_comparison": summary_stats,
        "ft_gate_jobs": {k: {
            "task": v["task"],
            "kind": v["kind"],
            "ratio_mode": v["ratio_mode"],
            "max_nt": v["max_nt"],
            "selected_lr": v["selected_lr"],
            "test": v["test"],
        } for k, v in gate_jobs.items()},
    }
    (FINAL_EVAL / "PHASE4_MASTER_SUMMARY.json").write_text(json.dumps(master_json, indent=2) + "\n", encoding="utf-8")
    (FINAL_EVAL / "PHASE4_MASTER_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {FINAL_EVAL / 'PHASE4_MASTER_SUMMARY.md'}")


if __name__ == "__main__":
    main()
