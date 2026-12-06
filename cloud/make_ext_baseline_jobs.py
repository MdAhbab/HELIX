#!/usr/bin/env python3
"""Build the Kaggle batches of the external baselines (`python -m helix.baselines`).

    python cloud/make_ext_baseline_jobs.py            # default plan
    python cloud/make_ext_baseline_jobs.py --enable-resume cloud/kaggle/helix-ext-baselines/batches/batch-01

Default plan (one job = one model on one task, all its seeds):
  cnn            3 seeds on every classification task (every prepared set that has function labels)
  caduceus_ps, ntv2_50m, dnabert2, hyenadna_small, ldarnet_2m
                 1 seed on the 18 tasks the ablation runner benchmarks (EVAL_TASKS)
  rinalmo_micro, rnafm
                 1 seed on beacon__noncoding_rna_family and the Rfam task
Jobs are grouped by environment (plain / mamba / multimolecule) so a kernel version installs only
what it needs, then packed greedily onto two workers up to --cap-h of estimated wall time.

Each batch folder cloud/kaggle/helix-ext-baselines/batches/batch-NN/ gets
  helix_ext_baselines.py   the runner with JOBS embedded (Kaggle uploads only this file)
  jobs.json                the same list
  kernel-metadata.json     first push (no self source)
and batches/INDEX.md lists batch -> jobs -> estimated GPU-h. Nothing is pushed by this script.

The GPU-h figure is the T4x2 session wall-clock, the same convention as batches/INDEX.md of the ablation
runner. It rests on ASSUMED throughputs (THROUGHPUT below, tokens per second per T4), none measured:
replace them with numbers from the first batch's status/*.json via --throughput MODEL=TOKENS_PER_S.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "helix_model" / "src"))

from helix.baselines.registry import MODELS  # noqa: E402

KERNEL_DIR = ROOT / "cloud" / "kaggle" / "helix-ext-baselines"
TEMPLATE = KERNEL_DIR / "helix_ext_baselines.py"
JOBS_RE = re.compile(r"# ==== JOBS BEGIN ====.*?# ==== JOBS END ====", re.S)
PROCESSED = ROOT / "helix_model" / "data" / "processed"
ABLATION_RUNNER = ROOT / "cloud" / "kaggle" / "helix-ablation-runner" / "helix_ablation_runner.py"

DNA_MODELS = ["hyenadna_small", "ntv2_50m", "dnabert2", "caduceus_ps", "ldarnet_2m"]
RNA_MODELS = ["rinalmo_micro", "rnafm"]
# --plan helix: HELIX itself (T4 ablation checkpoints) fine-tuned with the baselines' protocol on the same
# 18-task panel and seed as the pretrained DNA baselines. The checkpoints come from a private dataset.
HELIX_MODELS = ["helix_t4", "helix_t4_novicreg"]
HELIX_CKPT_DATASET = "helix-ckpt-t4"
# private checkpoint dataset per HELIX model (the final G4 model: the weights-only export of best.pt)
HELIX_CKPT_DATASETS = {"helix_t4": HELIX_CKPT_DATASET, "helix_t4_novicreg": HELIX_CKPT_DATASET,
                       "helix_g4_final": "helix-ckpt-g4", "helix_g4_p2": "helix-ckpt-g4-p2",
                       # HELIX-v2 Wave 1 v2_full variants (seed 0, weights-only exports)
                       "helix_t4_v2": "helix-ckpt-t4-v2", "helix_t4_v2_attn": "helix-ckpt-t4-v2",
                       "helix_t4_v2_jepa": "helix-ckpt-t4-v2",
                       # HELIX-v2 flagship (Colab A100, 47.92 M parameters, 65,000 steps)
                       "helix_final": "helix-ckpt-final", "helix_final_best": "helix-ckpt-final",
                       "helix_final_r1p5": "helix-ckpt-final"}
RNA_TASKS = ["beacon__noncoding_rna_family", "rfam__multi-"]  # "rfam__multi-" is a prefix (content hash)
CNN_SEEDS = [0, 1, 2]
SKIP_TASKS = {"beacon__secondary_structure"}  # no function_label: the CLI skips it

# ASSUMED training throughput on one T4, in model tokens per second (forward + backward, the model's own
# AMP setting). Nothing here is measured; see the module docstring.
THROUGHPUT = {"cnn": 500_000, "hyenadna_small": 60_000, "ntv2_50m": 25_000, "dnabert2": 12_000,
              "caduceus_ps": 40_000, "ldarnet_2m": 30_000, "rinalmo_micro": 30_000, "rnafm": 10_000,
              # HELIX: from MEASURED pre-training, 1.33 s/step at 32 x 1024 tokens with two views on a T4
              # (ablation b01 'full'), about 49 k tok/s; 40 k leaves room for fine-tune overheads.
              "helix_t4": 40_000, "helix_t4_novicreg": 40_000,
              # the final model is 3.6x the T4 model's parameters (22.9 M vs 6.4 M): assumed 3.6x slower
              "helix_g4_final": 11_000, "helix_g4_p2": 11_000,
              # HELIX-v2 T4 checkpoints: 5.96-6.80 M parameters, like helix_t4 (assumed equal, not measured)
              "helix_t4_v2": 40_000, "helix_t4_v2_attn": 40_000, "helix_t4_v2_jepa": 40_000,
              # HELIX-v2 flagship: 47.92 M parameters (d=512, 12 blocks, cr=4.0; ~1.5x slower than 22.9 M g4_final)
              "helix_final": 7_300, "helix_final_best": 7_300, "helix_final_r1p5": 4_500}
NT_PER_TOKEN = {"cnn": 1.0, "hyenadna_small": 1.0, "ntv2_50m": 6.0, "dnabert2": 4.6, "caduceus_ps": 1.0,
                "ldarnet_2m": 1.0, "rinalmo_micro": 1.0, "rnafm": 1.0, "helix_t4": 1.0, "helix_t4_novicreg": 1.0,
                "helix_g4_final": 1.0, "helix_g4_p2": 1.0, "helix_t4_v2": 1.0, "helix_t4_v2_attn": 1.0,
                "helix_t4_v2_jepa": 1.0, "helix_final": 1.0, "helix_final_best": 1.0, "helix_final_r1p5": 1.0}
STEP_FLOOR_S = {"cnn": 0.02}  # per-step latency floor (kernel launches); default below
DEFAULT_FLOOR_S = 0.1
STEPS_FRACTION = 0.7  # early stopping ends a fit at ~70% of max_steps on average (assumed)
LOAD_S = {"cnn": 10.0}  # data + model load per job; pretrained models also download weights
DEFAULT_LOAD_S = 90.0
STARTUP_H = {"plain": 0.15, "mamba": 0.4, "rna": 0.25}  # kernel install; mamba-ssm may compile
CAP_H = 10.0  # estimated wall hours of jobs per kernel version (the hard stop is 11h15)
# Per-model overrides passed to `python -m helix.baselines` (micro-batch x accumulation stays 32).
# The multimolecule RNA models load with eager attention, which keeps the full L x L attention
# maps (20 heads, up to 1024 tokens): micro-batch 16 needs ~20 GB and went out of memory on a T4
# (ext b04 v2); micro-batch 4 needs ~8 GB.
EXTRA_ARGS = {"rinalmo_micro": ["--batch-size", "4", "--grad-accum", "8"],
              "rnafm": ["--batch-size", "4", "--grad-accum", "8"]}
# Per (model, task) overrides, applied instead of EXTRA_ARGS. genomic_benchmarks__dummy_mouse_enhancers
# has windows up to 4776 nt (every other panel task is <= 1000 nt); Caduceus at micro-batch 16 went
# out of memory on it (ext b03 v2), so the Mamba models take micro-batch 2 x 16 there. NT-v2 (up to
# ~800 6-mer tokens) went out of memory there too at micro-batch 16 (ext b02 v1): 4 x 8.
LONG_TASK = "genomic_benchmarks__dummy_mouse_enhancers_ensembl"
TASK_EXTRA_ARGS = {(model, LONG_TASK): ["--batch-size", "2", "--grad-accum", "16"]
                   for model in ("caduceus_ps", "ldarnet_2m")}
TASK_EXTRA_ARGS[("ntv2_50m", LONG_TASK)] = ["--batch-size", "4", "--grad-accum", "8"]
FP32_TIME_FACTOR = 2.0  # --fp32-check: fp32 without AMP vs fp16 on a T4 (assumed, not measured)
# --fp32-grid: MEASURED in ext b10 v2 (cohn, splice_sites at lr 3e-4): fp32 took 1.9-2.8x the fp16 time.
FP32_GRID_TIME_FACTOR = 2.4
USER = "<user>"


def ablation_panel() -> list[str]:
    """EVAL_TASKS of the ablation runner (the 18-task panel), read from its source."""
    text = ABLATION_RUNNER.read_text(encoding="utf-8")
    block = re.search(r"EVAL_TASKS = \[(.*?)\]", text, re.S)
    if not block:
        sys.exit("EVAL_TASKS not found in the ablation runner")
    return re.findall(r'"([^"]+)"', block.group(1))


def task_stats(stem: str) -> dict:
    """n_train, mean length, n_val, n_classes of one prepared set (scans the jsonl)."""
    path = next(iter(sorted(PROCESSED.glob(f"{stem}*.jsonl")))) if stem.endswith("-") else PROCESSED / f"{stem}.jsonl"
    n = {"train": 0, "validation": 0, "test": 0}
    length = rows = 0
    labelled = False
    for line in path.open(encoding="utf-8"):
        rec = json.loads(line)
        split = str((rec.get("meta") or {}).get("source_split", "")).lower()
        split = {"dev": "validation", "val": "validation"}.get(split, split)
        n[split] = n.get(split, 0) + 1
        length += len(rec["sequence"])
        rows += 1
        labelled = labelled or rec.get("function_label") is not None
    return {"stem": path.stem, "labelled": labelled, "mean_len": length / max(rows, 1), **n}


def estimate_h(model: str, stats: dict, seeds: int) -> float:
    """Estimated wall hours of one job (all seeds), from the assumed throughput."""
    spec = MODELS[model]
    nt = min(stats["mean_len"], spec.max_nt or stats["mean_len"])
    tokens = nt / NT_PER_TOKEN[model] + 2
    fits = len(spec_grid(spec))  # CNN: one fit per grid point
    per_step = max(STEP_FLOOR_S.get(model, DEFAULT_FLOOR_S), spec.effective_batch * tokens / THROUGHPUT[model])
    steps = spec.max_steps * STEPS_FRACTION
    val_rows = min(stats["validation"] or stats["train"] * 0.1, 5000)
    checks = steps / spec.eval_every
    # evaluation forward is ~1/3 of a training step's cost per token, batch-normalised
    eval_s = (checks * val_rows + stats["test"]) * tokens / (THROUGHPUT[model] * 3)
    train_s = steps * per_step * fits
    return seeds * (train_s + fits * eval_s) / 3600 + LOAD_S.get(model, DEFAULT_LOAD_S) / 3600


def spec_grid(spec) -> list[int]:
    return [0, 1, 2, 3] if spec.kind == "cnn" else [0]  # 2 lr x 2 dropout for the CNN


def env_group(model: str) -> str:
    spec = MODELS[model]
    return "rna" if spec.stack == "hf5" else "mamba" if spec.needs_mamba else "plain"


def make_job(model: str, task: str, seeds: list[int], stats: dict) -> dict:
    spec = MODELS[model]
    job = {"job_id": f"{model}__{task.rstrip('-')}", "model": model, "task": task, "seeds": seeds,
           "mode": "full", "est_h": round(estimate_h(model, stats, len(seeds)), 3), "stack": spec.stack,
           "needs_mamba": spec.needs_mamba, "group": env_group(model)}
    extra = TASK_EXTRA_ARGS.get((model, task), EXTRA_ARGS.get(model))
    if extra:
        job["extra_args"] = list(extra)
    return job


def plan() -> list[dict]:
    panel = ablation_panel()
    all_tasks = sorted(p.stem for p in PROCESSED.glob("*.jsonl") if not p.name.endswith(".removed.jsonl"))
    stats = {}

    def get(stem: str) -> dict:
        if stem not in stats:
            stats[stem] = task_stats(stem)
        return stats[stem]

    cnn_tasks = []
    for stem in all_tasks:
        if stem in SKIP_TASKS or not get(stem)["labelled"]:
            continue
        cnn_tasks.append(re.sub(r"-[0-9a-f]{12}$", "-", stem))  # the Rfam stem becomes its prefix
    jobs = []
    for task in cnn_tasks:
        jobs.append(make_job("cnn", task, CNN_SEEDS, get(task)))
    for model in DNA_MODELS:
        for task in panel:
            jobs.append(make_job(model, task, [0], get(task)))
    for model in RNA_MODELS:
        for task in RNA_TASKS:
            jobs.append(make_job(model, task, [0], get(task)))
    return jobs


def helix_plan(models: list[str] | None = None, lrs: list[float] | None = None,
               tasks: list[str] | None = None) -> list[dict]:
    """HELIX checkpoints x the ablation panel, 1 seed (the protocol of the pretrained DNA baselines).

    ``lrs``: one job per learning rate (``--lr``, its own condition ``<model>_full_lr<lr>``), the points of
    an lr grid that the analysis selects on validation MCC; None runs the registry recipe lr.
    ``tasks``: a subset of the panel (e.g. the fp16 stability check on cohn and splice_sites); None = all 18.
    """
    panel = ablation_panel()
    if tasks:
        unknown = [t for t in tasks if t not in panel]
        if unknown:
            sys.exit(f"--tasks not in the ablation panel: {unknown}")
        panel = [t for t in panel if t in tasks]
    jobs = []
    for model in models or HELIX_MODELS:
        for task in panel:
            for lr in lrs or [None]:
                job = make_job(model, task, [0], task_stats(task))
                if lr is not None:
                    job["job_id"] += f"__lr{lr:g}"
                    job["extra_args"] = [*job.get("extra_args", []), "--lr", f"{lr:g}"]
                    job["lr"] = lr
                jobs.append(job)
    return jobs


def fp32_check_job(model: str, task: str, lr: float) -> dict:
    """One lr-grid point refitted without AMP: a diagnostic of fp16 divergence, not a grid result.

    The condition name does not carry the precision, so the job writes to its own run directory (the
    runner passes ``--run-name ext_<model>`` first and argparse keeps the last value). Keep the run
    ``ext_<model>_fp32`` out of the comparison tables.
    """
    job = make_job(model, task, [0], task_stats(task))
    job["job_id"] += f"__lr{lr:g}__fp32"
    job["extra_args"] = [*job.get("extra_args", []), "--lr", f"{lr:g}", "--no-amp", "--run-name", f"ext_{model}_fp32"]
    job["lr"] = lr
    job["est_h"] = round(job["est_h"] * FP32_TIME_FACTOR, 3)
    job["first"] = True  # the runner's queue is first in, first out
    return job


def to_fp32_grid(job: dict) -> dict:
    """A grid job refitted without AMP (prereg docs/PHASE2_PREREG.md: HELIX's main fine-tune numbers are fp32).

    Writes to the run ``ext_<model>_fp32grid`` (argparse keeps the last --run-name), so it never mixes with
    the fp16 grid; ``ext_lrselect.py --fp32grid`` selects it. Job ids end in ``__fp32g``.
    """
    job = dict(job)
    job["job_id"] += "__fp32g"
    job["extra_args"] = [*job.get("extra_args", []), "--no-amp", "--run-name", f"ext_{job['model']}_fp32grid"]
    job["est_h"] = round(job["est_h"] * FP32_GRID_TIME_FACTOR, 3)
    job["precision"] = "fp32"
    return job


def pack(jobs: list[dict], cap_h: float) -> list[list[dict]]:
    """Group by environment, then fill kernel versions greedily (longest first) onto two workers."""
    batches: list[list[dict]] = []
    for group in ("plain", "mamba", "rna"):
        pending = sorted((j for j in jobs if j["group"] == group), key=lambda j: -j["est_h"])
        while pending:
            loads = [0.0, 0.0]
            current: list[dict] = []
            rest = []
            for job in pending:
                slot = loads.index(min(loads))
                if loads[slot] + job["est_h"] <= cap_h or not current:
                    loads[slot] += job["est_h"]
                    current.append(job)
                else:
                    rest.append(job)
            batches.append(current)
            pending = rest
    return batches


def makespan_h(batch: list[dict]) -> float:
    loads = [0.0, 0.0]
    for job in sorted(batch, key=lambda j: -j["est_h"]):
        loads[loads.index(min(loads))] += job["est_h"]
    return max(loads)


def write_index(out: Path, batches: list[list[dict]], offset: int, name: str = "INDEX.md") -> float:
    rows, total = [], 0.0
    for bi, batch in enumerate(batches, start=offset + 1):
        group = batch[0]["group"]
        wall = STARTUP_H[group] + makespan_h(batch)
        total += wall
        models = {}
        for j in batch:
            models.setdefault(j["model"], []).append(j)
        summary = "<br>".join(f"`{m}` x{len(js)} ({'3 seeds' if len(js[0]['seeds']) > 1 else '1 seed'})"
                              for m, js in models.items())
        rows.append(f"| {bi:02d} | `helix-ext-b{bi:02d}` | {group} | {summary} | {len(batch)} | {wall:.1f} |")
    lines = [
        "# External-baseline batches (generated by cloud/make_ext_baseline_jobs.py; do not edit)", "",
        f"{len(batches)} kernel versions, {sum(len(b) for b in batches)} jobs, "
        f"**{total:.1f} estimated GPU-h** (T4x2 session wall-clock, billed once per hour; the "
        f"per-GPU figure is twice that).", "",
        f"Estimate per batch = start-up (plain {STARTUP_H['plain']} h, mamba-ssm {STARTUP_H['mamba']} h, "
        f"multimolecule {STARTUP_H['rna']} h) + the longest of two workers' summed job estimates, jobs "
        f"packed to at most {CAP_H} h. A job estimate = max_steps x {STEPS_FRACTION} (early stopping) x "
        "(micro-batch x 2 accumulation x tokens / assumed T4 tokens-per-second) + validation passes, times 4 "
        "grid fits for the CNN and times the seeds. The throughputs are guesses, not measurements: "
        + ", ".join(f"{m} {v // 1000} k tok/s" for m, v in THROUGHPUT.items())
        + ". Replace them with the first batch's status/*.json timings (--throughput MODEL=N).", "",
        "Batches group jobs by environment: plain (CNN, HyenaDNA, NTv2, DNABERT-2), mamba (Caduceus, "
        "LDARNet; installs mamba-ssm, which may compile) and rna (RiNALMo, RNA-FM; installs multimolecule "
        "with transformers>=5 into a separate pip --target directory).", "",
        "| # | kernel | env | models | jobs | est. GPU-h |", "|---|---|---|---|---|---|", *rows, "",
    ]
    (out / name).write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"{name}: {len(batches)} batches, {total:.1f} est. GPU-h")
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--enable-resume", metavar="BATCH_DIR", help="add the kernel itself to kernel_sources")
    ap.add_argument("--cap-h", type=float, default=CAP_H)
    ap.add_argument("--throughput", nargs="*", default=[], metavar="MODEL=TOKENS_PER_S")
    ap.add_argument("--est-scale", nargs="*", default=[], metavar="MODEL=FACTOR",
                    help="multiply job estimates by a measured factor AFTER packing, so batch membership "
                         "stays as first generated (use once a batch has run; --throughput repacks)")
    ap.add_argument("--batch-offset", type=int, default=0)
    ap.add_argument("--out", type=Path, default=KERNEL_DIR / "batches")
    ap.add_argument("--username", default=USER)
    ap.add_argument("--input-owner", default=None,
                    help="owner of helix-eval-data and helix-mamba-wheels when they are shared from another "
                         "account (default: --username); helix-code stays under --username")
    ap.add_argument("--stop-after-h", type=float, default=None,
                    help="runner deadline in hours from script start (default 11.25); lower it when the "
                         "account's remaining weekly GPU quota is smaller, so the session ends cleanly")
    ap.add_argument("--only", nargs="*", type=int, default=None, metavar="N",
                    help="write only these batch numbers (INDEX.md still lists every batch)")
    ap.add_argument("--rerun-of", type=Path, nargs="+", default=None, metavar="REPORT_JSON",
                    help="finished versions' helix_ext_baselines_report.json: write only the jobs none of them "
                         "finished (state != done), e.g. after versions that ended in ERROR")
    ap.add_argument("--combine-as", type=int, default=None, metavar="N",
                    help="write the (remaining) jobs of every --only batch as ONE batch N (slug <prefix>-bNN), "
                         "e.g. a few failed jobs of different environments rerun in a single session")
    ap.add_argument("--append-jobs", type=Path, nargs="+", default=None, metavar="JOBS_JSON",
                    help="with --combine-as: also add these generated batches' jobs.json entries (as written, "
                         "estimates included) that --rerun-of does not mark done, e.g. a baseline left over")
    ap.add_argument("--helix-models", nargs="+", default=None, metavar="MODEL",
                    help=f"--plan helix: which HELIX checkpoints (default {HELIX_MODELS})")
    ap.add_argument("--lrs", nargs="+", type=float, default=None, metavar="LR",
                    help="--plan helix: one job per learning rate (points of an lr grid selected on validation)")
    ap.add_argument("--tasks", nargs="+", default=None, metavar="TASK",
                    help="--plan helix: only these panel tasks (default: all 18)")
    ap.add_argument("--priority", nargs="+", default=None, metavar="MODEL",
                    help="with --combine-as: run these models' jobs first, in this order (then longest first); "
                         "what the deadline cuts is then the end of the list")
    ap.add_argument("--fp32-check", nargs="+", default=None, metavar="TASK=LR",
                    help="--plan helix with --combine-as and one --helix-models: also refit these grid points without "
                         "AMP, at the head of the queue, in the separate run ext_<model>_fp32 (diagnostic only)")
    ap.add_argument("--fp32-grid", action="store_true",
                    help="with --plan helix: every grid job without AMP, in the run ext_<model>_fp32grid "
                         "(the prereg's main HELIX fine-tune numbers)")
    ap.add_argument("--prefix", default="helix-ext")
    ap.add_argument("--plan", choices=("baselines", "helix"), default="baselines",
                    help="baselines: the external models (INDEX.md); helix: HELIX checkpoints fine-tuned with the "
                         "same protocol (INDEX-helix.md; needs the private <input-owner>/" + HELIX_CKPT_DATASET + ")")
    args = ap.parse_args()
    owner = args.input_owner or args.username

    if args.enable_resume:
        meta_path = Path(args.enable_resume) / "kernel-metadata.json"
        meta = json.loads(meta_path.read_text())
        if meta["id"] not in meta["kernel_sources"]:
            meta["kernel_sources"].append(meta["id"])
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{meta['id']}: kernel_sources now {meta['kernel_sources']}")
        return

    for item in args.throughput:
        model, value = item.split("=")
        THROUGHPUT[model] = float(value)
    if args.tasks and args.plan != "helix":
        sys.exit("--tasks needs --plan helix")
    jobs = helix_plan(args.helix_models, args.lrs, args.tasks) if args.plan == "helix" else plan()
    if args.fp32_grid:
        if args.plan != "helix":
            sys.exit("--fp32-grid needs --plan helix")
        jobs = [to_fp32_grid(j) for j in jobs]
    batches = pack(jobs, args.cap_h)
    checks = []
    if args.fp32_check:
        if args.plan != "helix" or args.combine_as is None or len(args.helix_models or []) != 1:
            sys.exit("--fp32-check needs --plan helix, --combine-as and exactly one --helix-models")
        for item in args.fp32_check:
            task, lr = item.split("=")
            checks.append(fp32_check_job(args.helix_models[0], task, float(lr)))
    scale = {m: float(f) for m, f in (item.split("=") for item in args.est_scale)}
    for job in [*jobs, *checks]:
        if job["model"] in scale:
            job["est_guess_h"] = job["est_h"]
            job["est_h"] = round(job["est_h"] * scale[job["model"]], 3)
    args.out.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE.read_text(encoding="utf-8")
    pushes = []
    stop_s = (args.stop_after_h if args.stop_after_h is not None else 11.25) * 3600
    done = set()
    for report in args.rerun_of or []:
        done |= {jid for jid, st in json.loads(report.read_text(encoding="utf-8"))["jobs"].items()
                 if st.get("state") == "done"}
    selected = []
    for bi, batch in enumerate(batches, start=args.batch_offset + 1):
        if args.only is not None and bi not in args.only:
            continue
        if args.rerun_of is not None:
            batch = [j for j in batch if j["job_id"] not in done]
            print(f"--rerun-of: {len(batch)} jobs left in batch {bi:02d}")
        selected.append((bi, batch))
    if args.append_jobs and args.combine_as is None:
        sys.exit("--append-jobs needs --combine-as")
    if args.combine_as is not None:
        extra = [j for path in args.append_jobs or [] for j in json.loads(path.read_text(encoding="utf-8"))
                 if j["job_id"] not in done]
        if extra:
            print(f"--append-jobs: {[j['job_id'] for j in extra]}")
            selected.append((None, extra))
        if checks:
            print(f"--fp32-check: {[j['job_id'] for j in checks]}")
            selected.append((None, checks))
        rank = {m: i for i, m in enumerate(args.priority or [])}
        merged = sorted((j for _, b in selected for j in b),
                        key=lambda j: (not j.get("first", False), rank.get(j["model"], len(rank)), -j["est_h"]))
        ids = [j["job_id"] for j in merged]
        if len(ids) != len(set(ids)):
            sys.exit(f"duplicate job ids in the combined batch: {sorted({i for i in ids if ids.count(i) > 1})}")
        print(f"--combine-as: batches {[bi for bi, _ in selected]} -> batch {args.combine_as:02d}, {len(merged)} jobs")
        selected = [(args.combine_as, merged)]
    for bi, batch in selected:
        if not batch:
            print(f"batch {bi:02d}: nothing left to run, not written")
            continue
        groups = {j["group"] for j in batch}
        slug = f"{args.prefix}-b{bi:02d}"
        bdir = args.out / f"batch-{bi:02d}"
        bdir.mkdir(parents=True, exist_ok=True)
        block = ("# ==== JOBS BEGIN ====\n"
                 f"KERNEL_SLUG = {slug!r}\n"
                 f"JOBS = json.loads({json.dumps(json.dumps(batch))})\n"
                 f"STOP_AFTER_S = {stop_s:.0f}\n"
                 "# ==== JOBS END ====")
        (bdir / "helix_ext_baselines.py").write_text(JOBS_RE.sub(lambda m: block, template), encoding="utf-8",
                                                     newline="\n")
        (bdir / "jobs.json").write_text(json.dumps(batch, indent=2) + "\n")
        meta = {"id": f"{args.username}/{slug}", "title": slug, "code_file": "helix_ext_baselines.py",
                "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
                "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": [f"{args.username}/helix-code"],
                "kernel_sources": [f"{owner}/helix-eval-data"],
                "competition_sources": [], "model_sources": []}
        if "mamba" in groups:  # cached mamba-ssm wheels for Caduceus / LDARNet / HELIX
            meta["dataset_sources"].append(f"{owner}/helix-mamba-wheels")
            # torch 2.11 + CUDA 13 wheels (Kaggle image since 2026-11-03), sm_75 only, built by ext b07
            meta["dataset_sources"].append(f"{args.username}/helix-mamba-wheels-cu13")  # per-account copy (private)
        for ds in sorted({HELIX_CKPT_DATASETS[j["model"]] for j in batch if MODELS[j["model"]].kind == "helix"}):
            meta["dataset_sources"].append(f"{args.username}/{ds}")  # found by run name; per-account (private)
        (bdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        pushes.append(f'kaggle kernels push -p "{bdir}" --accelerator NvidiaTeslaT4')
        startup = max(STARTUP_H[g] for g in groups)  # plain needs nothing beyond the base install
        print(f"{slug}: {len(batch)} jobs ({', '.join(sorted(groups))}), {startup + makespan_h(batch):.1f} h"
              f" (stop after {stop_s / 3600:.2f} h)")
    write_index(args.out, batches, args.batch_offset, "INDEX-helix.md" if args.plan == "helix" else "INDEX.md")
    print(f"\n{len(jobs)} jobs -> {len(batches)} kernel versions; math check {math.fsum(j['est_h'] for j in jobs):.1f} job-h")
    print("\n# push (first version of each batch):")
    print("\n".join(pushes))
    print("\n# to continue a paused batch: python cloud/make_ext_baseline_jobs.py --enable-resume <batch dir>, then push again")


if __name__ == "__main__":
    main()
