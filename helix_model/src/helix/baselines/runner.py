"""Train and score one baseline on one task, and write canonical result records.

Protocol, per (model, task, seed):

1. Load the task with its official partitions; carve a seeded 10% of train for validation
   when the task has no validation split (grouped if the records carry group keys).
2. Fit on train; early-stop and select on validation MCC. The CNN runs its lr x dropout
   grid and keeps the best validation point; the pretrained models run one recipe.
3. Score the official test split once with the selected weights.
4. Write one canonical record per test protocol from that single scoring pass: ``test``
   (the official split) and ``test_dedup`` (rows whose normalized sequence occurs in train
   removed, see :mod:`helix.eval.dedup`), with the counts in the provenance.

Result names are task-prefixed like every other HELIX workflow:
``<task>__ext_<condition>_<split>_seed<k>``.
"""

from __future__ import annotations

import gc
import importlib.metadata
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from helix.baselines import hf
from helix.baselines.cnn import CNN_GRID, CnnCollator, build_cnn
from helix.baselines.data import TaskData, load_task
from helix.baselines.registry import MODES, ModelSpec
from helix.baselines.train import (
    FitConfig,
    FitResult,
    amp_enabled,
    fit,
    predict_proba,
    trainable_fraction,
)
from helix.config.schema import RunConfig
from helix.data.manifest import data_provenance_hashes
from helix.eval.dedup import apply_test_protocol
from helix.eval.metrics import classification_metrics
from helix.eval.results import write_canonical_result
from helix.utils.env import resolve_device
from helix.utils.seeding import seed_everything

WORKFLOW = "ext_baseline"
TEST_PROTOCOL = "both"  # official `test` and `test_dedup`


def result_name(task: str, name: str) -> str:
    """Prefix a result name with its task, the rule of every HELIX workflow (``cli._result_name``)."""
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", task).strip("_") or "task"
    return f"{tag}__{name}"


def run_dir_for(base_dir: str | Path, run_name: str) -> Path:
    return Path(base_dir) / RunConfig().output_root / run_name


@dataclass
class Overrides:
    """Command-line overrides of the registry recipe (None keeps the default)."""

    max_steps: int | None = None
    batch_size: int | None = None
    grad_accum: int | None = None
    eval_every: int | None = None
    patience: int | None = None
    lr: float | None = None
    amp: bool | None = None
    max_nt: int | None = None
    val_max: int | None = None
    split_seed: int = 0
    grid: tuple[dict[str, float], ...] | None = None


@dataclass
class Built:
    model: nn.Module
    collate: Callable
    length: Callable[[str], int]
    effective_mode: str
    notes: list[str]


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _fit_config(
    spec: ModelSpec, mode: str, seed: int, over: Overrides, *, lr: float | None = None
) -> FitConfig:
    lr_value = lr if lr is not None else (over.lr or spec.lr_for(mode))
    batch = over.batch_size or spec.batch_size
    return FitConfig(
        max_steps=over.max_steps or spec.max_steps,
        batch_size=batch,
        grad_accum=over.grad_accum or spec.grad_accum,
        lr=lr_value,
        head_lr=lr_value if spec.kind == "cnn" else max(spec.lr_head, lr_value),
        eval_every=over.eval_every or spec.eval_every,
        patience=over.patience or spec.patience,
        eval_batch_size=8 if batch <= 4 else max(32, 2 * batch),
        amp=spec.amp if over.amp is None else over.amp,
        seed=seed,
    )


def build_cnn_model(spec: ModelSpec, task: TaskData, dropout: float) -> Built:
    collate = CnnCollator(spec.max_nt)
    return Built(build_cnn(task.n_classes, dropout), collate, collate.length, "scratch", [])


def build_hf_model(spec: ModelSpec, task: TaskData, mode: str, device: torch.device) -> Built:
    """Pretrained encoder + linear head in the requested mode (with documented fallbacks)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    notes: list[str] = []
    collate: Callable
    if spec.kind == "ldarnet":
        from helix.baselines.ldarnet import load_ldarnet

        loaded, collate = load_ldarnet(spec)
    elif spec.kind == "helix":
        from helix.baselines.helix_ckpt import load_helix

        loaded, collate = load_helix(spec, task)
        info: dict[str, Any] = getattr(loaded.encoder, "checkpoint_info", None) or {}
        notes.extend(info.get("notes", []))
    else:
        loaded = hf.load_encoder(spec)
        alphabet = "RNA" if spec.family == "rna" else "DNA"
        collate = hf.HFCollator(loaded.tokenizer, spec, alphabet)
    hidden = hf.probe_hidden_size(loaded, collate, device)
    effective = mode
    if mode == "lora" and not hf.module_available("peft"):
        effective = "head"
        notes.append("peft is not installed: lora requested, training the linear head only")
    if effective == "head":
        hf.freeze(loaded.encoder)
    elif effective == "lora":
        n_lora = hf.apply_lora(loaded.encoder, spec.lora_targets)
        notes.append(f"lora: {n_lora} adapter parameters")
    model = hf.SequenceClassifier(
        loaded.encoder, loaded.kind, hidden, task.n_classes,
        rcps=loaded.rcps, encoder_grad=effective != "head",
    ).to(device)
    if effective == "lora":
        probe = collate(task.sequences("train")[:4])
        probe = {key: value.to(device) for key, value in probe.items()}
        if not hf.adapters_are_live(model, probe):
            hf.freeze(model.encoder)
            model.encoder_grad = False
            effective = "head"
            notes.append("lora adapters received no gradient (fused kernel bypasses them): "
                         "fell back to training the linear head only")
    return Built(model, collate, collate.length, effective, notes)


def _prediction_rows(task: TaskData, probs: np.ndarray) -> list[dict[str, Any]]:
    pred = probs.argmax(axis=-1)
    return [
        {
            "record_id": record.record_id or f"idx{i}",
            "source_split": "test",
            "ortholog_group": record.ortholog_group,
            "true_label": int(task.y_test[i]),
            "predicted_label": int(pred[i]),
            "probabilities": probs[i].tolist(),
        }
        for i, record in enumerate(task.test)
    ]


def _free() -> None:
    """Release dropped models: collect garbage and return cached GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def fit_one_seed(
    spec: ModelSpec,
    task: TaskData,
    mode: str,
    seed: int,
    device: torch.device,
    over: Overrides,
    log: Callable[[str], None],
) -> tuple[Built, FitResult, FitConfig, dict[str, Any]]:
    """Fit one seed and return the model restored to its best validation point."""
    train_x, val_x = task.sequences("train"), task.sequences("val")
    if spec.kind == "cnn":
        grid = list(over.grid or CNN_GRID)
        trials: list[dict[str, Any]] = []
        best: tuple[Built, FitResult, FitConfig, dict[str, float]] | None = None
        for point in grid:
            log(f"[{spec.key}] seed {seed} grid lr={point['lr']:g} dropout={point['dropout']:g}")
            seed_everything(seed, deterministic=False)
            built = build_cnn_model(spec, task, point["dropout"])
            cfg = _fit_config(spec, "full", seed, over, lr=point["lr"])
            result = fit(built.model, built.collate, train_x, task.y_train, val_x, task.y_val,
                         cfg, device, length=built.length, log=log)
            trials.append({**point, "best_val_mcc": result.best_val_mcc, "best_step": result.best_step,
                           "steps_run": result.steps_run, "diverged_at_step": result.diverged_at})
            if best is None or result.best_val_mcc > best[1].best_val_mcc:
                best = (built, result, cfg, point)
            del built
            _free()
        assert best is not None
        built, result, cfg, point = best
        selection = {"metric": "val_mcc", "grid": trials, "selected": point,
                     "best_val_mcc": result.best_val_mcc, "best_step": result.best_step}
        return built, result, cfg, selection
    seed_everything(seed, deterministic=False)
    built = build_hf_model(spec, task, mode, device)
    for note in built.notes:
        log(f"[{spec.key}] {note}")
    cfg = _fit_config(spec, built.effective_mode, seed, over)
    result = fit(built.model, built.collate, train_x, task.y_train, val_x, task.y_val,
                 cfg, device, length=built.length, log=log)
    selection = {"metric": "val_mcc", "grid": None, "selected": {"lr": cfg.lr},
                 "best_val_mcc": result.best_val_mcc, "best_step": result.best_step,
                 "stopped_early": result.stopped_early, "diverged_at_step": result.diverged_at}
    return built, result, cfg, selection


def lr_suffix(spec: ModelSpec, lr: float | None) -> str:
    """``_lr<value>`` when ``--lr`` overrides a pretrained model's recipe lr, else empty.

    Each point of an lr grid (selected later on validation MCC) then gets its own condition,
    result names and done-marker, so grid points never overwrite or skip each other.
    """
    if spec.kind == "cnn" or lr is None or lr == spec.lr_full:
        return ""
    return f"_lr{lr:g}"


def condition_name(spec: ModelSpec, effective_mode: str, lr: float | None = None) -> str:
    return "cnn" if spec.kind == "cnn" else f"{spec.key}_{effective_mode}{lr_suffix(spec, lr)}"


def _marker(run_dir: Path, task: str, spec: ModelSpec, mode: str, seed: int, lr: float | None = None) -> Path:
    tag = "cnn" if spec.kind == "cnn" else f"{spec.key}_{mode}{lr_suffix(spec, lr)}"
    return run_dir / "ext_done" / f"{result_name(task, tag)}_seed{seed}.json"


def run_task(
    spec: ModelSpec,
    data_path: str | Path,
    *,
    run_name: str,
    base_dir: str | Path,
    seeds: list[int],
    mode: str = "full",
    over: Overrides | None = None,
    device: str = "auto",
    task_name: str | None = None,
    skip_existing: bool = False,
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Run every seed of ``spec`` on one task and return the canonical files written."""
    over = over or Overrides()
    if over.max_nt:
        spec = replace(spec, max_nt=over.max_nt)
    dev = resolve_device(device)
    task = load_task(data_path, task=task_name, split_seed=over.split_seed,
                     **({"val_max": over.val_max} if over.val_max is not None else {}))
    run_dir = run_dir_for(base_dir, run_name)
    data_hashes = data_provenance_hashes(data_path)
    log(f"[{spec.key}] task {task.name}: train={len(task.train)} val={len(task.val)} "
        f"test={len(task.test)} classes={task.n_classes} device={dev}")
    written: list[Path] = []
    for seed in seeds:
        marker = _marker(run_dir, task.name, spec, mode, seed, over.lr)
        if skip_existing and marker.exists():
            log(f"[{spec.key}] {task.name} seed {seed}: already done, skipping")
            continue
        started = time.time()
        built, result, cfg, selection = fit_one_seed(spec, task, mode, seed, dev, over, log)
        effective = built.effective_mode
        condition = condition_name(spec, effective, over.lr)
        # Score the official test split once, with the selected weights.
        probs = predict_proba(built.model, built.collate, task.sequences("test"), dev,
                              batch_size=cfg.eval_batch_size, amp=cfg.amp, length=built.length)
        probs = probs.astype(np.float64)
        probs /= probs.sum(axis=-1, keepdims=True)
        metrics = classification_metrics(task.y_test, probs.argmax(axis=-1), probs)
        metrics["trainable_fraction"] = trainable_fraction(built.model)
        rows = _prediction_rows(task, probs)
        variants = apply_test_protocol(
            TEST_PROTOCOL, "test", task.official_train, task.test, metrics, rows,
            task=task.name, log=log,
        )
        n_params = sum(p.numel() for p in built.model.parameters())
        checkpoint = dict(getattr(getattr(built.model, "encoder", None), "checkpoint_info", None) or {})
        resolved = {
            "ext_baseline": {
                "model": spec.to_dict(),
                "requested_mode": mode,
                "effective_mode": effective,
                "fit": cfg.to_dict(),
                "classes": task.classes,
                "n_parameters": n_params,
                "device": str(dev),
                "amp": amp_enabled(dev, cfg.amp),
                "versions": {name: _version(name) for name in
                             ("torch", "transformers", "peft", "multimolecule", "mamba-ssm")},
                "notes": built.notes,
                **({"helix_checkpoint": checkpoint} if checkpoint else {}),
            }
        }
        provenance_base = {
            "run_id": run_name,
            "checkpoint_tag": checkpoint.get("tag"),
            "checkpoint_sha256": checkpoint.get("sha256"),
            "data_hashes": data_hashes,
            "model": spec.key,
            "hf_id": spec.hf_id,
            "revision": spec.revision,
            "matched_compute": {
                "max_steps": cfg.max_steps, "batch_size": cfg.batch_size,
                "grad_accum_steps": cfg.grad_accum, "steps_run": result.steps_run, "seed": int(seed),
            },
            "validation": task.split_info,
            "selection": selection,
            "train_seconds": round(result.seconds, 1),
            "wall_seconds": round(time.time() - started, 1),
        }
        # `test` is written last: its presence means the whole seed completed.
        for variant in reversed(variants):
            name = result_name(task.name, f"ext_{condition}_{variant.split}_seed{seed}")
            path = write_canonical_result(
                run_dir, name,
                run_id=run_name, workflow=WORKFLOW, task=task.name, split=variant.split,
                seed=seed, condition=condition, metrics=variant.metrics,
                predictions=variant.predictions, efficiency_trace=result.history,
                provenance={**provenance_base, "split": variant.split, **variant.provenance},
                config=resolved,
            )
            written.append(path)
            shown = {k: round(v, 4) for k, v in variant.metrics.items() if isinstance(v, float)}
            log(f"[{name}] {json.dumps(shown)}")
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"condition": condition, "seconds": round(time.time() - started, 1)}))
        del built, result
        _free()
    return written
