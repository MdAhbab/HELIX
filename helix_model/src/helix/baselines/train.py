"""The shared fine-tune loop: AMP, gradient accumulation, early stopping on validation MCC.

One loop serves the CNN and every Hugging Face encoder. A model is any ``nn.Module`` whose
``forward(**batch)`` returns logits; a collator maps a list of sequence strings to that
batch dict. On CUDA the forward runs under fp16 autocast with a ``GradScaler`` (a T4 has no
bf16); on CPU it stays fp32. The step budget is fixed (``max_steps`` optimizer steps), the
validation MCC is checked every ``eval_every`` steps, and the weights of the best check are
restored at the end. The test split is never touched here.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.eval.metrics import classification_metrics

Collate = Callable[[Sequence[str]], dict[str, torch.Tensor]]
MAX_BAD_LOSSES = 50  # consecutive non-finite micro-batch losses that count as divergence


@dataclass
class FitConfig:
    max_steps: int = 3000
    batch_size: int = 16
    grad_accum: int = 2
    lr: float = 5e-5
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_frac: float = 0.06
    max_grad_norm: float = 1.0
    eval_every: int = 250
    patience: int = 5
    eval_batch_size: int = 64
    amp: bool = True
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FitResult:
    best_state: dict[str, torch.Tensor] | None
    best_val_mcc: float
    best_step: int
    steps_run: int
    stopped_early: bool
    history: list[dict[str, Any]]
    seconds: float
    diverged_at: int | None = None  # step at which training diverged (then the best finite check is kept)


def amp_enabled(device: torch.device, requested: bool) -> bool:
    return requested and device.type == "cuda"


def _autocast(device: torch.device, enabled: bool):
    if enabled:
        return torch.autocast(device_type=device.type, dtype=torch.float16)
    return contextlib.nullcontext()


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def trainable_fraction(model: nn.Module) -> float:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable / total if total else 0.0


def _param_groups(model: nn.Module, cfg: FitConfig) -> list[dict[str, Any]]:
    """Encoder at ``lr``, the new ``head`` at ``head_lr``; no decay on biases and norms."""
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_head = name.startswith("head.")
        no_decay = parameter.ndim <= 1
        groups.setdefault((is_head, no_decay), []).append(parameter)
    return [
        {
            "params": params,
            "lr": cfg.head_lr if is_head else cfg.lr,
            "weight_decay": 0.0 if no_decay else cfg.weight_decay,
        }
        for (is_head, no_decay), params in groups.items()
    ]


def _lr_scale(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def _state_keys(model: nn.Module) -> list[str]:
    """Trainable parameters plus running statistics: all that changes during fitting."""
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    return [
        key
        for key in model.state_dict()
        if key in trainable or "running_" in key or key.endswith("num_batches_tracked")
    ]


def _snapshot(model: nn.Module, keys: Sequence[str]) -> dict[str, torch.Tensor]:
    state = model.state_dict()
    return {key: state[key].detach().to("cpu", copy=True) for key in keys}


def restore(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys while restoring the best state: {unexpected[:3]}")


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    collate: Collate,
    sequences: Sequence[str],
    device: torch.device,
    *,
    batch_size: int = 64,
    amp: bool = True,
    length: Callable[[str], int] = len,
) -> np.ndarray:
    """Softmax probabilities (N, K) in input order. Batches are length-sorted to cut padding."""
    model.eval()
    order = np.argsort([length(s) for s in sequences], kind="stable")
    use_amp = amp_enabled(device, amp)
    out: list[np.ndarray] = []
    for start in range(0, len(order), batch_size):
        index = order[start : start + batch_size]
        batch = _to_device(collate([sequences[int(i)] for i in index]), device)
        with _autocast(device, use_amp):
            logits = model(**batch)
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    if not out:
        return np.zeros((0, 0), dtype=np.float32)
    sorted_probs = np.concatenate(out)
    probs = np.empty_like(sorted_probs)
    probs[order] = sorted_probs
    return probs


def validation_mcc(y_true: np.ndarray, probs: np.ndarray) -> float:
    if y_true.size == 0:
        return 0.0
    pred = probs.argmax(axis=-1)
    return float(classification_metrics(y_true, pred, probs, ["mcc"]).get("mcc", 0.0))


def fit(
    model: nn.Module,
    collate: Collate,
    train_sequences: Sequence[str],
    y_train: np.ndarray,
    val_sequences: Sequence[str],
    y_val: np.ndarray,
    cfg: FitConfig,
    device: torch.device,
    *,
    length: Callable[[str], int] = len,
    log: Callable[[str], None] = print,
) -> FitResult:
    """Train ``model`` for at most ``cfg.max_steps`` optimizer steps; keep the best-MCC weights."""
    started = time.time()
    n = len(train_sequences)
    if n == 0:
        raise ValueError("fit() needs a non-empty training split")
    params = _param_groups(model, cfg)
    if not params:
        raise ValueError("fit() found no trainable parameters")
    optimizer = torch.optim.AdamW(params)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    warmup = max(1, int(cfg.warmup_frac * cfg.max_steps))
    use_amp = amp_enabled(device, cfg.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    keys = _state_keys(model)
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(n)
    position = 0
    y_train_t = torch.as_tensor(y_train, dtype=torch.long)

    best_mcc, best_step, best_state = -math.inf, 0, None
    stale = 0
    stopped_early = False
    history: list[dict[str, Any]] = []
    running_loss, running_n = 0.0, 0
    bad_losses = 0
    diverged_at: int | None = None
    step = 0
    model.to(device)
    model.train()
    for step in range(1, cfg.max_steps + 1):
        scale = _lr_scale(step - 1, cfg.max_steps, warmup)
        for group, base in zip(optimizer.param_groups, base_lrs, strict=True):
            group["lr"] = base * scale
        optimizer.zero_grad(set_to_none=True)
        finite_micro = 0
        for _ in range(cfg.grad_accum):
            if position + cfg.batch_size > n:
                order = rng.permutation(n)
                position = 0
            index = order[position : position + cfg.batch_size]
            position += cfg.batch_size
            batch = _to_device(collate([train_sequences[int(i)] for i in index]), device)
            labels = y_train_t[index].to(device)
            with _autocast(device, use_amp):
                logits = model(**batch)
            loss = F.cross_entropy(logits.float(), labels)
            if not torch.isfinite(loss):
                bad_losses += 1
                if bad_losses >= MAX_BAD_LOSSES:
                    diverged_at = step
                    break
                continue
            bad_losses = 0
            finite_micro += 1
            scaler.scale(loss / cfg.grad_accum).backward()
            running_loss += float(loss.detach())
            running_n += 1
        if diverged_at is not None:
            # fp16 activations overflow once the weights drift (Caduceus on 4.8 kb windows, ext b07):
            # stop and keep the best check with a finite validation metric, as early stopping would.
            if best_state is None:
                raise RuntimeError(f"Training diverged before any validation check: {bad_losses} "
                                   f"non-finite losses (step {step})")
            log(f"  step {step}: {bad_losses} consecutive non-finite losses, training diverged; "
                f"keeping the best finite check (step {best_step}, val_mcc={best_mcc:.4f})")
            history.append({"step": step, "diverged": True, "elapsed_s": round(time.time() - started, 1)})
            stopped_early = True
            break
        if finite_micro:  # no finite micro-batch: no gradients, nothing to step (GradScaler would assert)
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            probs = predict_proba(
                model, collate, val_sequences, device,
                batch_size=cfg.eval_batch_size, amp=cfg.amp, length=length,
            )
            finite = bool(np.isfinite(probs).all())
            mcc = validation_mcc(y_val, probs) if finite else float("nan")
            model.train()
            entry = {"step": step, "train_loss": running_loss / max(1, running_n),
                     "val_mcc": mcc if finite else None, "elapsed_s": round(time.time() - started, 1)}
            if not finite:
                entry["nonfinite_val"] = True
            history.append(entry)
            log(f"  step {step}/{cfg.max_steps} loss={history[-1]['train_loss']:.4f} val_mcc={mcc:.4f}")
            running_loss, running_n = 0.0, 0
            if finite and mcc > best_mcc + 1e-6:  # a check with non-finite outputs is never selected
                best_mcc, best_step, stale = mcc, step, 0
                best_state = _snapshot(model, keys)
            else:
                stale += 1
                if stale >= cfg.patience:
                    stopped_early = True
                    break
    if best_state is not None:
        restore(model, best_state)
    return FitResult(
        best_state=best_state,
        best_val_mcc=0.0 if best_mcc == -math.inf else best_mcc,
        best_step=best_step,
        steps_run=step,
        stopped_early=stopped_early,
        history=history,
        seconds=time.time() - started,
        diverged_at=diverged_at,
    )
