"""Optimizer and learning-rate scheduler construction.

AdamW with decoupled weight decay applied only to weight matrices. Excluded: every
parameter with fewer than two dimensions (norm gains, biases, ``D``, gates), norm
layers, all embedding tables, the SSM ``A_log`` (decaying it would pull every state's
decay rate toward ``A = -1``), the PWM ``filter_logits`` (decay would flatten the
motifs toward uniform), and any parameter flagged ``_no_weight_decay`` (the Mamba
convention). The fused kernel is used when available (CUDA). Schedulers cover warmup
+ cosine / linear / constant decay to a floor.
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import torch
import torch.nn as nn

from helix.config.schema import OptimizerConfig, SchedulerConfig

# Parameter-name leaves that are never decayed, whatever their shape.
_NO_DECAY_LEAVES = ("A_log", "filter_logits")


def split_weight_decay(
    model: nn.Module,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    """Return ``(decay, no_decay)`` lists of ``(name, parameter)`` (trainable only)."""
    embedding_params = {
        id(p)
        for module in model.modules()
        if isinstance(module, nn.Embedding)
        for p in module.parameters(recurse=False)
    }
    decay: list[tuple[str, nn.Parameter]] = []
    no_decay: list[tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        exempt = (
            p.ndim < 2
            or "norm" in name.lower()
            or leaf == "bias"
            or leaf in _NO_DECAY_LEAVES
            or id(p) in embedding_params
            or getattr(p, "_no_weight_decay", False)
        )
        (no_decay if exempt else decay).append((name, p))
    return decay, no_decay


def build_optimizer(
    model: nn.Module, config: OptimizerConfig, device: torch.device
) -> torch.optim.Optimizer:
    decay_named, no_decay_named = split_weight_decay(model)
    decay = [p for _, p in decay_named]
    no_decay = [p for _, p in no_decay_named]
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    kwargs: dict[str, Any] = {"lr": config.lr, "betas": tuple(config.betas), "eps": config.eps}
    if config.fused and device.type == "cuda":
        sig = inspect.signature(torch.optim.AdamW)
        if "fused" in sig.parameters:
            kwargs["fused"] = True
    return torch.optim.AdamW(groups, **kwargs)


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: SchedulerConfig, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(0, config.warmup_steps)
    floor = config.min_lr_ratio
    name = config.name.lower()

    def decay(step: int, total: int, shape: str) -> float:
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if shape == "constant":
            return 1.0
        denom = max(1, total - warmup)
        progress = min(1.0, (step - warmup) / denom)
        if shape == "linear":
            return floor + (1.0 - floor) * (1.0 - progress)
        # cosine (default)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    if name == "wsd":
        restart, rewarm, peak = config.restart_step, max(0, config.rewarm_steps), config.peak_ratio
        base_total = config.base_total_steps or restart
        decay_start = total_steps - config.decay_steps

        def wsd_lambda(step: int) -> float:
            if step < restart:  # the original run's cosine, unchanged
                return decay(step, base_total, "cosine")
            if step < restart + rewarm:
                return floor + (peak - floor) * (step - restart + 1) / rewarm
            if step < decay_start:
                return peak
            progress = min(1.0, (step - decay_start + 1) / max(1, config.decay_steps))
            return peak + (floor - peak) * progress

        return torch.optim.lr_scheduler.LambdaLR(optimizer, wsd_lambda)

    def lr_lambda(step: int) -> float:
        return decay(step, total_steps, name)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
