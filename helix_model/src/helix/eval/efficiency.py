"""Efficiency profiling: throughput, memory, parameters and compression.

Also compares the dynamic-chunking tokenizer against the fixed-baseline ablations
(single-base and fixed-chunk) by the effective token count each would feed the
backbone -- the axis behind HELIX's efficiency claim.
"""

from __future__ import annotations

import time
from typing import Any, Literal, overload

import torch

from helix.config.schema import DataConfig
from helix.data.collate import Collator
from helix.data.dataset import HelixDataset
from helix.model.helix import HelixModel
from helix.utils.env import inference_autocast


@overload
def measure_efficiency(
    model: HelixModel, dataset: HelixDataset, data_config: DataConfig, device,
    *, batch_size: int = 8, n_iters: int = 5, warmup: int = 2,
    return_trace: Literal[True],
) -> tuple[dict[str, float | None], list[dict[str, Any]]]: ...


@overload
def measure_efficiency(
    model: HelixModel, dataset: HelixDataset, data_config: DataConfig, device,
    *, batch_size: int = 8, n_iters: int = 5, warmup: int = 2,
    return_trace: Literal[False] = False,
) -> dict[str, float | None]: ...


@torch.no_grad()
def measure_efficiency(
    model: HelixModel, dataset: HelixDataset, data_config: DataConfig, device,
    *, batch_size: int = 8, n_iters: int = 5, warmup: int = 2,
    return_trace: bool = False,
) -> dict[str, float | None] | tuple[dict[str, float | None], list[dict[str, Any]]]:
    model.eval()
    collator = Collator(data_config.pad_to_multiple)
    batch = collator([dataset[i] for i in range(min(batch_size, len(dataset)))])
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for _ in range(warmup):
        with inference_autocast(model, device):
            model(
                batch["input_ids"],
                batch["attention_mask"],
                batch.get("modality"),
                batch.get("strand"),
                batch.get("aux_tracks"),
            )
    if device.type == "cuda":
        torch.cuda.synchronize()

    tok = None
    trace: list[dict[str, Any]] = []
    for iteration in range(n_iters):
        t0 = time.perf_counter()
        with inference_autocast(model, device):
            out = model(
                batch["input_ids"],
                batch["attention_mask"],
                batch.get("modality"),
                batch.get("strand"),
                batch.get("aux_tracks"),
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        trace.append(
            {
                "iteration": iteration,
                "forward_ms": (time.perf_counter() - t0) * 1000.0,
            }
        )
        tok = out.tokenizer
    dt = sum(row["forward_ms"] for row in trace) / (1000.0 * n_iters)

    n_tokens = int(batch["attention_mask"].sum().item())
    n_bases = max(0, n_tokens - 2 * batch["input_ids"].shape[0])
    summary = model.parameter_summary()
    result: dict[str, float | None] = {
        "params_total": summary["total"],
        "params_trainable": summary["trainable"],
        "batch_size": float(batch["input_ids"].shape[0]),
        "seq_len": float(batch["input_ids"].shape[1]),
        "forward_ms": dt * 1000.0,
        "tokens_per_s": n_tokens / max(dt, 1e-9),
        "bases_per_s": n_bases / max(dt, 1e-9),
        "compression_ratio": float(tok.compression_ratio) if tok is not None else 0.0,
        "mean_segments": float(tok.n_segments.float().mean()) if tok is not None else 0.0,
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
        ),
    }
    return (result, trace) if return_trace else result


@torch.no_grad()
def compare_tokenization(
    model: HelixModel, dataset: HelixDataset, data_config: DataConfig, device,
    *, batch_size: int = 8,
) -> dict[str, float]:
    """Effective backbone token counts: single-base vs fixed-chunk vs HELIX-dynamic."""
    model.eval()
    collator = Collator(data_config.pad_to_multiple)
    batch = collator([dataset[i] for i in range(min(batch_size, len(dataset)))])
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    valid = batch["attention_mask"].sum(dim=1).float()  # (B,)
    with inference_autocast(model, device):
        out = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch.get("modality"),
            batch.get("strand"),
            batch.get("aux_tracks"),
        )
    dyn_tokens = out.tokenizer.n_segments.float()
    fixed_rho = model.config.tokenizer.target_compression
    return {
        "single_base_tokens": float(valid.mean()),
        "fixed_chunk_tokens": float((valid / fixed_rho).mean()),
        "helix_dynamic_tokens": float(dyn_tokens.mean()),
        "helix_compression": float((valid / dyn_tokens.clamp_min(1)).mean()),
    }
