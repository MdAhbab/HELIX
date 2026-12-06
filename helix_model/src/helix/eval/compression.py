"""Inference-time compression knob: sweep the router at test time, no retraining.

The dynamic-chunking router is trained at one boundary threshold. At evaluation time
the same weights can be run with

* a different threshold (``threshold``): ``b_t = 1[p_t >= tau]``, or
* a target compression (``ratio``): a per-sequence threshold ``tau_b`` chosen as the
  k-th largest router margin, ``k = round(L_valid / r) - n_forced``, so that
  ``M ~= L_valid / r``.

Both keep the region-aware threshold offsets and the max-compression collapse guard;
:func:`tokenizer_statistics` records how often each of them changed the result.
:func:`compression_knob` is a context manager, so the override can never leak into a
later evaluation. The ``compression-sweep`` CLI verb runs the existing benchmark and
probe code inside it, once per setting.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator
from typing import Any

import torch

from helix.config.schema import DataConfig
from helix.data.collate import Collator
from helix.data.dataset import HelixDataset
from helix.model.helix import HelixModel
from helix.utils.env import inference_autocast


def format_knob_value(value: float) -> str:
    """Compact, stable text for a knob value: 0.5 -> "0.5", 6.0 -> "6"."""
    return f"{float(value):g}"


def knob_settings(
    thresholds: list[float] | None, ratios: list[float] | None
) -> list[dict[str, Any]]:
    """Ordered sweep settings with their canonical condition names."""
    settings: list[dict[str, Any]] = []
    for value in thresholds or []:
        if not 0.0 < float(value) < 1.0:
            raise ValueError(f"Knob thresholds must lie in (0, 1), got {value}")
        settings.append(
            {"kind": "threshold", "value": float(value),
             "condition": f"knob_t{format_knob_value(value)}"}
        )
    for value in ratios or []:
        if float(value) < 1.0:
            raise ValueError(f"Knob target ratios must be at least 1, got {value}")
        settings.append(
            {"kind": "ratio", "value": float(value),
             "condition": f"knob_r{format_knob_value(value)}"}
        )
    names = [setting["condition"] for setting in settings]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate knob settings: {names}")
    return settings


@contextlib.contextmanager
def compression_knob(
    model: HelixModel, *, threshold: float | None = None, ratio: float | None = None
) -> Iterator[HelixModel]:
    """Temporarily override the router decision of ``model`` (weights untouched)."""
    if threshold is not None and ratio is not None:
        raise ValueError("Pass either a threshold or a target ratio, not both")
    tokenizer = model.tokenizer
    previous = (tokenizer.threshold_override, tokenizer.target_ratio_override)
    tokenizer.threshold_override = None if threshold is None else float(threshold)
    tokenizer.target_ratio_override = None if ratio is None else float(ratio)
    try:
        yield model
    finally:
        tokenizer.threshold_override, tokenizer.target_ratio_override = previous


@torch.no_grad()
def tokenizer_statistics(
    model: HelixModel,
    dataset: HelixDataset,
    data_config: DataConfig,
    device,
    *,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Backbone tokens, compression, guard/RAR firing and wall time over a dataset.

    ``wall_ms_per_batch`` times every forward pass of the split (device-synchronised on
    CUDA), so it covers the full sequence-length distribution rather than one batch.
    """
    model.eval()
    collator = Collator(data_config.pad_to_multiple)
    valid_total = 0.0
    segment_total = 0.0
    per_sequence_ratio = 0.0
    guard_rows = 0
    forced_total = 0.0
    rar_total = 0.0
    threshold_total = 0.0
    n_sequences = 0
    times: list[float] = []
    for start in range(0, len(dataset), batch_size):
        batch = collator([dataset[i] for i in range(start, min(start + batch_size, len(dataset)))])
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        if device.type == "cuda":
            torch.cuda.synchronize()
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
        times.append((time.perf_counter() - t0) * 1000.0)
        tok = out.tokenizer
        valid = batch["attention_mask"].sum(dim=1).float()
        segments = tok.n_segments.float()
        valid_total += float(valid.sum())
        segment_total += float(segments.sum())
        per_sequence_ratio += float((valid / segments.clamp_min(1.0)).sum())
        guard_rows += int((tok.forced_boundary_count > 0).sum())
        forced_total += float(tok.forced_boundary_count.float().sum())
        if tok.rar_adjusted_fraction is not None:
            rar_total += float(tok.rar_adjusted_fraction.float().sum())
        if tok.effective_threshold is not None:
            threshold_total += float(tok.effective_threshold.float().sum())
        n_sequences += int(valid.shape[0])
    if n_sequences == 0:
        raise ValueError("Compression statistics need a non-empty dataset")
    return {
        "n_sequences": n_sequences,
        "n_batches": len(times),
        "backbone_tokens_mean": segment_total / n_sequences,
        "input_tokens_mean": valid_total / n_sequences,
        "compression_ratio": per_sequence_ratio / n_sequences,
        "compression_ratio_pooled": valid_total / max(segment_total, 1.0),
        "wall_ms_per_batch": sum(times) / len(times),
        "guard_fired": guard_rows > 0,
        "guard_fired_fraction": guard_rows / n_sequences,
        "guard_forced_boundaries_mean": forced_total / n_sequences,
        "rar_active": bool(model.config.tokenizer.use_rar),
        "rar_fired": rar_total > 0,
        "rar_adjusted_fraction": rar_total / n_sequences,
        "effective_threshold_mean": threshold_total / n_sequences,
    }
