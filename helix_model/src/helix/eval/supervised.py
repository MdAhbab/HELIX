"""Shared supervised-evaluation machinery: embed, train a head, score.

Used by linear probing, LoRA fine-tuning and full fine-tuning. Classification labels
come from the dataset's ``function`` field (0-indexed within a task). On CUDA every
forward autocasts with the model's training dtype (``model.compute_dtype``); FP16
head training uses a ``GradScaler``. CPU runs stay in FP32.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.config.schema import DataConfig
from helix.data.collate import Collator
from helix.data.dataset import HelixDataset
from helix.eval.metrics import classification_metrics
from helix.model.helix import HelixModel
from helix.utils.env import inference_autocast


def _iter_batches(dataset: HelixDataset, collator: Collator, batch_size: int):
    for start in range(0, len(dataset), batch_size):
        idx = range(start, min(start + batch_size, len(dataset)))
        yield collator([dataset[i] for i in idx])


def _to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


@torch.no_grad()
def extract_embeddings(
    model: HelixModel, dataset: HelixDataset, data_config: DataConfig,
    device: torch.device, batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Return frozen pooled embeddings ``X`` (N, h) and labels ``y`` (N,)."""
    model.eval()
    collator = Collator(data_config.pad_to_multiple)
    xs, ys = [], []
    for batch in _iter_batches(dataset, collator, batch_size):
        batch = _to_device(batch, device)
        with inference_autocast(model, device):
            pooled, _ = model.embed_sequence(
                batch["input_ids"], batch["attention_mask"],
                batch.get("modality"), batch.get("strand"),
                batch.get("aux_tracks"),
            )
        valid = batch["has_function"]
        if bool(valid.any()):
            xs.append(pooled[valid].float().cpu().numpy())
            ys.append(batch["function"][valid].cpu().numpy())
    if not xs:
        return (
            np.empty((0, model.config.backbone.hidden_size), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    return np.concatenate(xs), np.concatenate(ys)


def train_classifier_head(
    model: HelixModel,
    dataset: HelixDataset,
    head: nn.Module,
    trainable_params: list,
    data_config: DataConfig,
    device: torch.device,
    *,
    steps: int = 200,
    lr: float = 1e-3,
    batch_size: int = 16,
    train_backbone: bool = False,
    seed: int = 0,
) -> None:
    """Train ``trainable_params`` for ``steps`` mini-batches.

    Batches are drawn from a seeded permutation that is redrawn every epoch, so a
    short schedule samples the whole training split instead of the first rows of
    a file that may be ordered by class.
    """
    collator = Collator(data_config.pad_to_multiple)
    opt = torch.optim.AdamW(trainable_params, lr=lr)
    model.train() if train_backbone else model.eval()
    head.train()
    n = len(dataset)
    if n == 0:
        return
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    position = 0
    ctx = torch.enable_grad()
    # FP16 autocast (e.g. a T4) needs loss scaling; BF16 and FP32 do not.
    fp16 = getattr(inference_autocast(model, device), "fast_dtype", None) == torch.float16
    scaler = torch.amp.GradScaler(enabled=fp16)
    for _ in range(steps):
        if position >= n:
            order = rng.permutation(n)
            position = 0
        indices = order[position : position + batch_size]
        position += batch_size
        batch = _to_device(collator([dataset[int(i)] for i in indices]), device)
        with ctx, inference_autocast(model, device):
            pooled, _ = model.embed_sequence(
                batch["input_ids"], batch["attention_mask"],
                batch.get("modality"), batch.get("strand"),
                batch.get("aux_tracks"),
            )
            if not train_backbone:
                pooled = pooled.detach()
            valid = batch["has_function"]
            if not bool(valid.any()):
                continue
            logits = head(pooled[valid])
            loss = F.cross_entropy(logits, batch["function"][valid])
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()


@torch.no_grad()
def evaluate_classifier(
    model: HelixModel, dataset: HelixDataset, head: nn.Module,
    data_config: DataConfig, device: torch.device, batch_size: int = 16,
    metrics: list[str] | None = None,
    *,
    return_predictions: bool = False,
) -> dict[str, float] | tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    head.eval()
    collator = Collator(data_config.pad_to_multiple)
    preds, probs, trues = [], [], []
    rows: list[dict[str, Any]] = []
    for batch in _iter_batches(dataset, collator, batch_size):
        batch = _to_device(batch, device)
        with inference_autocast(model, device):
            pooled, _ = model.embed_sequence(
                batch["input_ids"], batch["attention_mask"],
                batch.get("modality"), batch.get("strand"),
                batch.get("aux_tracks"),
            )
            logits = head(pooled).float()
        p = torch.softmax(logits, dim=-1)
        predicted = logits.argmax(-1)
        valid = batch["has_function"]
        preds.append(predicted[valid].cpu().numpy())
        probs.append(p[valid].cpu().numpy())
        trues.append(batch["function"][valid].cpu().numpy())
        for index in torch.nonzero(valid, as_tuple=False).flatten().tolist():
            rows.append(
                {
                    "record_id": batch["record_ids"][index],
                    "source_split": batch["source_splits"][index],
                    "ortholog_group": batch["ortholog_groups"][index],
                    "true_label": int(batch["function"][index].item()),
                    "predicted_label": int(predicted[index].item()),
                    "probabilities": p[index].cpu().tolist(),
                }
            )
    if not trues:
        return ({}, []) if return_predictions else {}
    y_true = np.concatenate(trues)
    y_pred = np.concatenate(preds)
    y_prob = np.concatenate(probs)
    metric_values = classification_metrics(y_true, y_pred, y_prob, metrics)
    return (metric_values, rows) if return_predictions else metric_values
