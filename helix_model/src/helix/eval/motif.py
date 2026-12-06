"""Curated motif-label validation with a deterministic random-filter control.

Two readouts score a checkpoint against curated ``motif_labels``:

* ``probe`` (default in the CLI): per-motif logistic regressions fitted on the
  training split's max-pooled PWM-filter activations and scored on the evaluation
  split. It needs no presence head and learns the filter-to-motif mapping, so it
  applies equally to ``full``, ``no_motif_bank``, and ``random_filter_control``.
* ``head``: the motif-presence head's own probabilities. Output ``i`` is compared
  with curated label ``i``, which is meaningful only when pretraining used the same
  curated label mapping.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from helix.config.schema import DataConfig
from helix.data.collate import Collator
from helix.data.dataset import HelixDataset
from helix.model.helix import HelixModel
from helix.utils.env import inference_autocast


def _macro_scores(targets: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    auroc, auprc = [], []
    for index in range(targets.shape[1]):
        y_true = targets[:, index]
        if np.unique(y_true).size < 2:
            continue
        auroc.append(float(roc_auc_score(y_true, scores[:, index])))
        auprc.append(float(average_precision_score(y_true, scores[:, index])))
    if not auroc:
        raise ValueError(
            "Motif validation needs at least one motif with positive and negative labels"
        )
    return {
        "macro_auroc": float(np.mean(auroc)),
        "macro_auprc": float(np.mean(auprc)),
        "n_evaluable_motifs": float(len(auroc)),
    }


def model_with_random_filters(model: HelixModel, seed: int) -> HelixModel:
    """Copy ``model`` and replace only the PWM filter bank with a seeded draw.

    The presence readout and the rest of the network stay at the checkpoint
    values, so the control isolates the learned filters.
    """
    clone = copy.deepcopy(model)
    module = clone.motif_module
    generator = torch.Generator()
    generator.manual_seed(seed)
    noise = torch.randn(
        module.filter_logits.shape,
        generator=generator,
        dtype=module.filter_logits.dtype,
    )
    with torch.no_grad():
        module.filter_logits.copy_(noise * 0.1)
        module.threshold.zero_()
    return clone


@torch.no_grad()
def _filter_features(
    model: HelixModel,
    dataset: HelixDataset,
    data_config: DataConfig,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Max-pooled PWM activations ``(N, K)``, targets ``(N, M)``, and row ids."""
    model.eval()
    collator = Collator(data_config.pad_to_multiple)
    features, targets, rows = [], [], []
    for start in range(0, len(dataset), batch_size):
        batch = collator(
            [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
        )
        if "motif_labels" not in batch:
            continue
        labeled = batch["has_motif_labels"]
        if not bool(labeled.any()):
            continue
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        modality = batch["modality"].to(device) if "modality" in batch else None
        activations, _, _ = model.motif_module(model.one_hot_acgt(input_ids), mask, modality)
        pooled = activations.amax(dim=1)  # activations are >= 0 and zero on padding
        features.append(pooled[labeled.to(device)].float().cpu().numpy())
        targets.append(batch["motif_labels"][labeled].numpy())
        for batch_index in torch.nonzero(labeled, as_tuple=False).flatten().tolist():
            rows.append(
                {
                    "record_id": batch["record_ids"][batch_index],
                    "source_split": batch["source_splits"][batch_index],
                }
            )
    if not features:
        raise ValueError("No curated motif labels were found in the selected split")
    return np.concatenate(features), np.concatenate(targets), rows


def _probe_readout(
    model: HelixModel,
    train_dataset: HelixDataset,
    dataset: HelixDataset,
    data_config: DataConfig,
    device: torch.device,
    batch_size: int,
    seed: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    from sklearn.linear_model import LogisticRegression

    x_train, y_train, _ = _filter_features(model, train_dataset, data_config, device, batch_size)
    x_eval, y_eval, rows = _filter_features(model, dataset, data_config, device, batch_size)
    if y_train.shape[1] != y_eval.shape[1]:
        raise ValueError("Training and evaluation motif label dimensions differ")
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0] = 1.0
    x_train, x_eval = (x_train - mean) / scale, (x_eval - mean) / scale
    scores = np.full(y_eval.shape, np.nan)
    fitted = np.zeros(y_train.shape[1], dtype=bool)
    for index in range(y_train.shape[1]):
        if np.unique(y_train[:, index]).size < 2:
            continue  # a motif absent (or always present) in training cannot be probed
        probe = LogisticRegression(max_iter=1000, random_state=seed)
        probe.fit(x_train, y_train[:, index])
        scores[:, index] = probe.predict_proba(x_eval)[:, 1]
        fitted[index] = True
    metrics = _macro_scores(y_eval[:, fitted], scores[:, fitted])
    metrics["n_probe_features"] = float(x_train.shape[1])
    for row, target, score in zip(rows, y_eval, scores, strict=True):
        row["targets"] = target.tolist()
        row["probabilities"] = [None if np.isnan(value) else float(value) for value in score]
    return metrics, rows


@torch.no_grad()
def validate_motifs(
    model: HelixModel,
    dataset: HelixDataset,
    data_config: DataConfig,
    device: torch.device,
    *,
    batch_size: int = 16,
    seed: int = 0,
    randomize_filters: bool = False,
    readout: str = "head",
    train_dataset: HelixDataset | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate curated motif labels with the ``head`` or ``probe`` readout.

    ``randomize_filters`` scores a copy whose PWM bank was reinitialized. The
    caller's checkpoint is left unchanged. The probe readout needs ``train_dataset``.
    """
    if readout not in {"head", "probe"}:
        raise ValueError("readout must be 'head' or 'probe'")
    if randomize_filters:
        model = model_with_random_filters(model, seed)
    if readout == "probe":
        if train_dataset is None or len(train_dataset) == 0:
            raise ValueError("The probe readout needs a non-empty training split")
        return _probe_readout(
            model, train_dataset, dataset, data_config, device, batch_size, seed
        )
    model.eval()
    collator = Collator(data_config.pad_to_multiple)
    targets, scores = [], []
    rows: list[dict[str, Any]] = []
    for start in range(0, len(dataset), batch_size):
        batch = collator(
            [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
        )
        if "motif_labels" not in batch:
            continue
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        with inference_autocast(model, device):
            output = model(
                batch["input_ids"],
                batch["attention_mask"],
                batch.get("modality"),
                batch.get("strand"),
                batch.get("aux_tracks"),
            )
        if output.presence_logits is None:
            raise ValueError(
                "The head readout requires the motif-presence head; this checkpoint has "
                "none (for example no_motif_bank). Use the probe readout."
            )
        labeled = batch["has_motif_labels"]
        if not bool(labeled.any()):
            continue
        probability = torch.sigmoid(output.presence_logits[labeled].float()).cpu().numpy()
        target = batch["motif_labels"][labeled].cpu().numpy()
        if probability.shape[1] != target.shape[1]:
            raise ValueError(
                "Motif head and curated label dimensions differ: "
                f"{probability.shape[1]} != {target.shape[1]}"
            )
        targets.append(target)
        scores.append(probability)
        labeled_indices = torch.nonzero(labeled, as_tuple=False).flatten().tolist()
        for local_index, batch_index in enumerate(labeled_indices):
            rows.append(
                {
                    "record_id": batch["record_ids"][batch_index],
                    "source_split": batch["source_splits"][batch_index],
                    "targets": target[local_index].tolist(),
                    "probabilities": probability[local_index].tolist(),
                }
            )

    if not targets:
        raise ValueError("No curated motif labels were found in the selected split")
    y_true = np.concatenate(targets)
    y_score = np.concatenate(scores)
    return _macro_scores(y_true, y_score), rows
