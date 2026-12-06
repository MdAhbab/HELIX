"""Frozen linear probing.

Evaluates representation quality without touching the backbone: extract frozen pooled
embeddings and fit a linear classifier. Two backends: a fast scikit-learn logistic
regression (default) or a torch linear head trained by SGD.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch.nn as nn

from helix.config.schema import DataConfig, EvalConfig
from helix.data.dataset import HelixDataset
from helix.eval.metrics import classification_metrics
from helix.eval.supervised import (
    evaluate_classifier,
    extract_embeddings,
    train_classifier_head,
)
from helix.model.helix import HelixModel


def linear_probe_sklearn(
    model: HelixModel, train_ds: HelixDataset, test_ds: HelixDataset,
    data_config: DataConfig, device, *, metrics: list[str] | None = None,
    batch_size: int = 16, seed: int = 0, return_predictions: bool = False,
) -> dict[str, float] | tuple[dict[str, float], list[dict[str, Any]]]:
    """Fit a logistic-regression probe on frozen embeddings."""
    from sklearn.linear_model import LogisticRegression

    x_tr, y_tr = extract_embeddings(model, train_ds, data_config, device, batch_size)
    x_te, y_te = extract_embeddings(model, test_ds, data_config, device, batch_size)
    if x_tr.size == 0 or x_te.size == 0 or np.unique(y_tr).size < 2:
        return ({}, []) if return_predictions else {}
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(x_tr, y_tr)
    y_pred = clf.predict(x_te)
    y_prob = clf.predict_proba(x_te)
    metric_values = classification_metrics(y_te, y_pred, y_prob, metrics)
    if not return_predictions:
        return metric_values
    labeled_records = [
        record for record in test_ds.records if record.function_label is not None
    ]
    rows = [
        {
            "record_id": record.record_id or f"idx{index}",
            "source_split": record.meta.get("source_split"),
            "ortholog_group": record.ortholog_group,
            "true_label": int(y_te[index]),
            "predicted_label": int(y_pred[index]),
            "probabilities": y_prob[index].tolist(),
        }
        for index, record in enumerate(labeled_records)
    ]
    return metric_values, rows


def linear_probe_torch(
    model: HelixModel, train_ds: HelixDataset, test_ds: HelixDataset,
    n_classes: int, data_config: DataConfig, eval_config: EvalConfig, device,
    *, return_predictions: bool = False, seed: int = 0,
) -> dict[str, float] | tuple[dict[str, float], list[dict[str, Any]]]:
    """Train a torch linear head on frozen embeddings (SGD backend)."""
    hidden = model.config.backbone.hidden_size
    head = nn.Linear(hidden, n_classes).to(device)
    train_classifier_head(
        model, train_ds, head, list(head.parameters()), data_config, device,
        steps=eval_config.probe_max_steps, batch_size=eval_config.batch_size,
        train_backbone=False, seed=seed,
    )
    return evaluate_classifier(
        model,
        test_ds,
        head,
        data_config,
        device,
        eval_config.batch_size,
        eval_config.metrics,
        return_predictions=return_predictions,
    )
