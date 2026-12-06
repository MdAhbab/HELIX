"""Downstream fine-tuning: LoRA (PEFT) and full fine-tuning."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from helix.config.schema import DataConfig, EvalConfig, PeftConfig
from helix.data.dataset import HelixDataset
from helix.eval.supervised import evaluate_classifier, train_classifier_head
from helix.model.helix import HelixModel
from helix.peft.lora import (
    add_adapter,
    freeze_base_model,
    inject_lora,
    lora_parameters,
    set_active_adapter,
    trainable_parameter_fraction,
)


def lora_finetune(
    model: HelixModel, train_ds: HelixDataset, test_ds: HelixDataset, n_classes: int,
    peft_config: PeftConfig, data_config: DataConfig, eval_config: EvalConfig, device,
    *, steps: int = 300, lr: float = 1e-3, batch_size: int = 16, adapter_name: str = "ft",
    return_predictions: bool = False, seed: int = 0,
) -> dict[str, float] | tuple[dict[str, float], list[dict[str, Any]]]:
    """Attach a LoRA expert + head and train only those (<1% params)."""
    inject_lora(model, peft_config.target_modules)
    freeze_base_model(model)
    add_adapter(model, adapter_name, peft_config.lora_rank, peft_config.lora_alpha, peft_config.lora_dropout)
    set_active_adapter(model, adapter_name)
    head = nn.Linear(model.config.backbone.hidden_size, n_classes).to(device)
    params = list(lora_parameters(model, adapter_name)) + list(head.parameters())
    train_classifier_head(
        model, train_ds, head, params, data_config, device,
        steps=steps, lr=lr, batch_size=batch_size, train_backbone=True, seed=seed,
    )
    evaluation = evaluate_classifier(
        model,
        test_ds,
        head,
        data_config,
        device,
        batch_size,
        eval_config.metrics,
        return_predictions=return_predictions,
    )
    if return_predictions:
        if not isinstance(evaluation, tuple):
            raise TypeError("Prediction mode did not return prediction rows")
        metrics, predictions = evaluation
    else:
        if isinstance(evaluation, tuple):
            raise TypeError("Metric mode returned prediction rows")
        metrics = evaluation
        predictions = []
    metrics["trainable_fraction"] = trainable_parameter_fraction(model)
    return (metrics, predictions) if return_predictions else metrics


def full_finetune(
    model: HelixModel, train_ds: HelixDataset, test_ds: HelixDataset, n_classes: int,
    data_config: DataConfig, eval_config: EvalConfig, device,
    *, steps: int = 300, lr: float = 1e-4, batch_size: int = 16,
    return_predictions: bool = False, seed: int = 0,
) -> dict[str, float] | tuple[dict[str, float], list[dict[str, Any]]]:
    """Unfreeze and train the whole model plus a head (for data-abundant tasks)."""
    for p in model.parameters():
        p.requires_grad_(True)
    head = nn.Linear(model.config.backbone.hidden_size, n_classes).to(device)
    params = list(model.parameters()) + list(head.parameters())
    train_classifier_head(
        model, train_ds, head, params, data_config, device,
        steps=steps, lr=lr, batch_size=batch_size, train_backbone=True, seed=seed,
    )
    evaluation = evaluate_classifier(
        model,
        test_ds,
        head,
        data_config,
        device,
        batch_size,
        eval_config.metrics,
        return_predictions=return_predictions,
    )
    if return_predictions:
        if not isinstance(evaluation, tuple):
            raise TypeError("Prediction mode did not return prediction rows")
        metrics, predictions = evaluation
    else:
        if isinstance(evaluation, tuple):
            raise TypeError("Metric mode returned prediction rows")
        metrics = evaluation
        predictions = []
    metrics["trainable_fraction"] = 1.0
    return (metrics, predictions) if return_predictions else metrics
