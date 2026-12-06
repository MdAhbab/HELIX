"""Parameter-efficient continual learning (LoRA experts + anti-interference)."""

from __future__ import annotations

from helix.peft.continual import ContinualLearner, ContinualResult, TaskSpec
from helix.peft.ewc import FisherEWC, compute_diagonal_fisher
from helix.peft.lora import (
    LoRALinear,
    adapter_named_parameters,
    add_adapter,
    freeze_base_model,
    inject_lora,
    iter_lora,
    lora_parameters,
    set_active_adapter,
    set_lora_mixture,
    trainable_parameter_fraction,
)
from helix.peft.metrics import continual_metrics
from helix.peft.orthogonality import orthogonality_loss
from helix.peft.registry import AdapterRegistry, load_continual, save_continual
from helix.peft.replay import ReservoirBuffer
from helix.peft.router import LearnedRouter, route_known

__all__ = [
    "AdapterRegistry",
    "ContinualLearner",
    "ContinualResult",
    "FisherEWC",
    "LearnedRouter",
    "LoRALinear",
    "ReservoirBuffer",
    "TaskSpec",
    "add_adapter",
    "adapter_named_parameters",
    "compute_diagonal_fisher",
    "continual_metrics",
    "freeze_base_model",
    "inject_lora",
    "iter_lora",
    "load_continual",
    "lora_parameters",
    "orthogonality_loss",
    "route_known",
    "save_continual",
    "set_active_adapter",
    "set_lora_mixture",
    "trainable_parameter_fraction",
]
