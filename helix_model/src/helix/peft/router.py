"""Adapter routing: known-domain selection and a learned mixture-of-LoRA gate.

At inference, if the domain is known we activate its expert directly. For unknown
domains a small gate scores the pooled representation over the registered adapters and
mixes them (softmax), so the model degrades gracefully to the nearest experts.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from helix.peft.lora import set_active_adapter, set_lora_mixture


def route_known(model: nn.Module, domain: str | None) -> None:
    """Activate the expert for a known domain (``None`` -> base model only)."""
    set_active_adapter(model, domain)


class LearnedRouter(nn.Module):
    """A softmax gate over adapters, conditioned on the pooled representation."""

    def __init__(self, hidden_size: int, adapter_names: list[str]):
        super().__init__()
        self.adapter_names = list(adapter_names)
        self.gate = nn.Linear(hidden_size, len(adapter_names))

    def weights(self, pooled: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return per-sample mixture weights ``{name: (B,)}`` from pooled features."""
        w = torch.softmax(self.gate(pooled), dim=-1)  # (B, n_adapters)
        return {name: w[:, i] for i, name in enumerate(self.adapter_names)}

    def route(self, model: nn.Module, pooled: torch.Tensor) -> None:
        """Compute the mixture from ``pooled`` and install it on the model's adapters."""
        set_lora_mixture(model, self.weights(pooled))


def mixture_class_logits(
    weights: torch.Tensor, head_logits: list[torch.Tensor]
) -> torch.Tensor:
    """Soft-mix per-expert class logits.

    ``weights`` is ``(B, K)`` and every tensor in ``head_logits`` is ``(B, C)``
    with the same ``C``. This is the mixture prediction. It is not the argmax
    expert's logits.
    """
    if len(head_logits) != weights.shape[-1]:
        raise ValueError("mixture weights and head logits must have the same expert count")
    mixed = head_logits[0] * weights[:, :1]
    for index, logits in enumerate(head_logits[1:], start=1):
        mixed = mixed + logits * weights[:, index : index + 1]
    return mixed
