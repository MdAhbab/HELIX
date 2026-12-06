"""Contribution-score attribution over motif activations.

Grad x activation attribution: phi_i = sum_f a^(f)_i * d(target)/d(a^(f)_i). The target
defaults to the total motif-presence logit, so phi highlights the positions whose motif
activations drive the model's motif calls. Returns per-filter and per-position scores.
"""

from __future__ import annotations

import torch

from helix.model.helix import HelixModel


def contribution_scores(
    model: HelixModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    target: str = "presence",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (phi (B, L, K) filter contributions, per-position importance (B, L))."""
    mask = attention_mask.bool()
    one_hot = model.one_hot_acgt(input_ids)
    a, s, presence = model.motif_module(one_hot, mask)
    a.retain_grad()

    if target == "presence":
        scalar = presence.sum()
    elif target == "activation":
        scalar = a.sum()
    else:
        raise ValueError(f"Unknown attribution target: {target}")

    model.zero_grad(set_to_none=True)
    scalar.backward()
    grad = a.grad if a.grad is not None else torch.zeros_like(a)
    phi = a.detach() * grad.detach()  # (B, L, K)
    per_position = phi.sum(dim=-1)
    return phi, per_position
