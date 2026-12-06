"""Latent prediction: predict the clean input's encoder states from the masked input's.

A JEPA-style term (JEPA-DNA, Feb 2026, adapted). The context is the model's own masked
input; the target is the same window without corruption, encoded by the same network
under ``torch.no_grad`` (stop-gradient, no EMA teacher; SIGReg or MLM keep the states
from collapsing). The predictor's outputs are compared with the targets at the masked
positions and on the pooled state. Targets are standardized per feature over the
selected rows first, so a direction shared by every state (a norm bias, say) cannot be
"predicted" for free; the loss is then the mean squared error, about 1 for a constant
prediction. Masked positions enter as weights, not by indexing, so the term adds no
device-to-host sync.
"""

from __future__ import annotations

import torch


def _masked_standardize(target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Standardize ``target`` (..., H) per feature over the rows where ``weight`` (..., 1) is 1."""
    dims = tuple(range(target.dim() - 1))
    count = weight.sum().clamp_min(1.0)
    mean = (target * weight).sum(dims, keepdim=True) / count
    var = ((target - mean).square() * weight).sum(dims, keepdim=True) / count
    return (target - mean) / var.sqrt().clamp_min(1e-4)


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    per_row = (pred - target).square().mean(dim=-1, keepdim=True)
    return (per_row * weight).sum() / weight.sum().clamp_min(1.0)


def latent_prediction_loss(
    pred_tokens: torch.Tensor,  # (B, L, H) predictor output on the context states
    target_tokens: torch.Tensor,  # (B, L, H) clean-input states (no grad)
    positions: torch.Tensor,  # (B, L) bool: masked positions to predict
    pred_global: torch.Tensor,  # (B, H) predictor output on the pooled context state
    target_global: torch.Tensor,  # (B, H) pooled clean-input state (no grad)
    *,
    global_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (loss, token term, global term); the token term is 0 without positions."""
    weight = positions.unsqueeze(-1).float()
    target = _masked_standardize(target_tokens.detach().float(), weight)
    token = _masked_mse(pred_tokens.float(), target, weight)
    rows = torch.ones_like(pred_global[:, :1], dtype=torch.float32)
    glob = _masked_mse(
        pred_global.float(), _masked_standardize(target_global.detach().float(), rows), rows
    )
    loss = (1.0 - global_weight) * token + global_weight * glob
    return loss, token.detach(), glob.detach()
