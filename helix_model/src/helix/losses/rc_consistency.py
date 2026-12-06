"""Reverse-complement consistency loss.

A DNA sequence and its reverse complement carry the same biology, so their pooled
embeddings should match. This complements (or substitutes for) an RC-equivariant
backbone. The trainer supplies the embedding of the RC'd batch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rc_consistency_loss(
    z: torch.Tensor, z_rc: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Mean-squared error between an embedding and its reverse-complement embedding.

    When ``mask`` ``(B,)`` is given, averages only over active rows (e.g. DNA only,
    leaving directional single-stranded RNA unconstrained), returning zero when empty.
    """
    if mask is None:
        return F.mse_loss(z, z_rc)
    weights = mask.to(z.dtype)
    per_row = (z - z_rc).pow(2).mean(dim=-1)
    return (per_row * weights).sum() / weights.sum().clamp_min(1.0)
