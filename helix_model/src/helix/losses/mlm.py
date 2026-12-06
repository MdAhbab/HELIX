"""Masked-language-model reconstruction loss.

Span-masked nucleotide reconstruction on the up-sampled, base-resolution logits.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from helix.data.masking import IGNORE_INDEX


def mlm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over masked positions only.

    ``logits`` (B, L, V), ``labels`` (B, L) with ``IGNORE_INDEX`` off-mask. Returns a
    scalar; a zero (grad-carrying) tensor if the batch has no masked positions. The
    mean is a sum over a clamped count, so an empty batch needs no host-side check.
    """
    v = logits.shape[-1]
    flat = labels.reshape(-1)
    total = F.cross_entropy(
        logits.reshape(-1, v).float(),
        flat,
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )
    return total / flat.ne(IGNORE_INDEX).sum().clamp_min(1)


def mlm_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fraction of masked positions predicted correctly (for logging/eval)."""
    mask = labels != IGNORE_INDEX
    if mask.sum() == 0:
        return 0.0
    pred = logits.argmax(dim=-1)
    return (pred[mask] == labels[mask]).float().mean().item()
