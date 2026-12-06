"""Optional RNA secondary-structure auxiliary loss.

Per-position cross-entropy over structure states (e.g. unpaired / paired). Active only
when the batch supplies ``structure`` labels; disabled by default (lambda_struct=0).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def structure_loss(
    struct_logits: torch.Tensor,  # (B, L, S)
    struct_labels: torch.Tensor,  # (B, L) with -100 to ignore
    ignore_index: int = -100,
) -> torch.Tensor:
    """Mean cross-entropy over labelled positions; zero (grad-carrying) when none."""
    s = struct_logits.shape[-1]
    flat = struct_labels.reshape(-1)
    total = F.cross_entropy(
        struct_logits.reshape(-1, s).float(),
        flat,
        ignore_index=ignore_index,
        reduction="sum",
    )
    return total / flat.ne(ignore_index).sum().clamp_min(1)
