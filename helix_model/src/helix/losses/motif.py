"""Motif-presence specialisation loss.

Multi-label binary cross-entropy encouraging the motif module to fire on the motifs
actually present in each sequence. Without curated labels, the targets are weak and
per-window (:func:`weak_presence_targets`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def weak_presence_targets(activations: torch.Tensor, top_k: int = 0) -> torch.Tensor:
    """Per-window top-k weak motif-presence targets, shape ``(B, K)``.

    ``activations`` is ``(B, L, K)`` (non-negative, zero on padding). In each window a
    filter is "present" when its maximum activation is among the ``top_k`` largest of
    the window's ``K`` filter maxima and is positive. ``top_k <= 0`` means ``K // 8``
    (at least 1). Ties are broken by filter index.

    The older target, "the filter fired anywhere", was 1 for every filter in a 1-4 kb
    window, so it carried no information and only pushed the shared thresholds toward
    always firing. Ranking within the window keeps the target a pure function of the
    window (no running statistics, so exact resume is unaffected) while making it
    say which filters fire most strongly there. The positive fraction is ``top_k / K``
    at most; the composite loss logs it.
    """
    peak = activations.detach().amax(dim=1)  # (B, K)
    n_filters = peak.shape[-1]
    k = top_k if top_k > 0 else n_filters // 8
    k = max(1, min(k, n_filters))
    index = torch.sort(peak, dim=-1, descending=True, stable=True).indices[:, :k]
    targets = torch.zeros_like(peak).scatter_(1, index, 1.0)
    return targets * (peak > 0).to(peak.dtype)


def motif_presence_loss(
    presence_logits: torch.Tensor,
    motif_labels: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """BCE-with-logits between predicted and target motif presence multi-hot vectors.

    ``sample_weight`` (B,) selects which rows count (e.g. ``has_motif_labels``) without
    boolean indexing, so no host sync is needed to size the selection.
    """
    if presence_logits.shape != motif_labels.shape:
        # Dimension mismatch (e.g. label set differs from head) -> skip gracefully.
        return presence_logits.sum() * 0.0
    if sample_weight is None:
        return F.binary_cross_entropy_with_logits(
            presence_logits.float(), motif_labels.float()
        )
    per_row = F.binary_cross_entropy_with_logits(
        presence_logits.float(), motif_labels.float(), reduction="none"
    ).mean(dim=-1)
    weight = sample_weight.to(per_row.dtype)
    return (per_row * weight).sum() / weight.sum().clamp_min(1.0)
