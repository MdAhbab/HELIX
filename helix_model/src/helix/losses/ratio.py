"""Compression-ratio control loss (H-Net).

Steers the mean boundary probability toward ``1/N`` so the tokenizer compresses by the
target factor ``N`` (rho) without hard constraints:

    L_ratio = N/(N-1) [ (N-1) F G + (1 - F)(1 - G) ]

with ``F`` the fraction of hard boundaries and ``G`` the mean boundary probability,
both over valid (non-pad) positions. As in H-Net, ``F`` is a non-differentiable
statistic of the hard decisions and only ``G`` carries the gradient, which is
``N/(N-1) [(N-1) F - (1 - F)] = N/(N-1) (N F - 1)`` per unit of ``G``: it pushes the
router probabilities down while too many boundaries open and up while too few do.
"""

from __future__ import annotations

import torch

from helix.vocab import Modality


def _ratio_loss_masked(
    boundaries: torch.Tensor,
    boundary_prob: torch.Tensor,
    valid: torch.Tensor,
    n: float,
    *,
    ste_f: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(loss, denom)`` for a single float mask ``valid`` without host syncs."""
    denom = valid.sum()
    safe_denom = denom.clamp_min(1.0)
    frac = (boundaries * valid).sum() / safe_denom  # F
    if not ste_f:
        frac = frac.detach()
    p_bar = (boundary_prob * valid).sum() / safe_denom  # G, differentiable in the router
    loss = (n / (n - 1.0)) * ((n - 1.0) * frac * p_bar + (1.0 - frac) * (1.0 - p_bar))
    return loss, denom


def ratio_loss(
    boundaries: torch.Tensor,  # (B, L) hard boundaries (or the hard-forward STE gate)
    boundary_prob: torch.Tensor,  # (B, L) p_t
    mask: torch.Tensor,  # (B, L) bool
    target_compression: float,
    *,
    ste_f: bool = False,
    modality: torch.Tensor | None = None,
    per_modality: bool = False,
) -> torch.Tensor:
    """H-Net ratio loss; ``ste_f=True`` is the older HELIX variant.

    With ``ste_f=False`` (default, H-Net) ``F`` is detached. With ``ste_f=True`` and a
    straight-through gate as ``boundaries``, ``F`` is differentiable too, which adds a
    gradient proportional to ``(N G - 1)`` on top of H-Net's ``(N F - 1)``.

    When ``per_modality=True`` and ``modality`` is provided, the ratio loss is computed
    separately over valid DNA positions and valid RNA positions and averaged across the
    present modalities (with zero device-to-host syncs). This keeps both modalities
    anchored to ``target_compression`` when DNA and RNA use different routing rules.
    """
    n = float(target_compression)
    if n <= 1.0:
        return boundary_prob.sum() * 0.0
    dtype = boundary_prob.dtype
    if per_modality and modality is not None:
        mask_bool = mask.bool()
        valid_dna = (mask_bool & modality.eq(Modality.DNA)).to(dtype)
        valid_rna = (mask_bool & modality.eq(Modality.RNA)).to(dtype)
        loss_dna, denom_dna = _ratio_loss_masked(boundaries, boundary_prob, valid_dna, n, ste_f=ste_f)
        loss_rna, denom_rna = _ratio_loss_masked(boundaries, boundary_prob, valid_rna, n, ste_f=ste_f)
        has_dna = (denom_dna > 0).to(dtype)
        has_rna = (denom_rna > 0).to(dtype)
        active = (has_dna + has_rna).clamp_min(1.0)
        return (loss_dna * has_dna + loss_rna * has_rna) / active
    valid = mask.to(dtype)
    loss, _ = _ratio_loss_masked(boundaries, boundary_prob, valid, n, ste_f=ste_f)
    return loss
