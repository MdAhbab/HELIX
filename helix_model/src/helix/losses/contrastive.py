"""Contrastive objectives: InfoNCE (instance) and supervised contrast (function).

Both operate on L2-normalised projection-head embeddings ``z``. InfoNCE pulls the two
augmented views of the same sequence together; SupCon pulls together
*all* sequences sharing a function label, across species/condition (L_SupCon), which is
the domain-generalisation signal.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """NT-Xent over a batch: view ``z2[i]`` is the positive for ``z1[i]`` and vice versa.

    ``z1``, ``z2`` are ``(B, p)`` and assumed L2-normalised. Negatives are all other
    samples in the concatenated ``2B`` set.
    """
    b = z1.shape[0]
    if b < 2:
        return z1.sum() * 0.0
    z = torch.cat([z1, z2], dim=0)  # (2B, p)
    sim = (z @ z.t()) / temperature  # (2B, 2B)
    self_mask = torch.eye(2 * b, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))
    targets = torch.cat(
        [torch.arange(b, 2 * b), torch.arange(0, b)]
    ).to(z.device)
    return F.cross_entropy(sim, targets)


def supervised_contrastive(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.1,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al. 2020).

    ``features`` (N, p) L2-normalised; ``labels`` (N,) integer function ids; ``valid``
    (N,) bool marks which samples carry a function label. Anchors with no same-label
    positive are skipped. Returns a scalar (grad-carrying zero if no valid pairs).
    The reductions are masked rather than branched, so the loss never syncs with the
    device to inspect its inputs.
    """
    n = features.shape[0]
    device = features.device
    if valid is None:
        valid = torch.ones(n, dtype=torch.bool, device=device)
    valid = valid.bool()

    sim = (features @ features.t()) / temperature  # (N, N)
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()  # stability

    self_mask = torch.eye(n, dtype=torch.bool, device=device)
    label_eq = labels[:, None] == labels[None, :]
    valid_pair = valid[:, None] & valid[None, :]
    positive_mask = label_eq & valid_pair & ~self_mask
    logits_mask = valid_pair & ~self_mask  # denominator candidates

    exp_sim = torch.exp(sim) * logits_mask
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12))

    pos_counts = positive_mask.sum(dim=1)
    anchor = (pos_counts > 0).to(log_prob.dtype)
    mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / pos_counts.clamp_min(1)
    return -(mean_log_prob_pos * anchor).sum() / anchor.sum().clamp_min(1.0)
