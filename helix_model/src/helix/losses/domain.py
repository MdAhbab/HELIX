"""Domain-adversarial alignment and VICReg anti-collapse.

The domain classifier is fed through the gradient-reversal layer *inside the model*,
so this module only supplies the cross-entropy the classifier minimises (and the
encoder, via reversal, maximises). With ``conditional=True`` the CE is computed within
each function class and averaged (class-conditional alignment), so nuisance is removed
without erasing function structure. VICReg is added on the raw projector outputs to
prevent representational collapse under the adversarial pressure.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def domain_adversarial_loss(
    domain_logits: torch.Tensor,
    domain_labels: torch.Tensor,
    function_labels: torch.Tensor | None = None,
    conditional: bool = False,
) -> torch.Tensor:
    """Cross-entropy for the (gradient-reversed) domain classifier."""
    loss, _, _ = domain_adversarial_loss_with_diagnostics(
        domain_logits, domain_labels, function_labels, conditional
    )
    return loss


def domain_adversarial_loss_with_diagnostics(
    domain_logits: torch.Tensor,
    domain_labels: torch.Tensor,
    function_labels: torch.Tensor | None = None,
    conditional: bool = False,
    *,
    host_domain_labels: torch.Tensor | None = None,
    host_function_labels: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Return loss plus active and skipped function-stratum counts.

    Conditional alignment is never silently replaced by unconditional alignment.
    Every active function stratum must contain examples from at least two domains.
    Labels outside the classifier's class range are excluded and cannot crash the loss.

    Which strata are active depends only on the labels, so it is decided on CPU copies
    (``host_*_labels``, or the labels themselves when they already live on the CPU).
    The device side is one per-sample cross-entropy and a stratum-weight matmul, with
    no boolean indexing, so the loss adds no host syncs when host labels are given.
    """
    n_classes = domain_logits.shape[-1]
    zero = domain_logits.sum() * 0.0
    host_source = host_domain_labels if host_domain_labels is not None else domain_labels
    domains = host_source.detach().cpu()
    representable = (domains >= 0) & (domains < n_classes)
    rows: list[torch.Tensor] = []
    skipped = 0
    if not conditional:
        if domains[representable].unique().numel() < 2:
            return zero, 0, 1
        rows.append(representable.float() / representable.sum())
    else:
        if function_labels is None:
            return zero, 0, 0
        host_fn = host_function_labels if host_function_labels is not None else function_labels
        functions = host_fn.detach().cpu()
        # Class-conditional: average CE computed separately within each function group.
        for f in torch.unique(functions).tolist():
            if f < 0:  # unknown-function samples excluded from conditioning
                continue
            sel = (functions == f) & representable
            if int(sel.sum()) >= 2 and domains[sel].unique().numel() >= 2:
                rows.append(sel.float() / sel.sum())
            else:
                skipped += 1
        if not rows:
            return zero, 0, skipped
    weights = torch.stack(rows).to(domain_logits.device, non_blocking=True)  # (S, B)
    per_sample = F.cross_entropy(
        domain_logits.float(), domain_labels.clamp(0, n_classes - 1), reduction="none"
    )
    loss = (weights @ per_sample).mean()
    return loss, len(rows), skipped


def _off_diagonal(m: torch.Tensor) -> torch.Tensor:
    n = m.shape[0]
    return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def vicreg_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    sim_coeff: float = 25.0,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
) -> torch.Tensor:
    """VICReg (Bardes et al. 2022): invariance + variance + covariance regularisation.

    Expects raw (un-normalised) projector outputs, as in the original method.
    """
    z1, z2 = z1.float(), z2.float()
    n, d = z1.shape
    if n < 2:
        return z1.sum() * 0.0
    inv = F.mse_loss(z1, z2)

    std1 = torch.sqrt(z1.var(dim=0) + 1e-4)
    std2 = torch.sqrt(z2.var(dim=0) + 1e-4)
    var = torch.mean(F.relu(1.0 - std1)) + torch.mean(F.relu(1.0 - std2))

    z1c = z1 - z1.mean(dim=0)
    z2c = z2 - z2.mean(dim=0)
    cov1 = (z1c.t() @ z1c) / (n - 1)
    cov2 = (z2c.t() @ z2c) / (n - 1)
    cov = _off_diagonal(cov1).pow(2).sum() / d + _off_diagonal(cov2).pow(2).sum() / d

    return sim_coeff * inv + std_coeff * var + cov_coeff * cov
