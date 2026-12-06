"""SIGReg: sketched isotropic-Gaussian regularization (Balestriero & LeCun, LeJEPA 2025).

A non-contrastive anti-collapse term. The batch of embeddings is projected on random
unit directions; along each direction the Epps-Pulley statistic compares the empirical
characteristic function with that of N(0, 1),

    EP = N * integral |phi_N(t) - exp(-t^2 / 2)|^2 w(t) dt,   w(t) = exp(-t^2 / 2),

and the loss is the mean statistic over directions. Following the reference
implementation (lejepa.univariate.EppsPulley), the integral uses the integrand's
symmetry: a trapezoid rule on [0, t_max] with doubled interior weights. The directions
come from a generator seeded with the training step, so they change every step and a
resumed run draws the same ones.
"""

from __future__ import annotations

import torch


def sigreg_loss(
    x: torch.Tensor,
    step: int,
    *,
    num_slices: int = 256,
    knots: int = 17,
    t_max: float = 3.0,
) -> torch.Tensor:
    """Mean Epps-Pulley statistic of ``x`` (N, D) over ``num_slices`` random directions."""
    x = x.float()
    n, dim = x.shape
    device = x.device
    with torch.no_grad():
        generator = torch.Generator(device=device)
        generator.manual_seed(int(step))
        directions = torch.randn(dim, num_slices, generator=generator, device=device)
        directions = directions / directions.norm(p=2, dim=0, keepdim=True)
        t = torch.linspace(0.0, t_max, knots, device=device)
        dt = t_max / (knots - 1)
        weights = torch.full((knots,), 2.0 * dt, device=device)
        weights[0] = weights[-1] = dt
        phi = torch.exp(-0.5 * t.square())
        weights = weights * phi
    x_t = (x @ directions).unsqueeze(-1) * t  # (N, slices, knots)
    err = (x_t.cos().mean(0) - phi).square() + x_t.sin().mean(0).square()
    return ((err @ weights) * n).mean()
