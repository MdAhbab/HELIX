"""Gradient Reversal Layer (Ganin & Lempitsky) for domain-adversarial training.

Identity on the forward pass; multiplies the gradient by ``-lambda`` on the backward
pass. Placing it before the domain classifier makes the encoder learn features the
domain classifier *cannot* use, removing species/condition nuisance.
"""

from __future__ import annotations

import torch


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradientReversal.apply(x, lambd)
