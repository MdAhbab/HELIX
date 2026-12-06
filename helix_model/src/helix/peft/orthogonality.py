"""O-LoRA orthogonality regularisation (Wang et al. 2023).

Encourages the current task's LoRA subspace to be orthogonal to those of prior tasks,
limiting interference:  L_perp = sum_{t' < t} || A_t A_{t'}^T ||_F^2.
"""

from __future__ import annotations

import torch

from helix.peft.lora import iter_lora


def orthogonality_loss(model, current: str, priors: list[str]) -> torch.Tensor:
    total = None
    for m in iter_lora(model):
        if current not in m.adapters:
            continue
        a_cur = m.adapters[current].A  # (r, in)
        for pn in priors:
            if pn in m.adapters:
                a_prev = m.adapters[pn].A.detach()
                term = (a_cur @ a_prev.t()).pow(2).sum()
                total = term if total is None else total + term
    if total is None:
        # No priors yet -> a grad-carrying zero anchored to a current-adapter param.
        for m in iter_lora(model):
            if current in m.adapters:
                return m.adapters[current].A.sum() * 0.0
        return torch.zeros(())
    return total
