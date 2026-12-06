"""Diagonal-Fisher Elastic Weight Consolidation (Kirkpatrick 2017).

After a task, we snapshot the shared trainable parameters and a diagonal Fisher
estimate (mean squared gradient of the task loss). Subsequent tasks pay a quadratic
penalty for moving important parameters:
L_EWC = (beta/2) sum_j F_j (phi_j - phi_j*)^2.
This is meaningful in shared-adapter mode. Isolated experts do not update prior
adapter parameters and therefore do not use this penalty.
"""

from __future__ import annotations

from collections.abc import Callable

import torch


def compute_diagonal_fisher(
    named_params: dict[str, torch.nn.Parameter],
    loss_fn: Callable[[], torch.Tensor],
    n_batches: int,
) -> dict[str, torch.Tensor]:
    """Estimate the diagonal Fisher by averaging squared gradients over ``n_batches``."""
    fisher = {name: torch.zeros_like(p) for name, p in named_params.items()}
    for _ in range(max(1, n_batches)):
        loss = loss_fn()
        grads = torch.autograd.grad(
            loss, list(named_params.values()), retain_graph=False, allow_unused=True
        )
        for (name, _), g in zip(named_params.items(), grads, strict=True):
            if g is not None:
                fisher[name] += g.detach().pow(2)
    for name in fisher:
        fisher[name] /= max(1, n_batches)
    return fisher


class FisherEWC:
    """Accumulates per-task (anchor, Fisher) snapshots and returns the EWC penalty."""

    def __init__(self):
        self.snapshots: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []

    def register_task(
        self,
        named_params: dict[str, torch.nn.Parameter],
        fisher: dict[str, torch.Tensor],
    ) -> None:
        snap = {
            name: (p.detach().clone(), fisher[name].detach().clone())
            for name, p in named_params.items()
            if name in fisher
        }
        self.snapshots.append(snap)

    def penalty(self, named_params: dict[str, torch.nn.Parameter]) -> torch.Tensor:
        total: torch.Tensor | None = None
        for snap in self.snapshots:
            for name, (star, f) in snap.items():
                if name in named_params and named_params[name].shape == star.shape:
                    parameter = named_params[name]
                    star = star.to(device=parameter.device, dtype=parameter.dtype)
                    f = f.to(device=parameter.device, dtype=parameter.dtype)
                    term = (f * (parameter - star).pow(2)).sum()
                    total = term if total is None else total + term
        if total is None:
            return torch.zeros(())
        return 0.5 * total

    def state_dict(self) -> dict:
        return {
            "snapshots": [
                {
                    name: (star.detach().cpu(), fisher.detach().cpu())
                    for name, (star, fisher) in snapshot.items()
                }
                for snapshot in self.snapshots
            ]
        }

    def load_state_dict(self, state: dict) -> None:
        self.snapshots = [
            {
                name: (star.detach().clone(), fisher.detach().clone())
                for name, (star, fisher) in snapshot.items()
            }
            for snapshot in state.get("snapshots", [])
        ]

    def __len__(self) -> int:
        return len(self.snapshots)
