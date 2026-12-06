"""Continual-learning metrics (GEM-style).

Given the task-performance matrix ``R`` where ``R[t, i]`` is accuracy on task ``i``
after training through task ``t`` (rows filled as training proceeds), we report:

* ACC        -- final-row average accuracy,
* BWT        -- backward transfer (how much later tasks helped/hurt earlier ones),
* Forgetting -- mean drop from each task's best to its final accuracy,
* FWT        -- forward transfer vs a random baseline (needs pre-training accuracies).
"""

from __future__ import annotations

import numpy as np


def continual_metrics(
    R: np.ndarray,
    pre_acc: list[float] | None = None,
    baselines: list[float] | None = None,
) -> dict[str, float]:
    R = np.asarray(R, dtype=float)
    t = R.shape[0]
    final = R[t - 1]
    acc = float(final.mean())

    if t > 1:
        bwt = float(np.mean([R[t - 1, i] - R[i, i] for i in range(t - 1)]))
        forgetting = float(
            np.mean([max(R[k, i] for k in range(i, t)) - R[t - 1, i] for i in range(t - 1)])
        )
    else:
        bwt = 0.0
        forgetting = 0.0

    fwt = 0.0
    if pre_acc is not None and baselines is not None and t > 1:
        fwt = float(np.mean([pre_acc[i] - baselines[i] for i in range(1, t)]))

    return {
        "avg_accuracy": acc,
        "bwt": bwt,
        "forgetting": forgetting,
        "fwt": fwt,
        "n_tasks": float(t),
    }
