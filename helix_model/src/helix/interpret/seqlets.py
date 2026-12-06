"""Seqlet extraction and aggregation (TF-MoDISco-style).

For each motif filter, find the high-activation positions, extract the underlying base
subsequences ("seqlets"), and aggregate them into a data-driven position frequency
matrix. This turns learned filters into empirically-supported PWMs.
"""

from __future__ import annotations

import numpy as np

from helix.data.encoding import one_hot_acgt
from helix.interpret.pwm import PWM, pwm_from_counts


def extract_seqlets(
    activations: np.ndarray,  # (N, L, K)
    input_ids: np.ndarray,  # (N, L) token ids
    mask: np.ndarray,  # (N, L) bool
    *,
    width: int = 11,
    percentile: float = 95.0,
    max_per_filter: int = 200,
) -> dict[int, list[np.ndarray]]:
    """Return ``{filter_idx: [seqlet base-id windows]}`` for high-activation sites."""
    n, length, k = activations.shape
    half = width // 2
    seqlets: dict[int, list[np.ndarray]] = {f: [] for f in range(k)}
    for f in range(k):
        acts = activations[:, :, f]
        positive = acts[(acts > 0) & mask]
        if positive.size == 0:
            continue
        thr = np.percentile(positive, percentile)
        for b in range(n):
            row = acts[b]
            hits = np.nonzero((row >= thr) & mask[b])[0]
            for pos in hits:
                lo, hi = pos - half, pos + half + 1
                if lo < 0 or hi > length:
                    continue
                if not mask[b, lo:hi].all():
                    continue
                seqlets[f].append(input_ids[b, lo:hi].copy())
                if len(seqlets[f]) >= max_per_filter:
                    break
            if len(seqlets[f]) >= max_per_filter:
                break
    return seqlets


def aggregate_to_pwm(
    windows: list[np.ndarray], name: str, *, pseudocount: float = 0.5, width: int = 11
) -> PWM | None:
    """Aggregate seqlet windows into a :class:`PWM` via one-hot counts."""
    windows = [w for w in windows if w.shape[0] == width]
    if not windows:
        return None
    counts = np.zeros((width, 4), dtype=np.float64)
    for w in windows:
        counts += one_hot_acgt(w)  # (width, 4), N-positions contribute nothing
    probs = pwm_from_counts(counts, pseudocount)
    return PWM(name=name, probs=probs, nsites=len(windows), meta={"source": "seqlets"})
