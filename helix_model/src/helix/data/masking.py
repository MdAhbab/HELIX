"""Span masking for the MLM objective.

We use span masking (contiguous runs, geometric length) rather than independent
per-token masking, which better matches how biological signal is organised (motifs,
codons, splice sites) and prevents trivial single-base infilling. Of the masked
positions, ``mask_token_prob`` become ``[MASK]``, ``random_token_prob`` become a
random base, and the remainder are left unchanged (BERT's 80/10/10 by default).
"""

from __future__ import annotations

import numpy as np

from helix.config.schema import MaskingConfig
from helix.vocab import A_ID, C_ID, G_ID, MASK_ID, N_ID, T_ID, U_ID

IGNORE_INDEX = -100  # positions the MLM loss ignores

# Random-replacement candidates per modality: the four real bases of the alphabet
# (never N, so we do not inject ambiguity as a "correct-looking" corruption, and never
# T in RNA or U in DNA, which would mark the position as corrupted).
_RANDOM_BASES = {
    "DNA": np.array([A_ID, C_ID, G_ID, T_ID], dtype=np.int64),
    "RNA": np.array([A_ID, C_ID, G_ID, U_ID], dtype=np.int64),
}


def _replacement_bases(ids: np.ndarray, modality: str | None) -> np.ndarray:
    """Replacement alphabet for ``modality`` (``"DNA"`` or ``"RNA"``, case-insensitive).

    Without a modality it is inferred from the ids: ``U`` and no ``T`` means RNA,
    anything else DNA. Pass the modality for sequences that hold neither ``T`` nor ``U``.
    """
    if modality is not None:
        key = modality.upper()
        if key not in _RANDOM_BASES:
            raise ValueError(f"modality must be DNA or RNA, got {modality!r}")
        return _RANDOM_BASES[key]
    has_u, has_t = bool((ids == U_ID).any()), bool((ids == T_ID).any())
    return _RANDOM_BASES["RNA" if has_u and not has_t else "DNA"]


def span_mask(
    ids: np.ndarray,
    config: MaskingConfig,
    rng: np.random.Generator,
    *,
    maskable: np.ndarray | None = None,
    modality: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply span masking to a 1-D array of base token ids.

    Parameters
    ----------
    ids:
        ``int64`` token ids (bases; special tokens should not be passed in here).
    config:
        Masking hyper-parameters.
    rng:
        A seeded NumPy generator (per-example determinism).
    maskable:
        Optional boolean array marking which positions may be masked (e.g. exclude
        padding). Defaults to all positions. ``N`` positions are never masked: an
        ambiguous base is not a prediction target (it would inflate MLM accuracy on
        gap-adjacent windows).
    modality:
        ``"DNA"`` or ``"RNA"``: random replacements are drawn from ACGT or ACGU. When
        omitted it is inferred from the ids (see :func:`_replacement_bases`).

    Returns
    -------
    (corrupted_ids, labels)
        ``corrupted_ids`` is a copy of ``ids`` with corruptions applied.
        ``labels`` holds the original id at masked positions and ``IGNORE_INDEX``
        everywhere else.
    """
    ids = np.asarray(ids, dtype=np.int64)
    n = ids.shape[0]
    labels = np.full(n, IGNORE_INDEX, dtype=np.int64)
    corrupted = ids.copy()
    if n == 0:
        return corrupted, labels

    if maskable is None:
        maskable = np.ones(n, dtype=bool)
    # A new array, so the caller's mask is never modified in place.
    maskable = np.asarray(maskable, dtype=bool) & (ids != N_ID)

    n_maskable = int(maskable.sum())
    if n_maskable == 0:
        return corrupted, labels

    budget = max(1, int(round(config.mlm_probability * n_maskable)))
    # Geometric span lengths with mean ~= mean_span_length, capped.
    p_geom = 1.0 / max(1.0, config.mean_span_length)

    masked_flags = np.zeros(n, dtype=bool)
    n_masked = 0
    guard = 0
    max_guard = 8 * budget + 16
    while n_masked < budget and guard < max_guard:
        guard += 1
        start = int(rng.integers(0, n))
        span_len = int(min(rng.geometric(p_geom), config.max_span_length))
        end = min(n, start + span_len)
        window = np.arange(start, end)
        window = window[maskable[window] & ~masked_flags[window]]
        if window.size == 0:
            continue
        masked_flags[window] = True
        n_masked += window.size

    masked_positions = np.nonzero(masked_flags)[0]
    if masked_positions.size == 0:
        return corrupted, labels

    labels[masked_positions] = ids[masked_positions]

    # Decide corruption type per masked position.
    draws = rng.random(masked_positions.size)
    to_mask = masked_positions[draws < config.mask_token_prob]
    to_random = masked_positions[
        (draws >= config.mask_token_prob)
        & (draws < config.mask_token_prob + config.random_token_prob)
    ]
    corrupted[to_mask] = MASK_ID
    if to_random.size:
        corrupted[to_random] = rng.choice(_replacement_bases(ids, modality), size=to_random.size)
    # remaining masked positions keep their original id (the "10% unchanged" case)
    return corrupted, labels
