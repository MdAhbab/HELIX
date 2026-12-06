"""Biologically conservative augmentations and positive-pair construction.

These serve two purposes: light regularisation during pre-training, and building the
*semantically meaningful* positive pairs the contrastive objective needs. The key
principle (enforced by the loss layer too) is that a positive view must preserve the
biological function of the original — so we favour reverse-complement, synonymous
codon substitution (protein-preserving), and small conservative edits, never edits
that would plausibly change function.
"""

from __future__ import annotations

import numpy as np

from helix.config.schema import AugmentationConfig
from helix.data.encoding import decode_ids, encode_sequence, reverse_complement_ids
from helix.vocab import A_ID, BASE_IDS, C_ID, G_ID, N_ID, T_ID, U_ID

_SUBSTITUTION_POOL = np.array([A_ID, C_ID, G_ID, T_ID], dtype=np.int64)  # DNA alphabet
_SUBSTITUTION_POOL_RNA = np.array([A_ID, C_ID, G_ID, U_ID], dtype=np.int64)


def _pool(ids: np.ndarray, rna: bool | None) -> np.ndarray:
    """Replacement alphabet: ACGU for RNA, ACGT for DNA (inferred from the ids if None)."""
    if rna is None:
        rna = bool((ids == U_ID).any()) and not bool((ids == T_ID).any())
    return _SUBSTITUTION_POOL_RNA if rna else _SUBSTITUTION_POOL

# ---- Standard genetic code (DNA codons) -----------------------------------------
_BASES = "TCAG"
_AMINO = (
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
)
CODON_TABLE: dict[str, str] = {}
_idx = 0
for _a in _BASES:
    for _b in _BASES:
        for _c in _BASES:
            CODON_TABLE[_a + _b + _c] = _AMINO[_idx]
            _idx += 1

# amino acid -> synonymous codons (excluding stops for shuffling safety)
SYNONYMOUS: dict[str, list[str]] = {}
for _codon, _aa in CODON_TABLE.items():
    SYNONYMOUS.setdefault(_aa, []).append(_codon)


def reverse_complement(ids: np.ndarray, *, rna: bool = False) -> np.ndarray:
    """Reverse-complement helper (delegates to :mod:`helix.data.encoding`)."""
    return reverse_complement_ids(ids, rna=rna)


def random_substitution(
    ids: np.ndarray, rate: float, rng: np.random.Generator, *, rna: bool | None = None
) -> np.ndarray:
    """Substitute a small fraction of bases with a different random base.

    The replacement alphabet follows the modality: ACGT for DNA, ACGU for RNA (inferred
    from the ids when ``rna`` is None). ``N`` is never substituted.
    """
    if rate <= 0:
        return ids.copy()
    pool = _pool(ids, rna)
    out = ids.copy()
    base_mask = np.isin(out, pool)  # real bases of the modality; N is left alone
    draw = rng.random(out.shape[0]) < rate
    positions = np.nonzero(base_mask & draw)[0]
    for pos in positions:
        choices = pool[out[pos] != pool]
        out[pos] = rng.choice(choices)
    return out


def random_indel(
    ids: np.ndarray, rate: float, rng: np.random.Generator, *, rna: bool | None = None
) -> np.ndarray:
    """Apply rare single-base insertions/deletions (length may change slightly).

    Inserted bases come from the modality alphabet (ACGT for DNA, ACGU for RNA).
    """
    if rate <= 0:
        return ids.copy()
    pool = _pool(ids, rna)
    out_list: list[int] = []
    for base in ids.tolist():
        r = rng.random()
        if r < rate / 2:  # deletion
            continue
        out_list.append(int(base))
        if r > 1 - rate / 2:  # insertion after
            out_list.append(int(rng.choice(pool)))
    if not out_list:
        return ids.copy()
    return np.array(out_list, dtype=np.int64)


def synonymous_codon_shuffle(
    ids: np.ndarray, rng: np.random.Generator, prob: float = 0.5, *, rna: bool = False
) -> np.ndarray:
    """Replace codons with synonymous ones (frame 0), preserving the encoded protein.

    This is the strongest function-preserving positive available for coding sequence:
    the nucleotide string changes but the translated amino-acid sequence does not.
    """
    seq = decode_ids(ids).upper().replace("U", "T")
    chars = list(seq)
    n_codons = len(chars) // 3
    for i in range(n_codons):
        if rng.random() >= prob:
            continue
        codon = "".join(chars[3 * i : 3 * i + 3])
        aa = CODON_TABLE.get(codon)
        if aa is None or aa == "*":
            continue
        synonyms = SYNONYMOUS.get(aa, [])
        if len(synonyms) <= 1:
            continue
        new_codon = synonyms[int(rng.integers(0, len(synonyms)))]
        chars[3 * i : 3 * i + 3] = list(new_codon)
    new_seq = "".join(chars)
    return encode_sequence(new_seq, to_rna=rna)


def make_positive_view(
    ids: np.ndarray,
    config: AugmentationConfig,
    rng: np.random.Generator,
    *,
    rna: bool = False,
    coding: bool = False,
) -> tuple[np.ndarray, bool]:
    """Compose augmentations into a single function-preserving positive view.

    Returns the augmented ids and a flag indicating whether a reverse-complement was
    applied (so the caller can flip the strand marker).
    """
    view = ids.copy()
    rced = False
    if coding and rng.random() < 0.5:
        view = synonymous_codon_shuffle(view, rng, prob=0.6, rna=rna)
    allow_rc = (not config.dna_only_reverse_complement) or (not rna)
    if allow_rc and rng.random() < config.reverse_complement_prob:
        view = reverse_complement(view, rna=rna)
        rced = True
    view = random_substitution(view, config.mutation_prob, rng, rna=rna)
    view = random_indel(view, config.indel_prob, rng, rna=rna)
    return view, rced


def maybe_mask_n(ids: np.ndarray, rng: np.random.Generator, prob: float) -> np.ndarray:
    """Feature-dropout analogue: randomly blank bases to ``N`` (masks aligned signal)."""
    if prob <= 0:
        return ids.copy()
    out = ids.copy()
    draw = rng.random(out.shape[0]) < prob
    out[draw & np.isin(out, np.array(BASE_IDS))] = N_ID
    return out
