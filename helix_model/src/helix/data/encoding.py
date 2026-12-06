"""Sequence <-> token-id encoding, one-hot, and reverse-complement (NumPy level).

All heavy lifting here is NumPy so the data pipeline has no torch dependency and can
run inside dataloader workers cheaply. Tensor conversion happens later in the collate.

Two one-hot views are provided:

* :func:`one_hot_acgt` — 4 channels (A,C,G,T) with RNA ``U`` folded onto the ``T``
  channel and ``N`` mapped to all-zeros. This is what the PWM motif filters (shape
  ``w x 4``) score against, so a filter's response is a genuine PWM log-likelihood.
* Token ids (0..9) carry the *distinct* A/C/G/T/U/N vocabulary used by the embedding
  table and the MLM objective (RNA U is kept separate from DNA T there).
"""

from __future__ import annotations

import numpy as np

from helix.vocab import (
    A_ID,
    BASE_IDS,
    C_ID,
    G_ID,
    ID_TO_TOKEN,
    N_ID,
    PAD_ID,
    T_ID,
    TOKEN_TO_ID,
    U_ID,
    VOCAB_SIZE,
)

# ---- char -> id lookup table (byte indexed, handles lower/upper case) ------------
_CHAR_TO_ID = np.full(256, N_ID, dtype=np.int64)
for _base, _id in TOKEN_TO_ID.items():
    if len(_base) == 1:  # single-character bases only (skip [PAD] etc.)
        _CHAR_TO_ID[ord(_base.upper())] = _id
        _CHAR_TO_ID[ord(_base.lower())] = _id

# ---- id -> ACGT-channel map (for the 4-channel PWM one-hot) ----------------------
# A,C,G -> their own channel; T and U both -> channel 3; N and specials -> -1 (zeros).
_ID_TO_ACGT = np.full(VOCAB_SIZE, -1, dtype=np.int64)
_ID_TO_ACGT[A_ID] = 0
_ID_TO_ACGT[C_ID] = 1
_ID_TO_ACGT[G_ID] = 2
_ID_TO_ACGT[T_ID] = 3
_ID_TO_ACGT[U_ID] = 3  # RNA uracil pairs like thymine for motif scoring

# ---- reverse-complement lookup over ids (DNA vs RNA) -----------------------------
def _build_complement(rna: bool) -> np.ndarray:
    table = np.arange(VOCAB_SIZE, dtype=np.int64)  # specials map to themselves
    pairs_dna = {"A": "T", "T": "A", "C": "G", "G": "C", "U": "A", "N": "N"}
    pairs_rna = {"A": "U", "U": "A", "C": "G", "G": "C", "T": "A", "N": "N"}
    pairs = pairs_rna if rna else pairs_dna
    for src, dst in pairs.items():
        table[TOKEN_TO_ID[src]] = TOKEN_TO_ID[dst]
    return table


_COMPLEMENT_DNA = _build_complement(rna=False)
_COMPLEMENT_RNA = _build_complement(rna=True)


def encode_sequence(seq: str, *, to_rna: bool = False) -> np.ndarray:
    """Encode a nucleotide string into an ``int64`` array of token ids.

    Unknown characters map to ``N``. ``to_rna=True`` rewrites ``T`` to ``U`` first
    (use when a source file stores RNA with ``T``); by default characters are trusted
    verbatim so DNA ``T`` and RNA ``U`` stay distinct.
    """
    if to_rna:
        seq = seq.replace("T", "U").replace("t", "u")
    if not seq:
        return np.empty(0, dtype=np.int64)
    arr = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    return _CHAR_TO_ID[arr]


def decode_ids(ids: np.ndarray) -> str:
    """Inverse of :func:`encode_sequence` (special tokens render as their bracket form)."""
    return "".join(ID_TO_TOKEN.get(int(i), "N") for i in np.asarray(ids).ravel())


def one_hot_acgt(ids: np.ndarray) -> np.ndarray:
    """4-channel (A,C,G,T/U) one-hot; ``N``/specials become all-zero columns.

    Returns shape ``(L, 4)`` float32. This is the substrate the PWM motif filters
    convolve over, so each filter response is a PWM log-likelihood score.
    """
    ids = np.asarray(ids, dtype=np.int64)
    channels = _ID_TO_ACGT[np.clip(ids, 0, VOCAB_SIZE - 1)]
    out = np.zeros((ids.shape[0], 4), dtype=np.float32)
    valid = channels >= 0
    out[np.arange(ids.shape[0])[valid], channels[valid]] = 1.0
    return out


def reverse_complement_ids(ids: np.ndarray, *, rna: bool = False) -> np.ndarray:
    """Reverse-complement a token-id array (specials are preserved in place-order).

    Note: reversing moves any [CLS]/[SEP] to the other end. Callers that add special
    tokens should reverse-complement the *raw* base ids first, then wrap.
    """
    ids = np.asarray(ids, dtype=np.int64)
    table = _COMPLEMENT_RNA if rna else _COMPLEMENT_DNA
    return table[ids][::-1].copy()


def is_all_bases(ids: np.ndarray) -> bool:
    """True if every id is a nucleotide base (no special tokens)."""
    base_set = set(BASE_IDS)
    return all(int(i) in base_set for i in np.asarray(ids).ravel())


def gc_content(ids: np.ndarray) -> float:
    """Fraction of G/C among A/C/G/T/U bases (ignoring N and specials)."""
    ids = np.asarray(ids, dtype=np.int64)
    is_base = np.isin(ids, np.array(BASE_IDS))
    n_bases = int(is_base.sum())
    if n_bases == 0:
        return 0.0
    gc = int(((ids == G_ID) | (ids == C_ID)).sum())
    return gc / n_bases


PAD_TOKEN_ID = PAD_ID  # re-export for collate convenience
