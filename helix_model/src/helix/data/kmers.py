"""Vectorized k-mer hashing for overlap checks (decontamination, homology grouping).

Bases are packed two bits each (A=0, C=1, G=2, T/U=3), so a k-mer with ``k <= 32``
is one ``uint64``. Windows that contain any other symbol (N, gaps) are dropped. RNA
``U`` and DNA ``T`` share a code, so an RNA sequence matches the DNA it was
transcribed from.
"""

from __future__ import annotations

import numpy as np

_INVALID = np.uint8(255)
_CODES = np.full(256, _INVALID, dtype=np.uint8)
for _index, _bases in enumerate(("Aa", "Cc", "Gg", "TtUu")):
    for _base in _bases:
        _CODES[ord(_base)] = _index

_TWO = np.uint64(2)
_THREE = np.uint64(3)
_MAX = np.iinfo(np.uint64).max


def _encode(sequence: str) -> np.ndarray:
    raw = np.frombuffer(sequence.encode("ascii", errors="replace"), dtype=np.uint8)
    return _CODES[raw]


def kmer_codes(sequence: str, k: int, *, canonical: bool = False) -> np.ndarray:
    """All valid k-mers of ``sequence`` as ``uint64`` codes, in sequence order.

    ``canonical=True`` returns ``min(forward, reverse complement)`` per position, so a
    sequence and its reverse complement give the same codes.
    """
    if not 1 <= k <= 32:
        raise ValueError("k must be between 1 and 32")
    codes = _encode(sequence)
    n = codes.size - k + 1
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    invalid = codes == _INVALID
    bad = np.concatenate(([0], np.cumsum(invalid)))
    valid = (bad[k:] - bad[:-k]) == 0
    packed = np.where(invalid, 0, codes).astype(np.uint64)
    forward = np.zeros(n, dtype=np.uint64)
    reverse = np.zeros(n, dtype=np.uint64)
    for offset in range(k):
        column = packed[offset : offset + n]
        forward = (forward << _TWO) | column
        if canonical:
            reverse |= (_THREE - column) << np.uint64(2 * offset)
    result = np.minimum(forward, reverse) if canonical else forward
    return result[valid]


def _mix(values: np.ndarray) -> np.ndarray:
    """SplitMix64 finalizer: a fixed, well-spread hash of k-mer codes."""
    x = values.copy()
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


def minimizers(sequence: str, k: int, w: int) -> np.ndarray:
    """Unique (k, w) minimizer hashes of the forward strand.

    Two sequences that share an exact substring of length ``k + w - 1`` share at
    least one minimizer.
    """
    if w < 1:
        raise ValueError("w must be at least 1")
    codes = _encode(sequence)
    n = codes.size - k + 1
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    invalid = codes == _INVALID
    bad = np.concatenate(([0], np.cumsum(invalid)))
    valid = (bad[k:] - bad[:-k]) == 0
    packed = np.where(invalid, 0, codes).astype(np.uint64)
    forward = np.zeros(n, dtype=np.uint64)
    for offset in range(k):
        forward = (forward << _TWO) | packed[offset : offset + n]
    hashed = _mix(forward)
    hashed[~valid] = _MAX
    if n <= w:
        picked = np.array([hashed.min()], dtype=np.uint64)
    else:
        picked = np.lib.stride_tricks.sliding_window_view(hashed, w).min(axis=1)
    picked = np.unique(picked)
    return picked[picked != _MAX]
