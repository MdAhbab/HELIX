"""Leakage-safe train/validation/test splitting.

Genomic data leaks trivially if near-identical sequences (same chromosome, species,
or homology cluster) straddle the split boundary. We therefore split at the level of
*groups*, never individual records: an entire group lands wholly in one split. The
assignment is deterministic given the seed.
"""

from __future__ import annotations

import numpy as np

from helix.data.schema import SequenceRecord

_SPLIT_KEY_ALIASES = {
    "chromosome": "chromosome",
    "chrom": "chromosome",
    "species": "species",
    "homology": "homology",
    "ortholog": "homology",
}

# Split names accepted as ``split_pin`` keys (the names the pipeline uses).
PIN_SPLITS = ("train", "validation", "test")


def _pinned_groups(pin: dict[str, list[str]], present: set[str]) -> dict[str, str]:
    """Validate a ``split_pin`` mapping and return ``{group key: split name}``."""
    unknown = set(pin) - set(PIN_SPLITS)
    if unknown:
        raise ValueError(f"Unknown split_pin split(s) {sorted(unknown)}; expected {list(PIN_SPLITS)}")
    pinned: dict[str, str] = {}
    for split in PIN_SPLITS:
        keys = pin.get(split) or []
        if isinstance(keys, str):
            raise ValueError(f"split_pin.{split} must be a list of group keys, not a string")
        for key in keys:
            if key in pinned:
                raise ValueError(f"Group {key!r} is pinned twice ({pinned[key]} and {split})")
            if key not in present:
                raise ValueError(f"Pinned group {key!r} ({split}) is absent from the data")
            pinned[key] = split
    return pinned


def grouped_split(
    records: list[SequenceRecord],
    group_key: str | None,
    val_fraction: float,
    test_fraction: float,
    seed: int = 0,
    *,
    pin: dict[str, list[str]] | None = None,
) -> tuple[list[SequenceRecord], list[SequenceRecord], list[SequenceRecord]]:
    """Split records into (train, val, test) with no group crossing a boundary.

    ``group_key`` is one of ``chromosome``/``species``/``homology`` (or ``None`` for a
    plain per-record shuffle). Fractions are by *group count*.

    ``pin`` maps ``train``/``validation``/``test`` to group keys that must land in that
    split. Pinned keys are removed before the seeded permutation. Validation and test
    are sized from the total group count, pinned keys count toward those sizes, and the
    rest is filled from the unpinned groups. ``None`` (or ``{}``) reproduces the
    unpinned split exactly.
    """
    if group_key is not None:
        group_key = _SPLIT_KEY_ALIASES.get(group_key, group_key)
    keys = [r.group_key(group_key) for r in records]
    unique = sorted(set(keys))
    pinned = _pinned_groups(pin, set(unique)) if pin else {}
    free = [key for key in unique if key not in pinned]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(free))
    free = [free[i] for i in perm]

    n = len(unique)
    pinned_test = {key for key, split in pinned.items() if split == "test"}
    pinned_val = {key for key, split in pinned.items() if split == "validation"}
    n_test = max(0, int(round(test_fraction * n)) - len(pinned_test))
    n_val = max(0, int(round(val_fraction * n)) - len(pinned_val))
    # Guarantee non-empty train when possible (a train pin already guarantees it).
    reserve = 0 if "train" in pinned.values() else 1
    n_test = min(n_test, max(0, len(free) - reserve))
    n_val = min(n_val, max(0, len(free) - reserve - n_test))

    test_groups = pinned_test | set(free[:n_test])
    val_groups = pinned_val | set(free[n_test : n_test + n_val])

    train, val, test = [], [], []
    for rec, key in zip(records, keys, strict=True):
        if key in test_groups:
            test.append(rec)
        elif key in val_groups:
            val.append(rec)
        else:
            train.append(rec)
    return train, val, test


def split_stats(
    train: list[SequenceRecord],
    val: list[SequenceRecord],
    test: list[SequenceRecord],
    group_key: str | None,
    pin: dict[str, list[str]] | None = None,
) -> dict:
    """Summary statistics used in manifests and leakage checks."""

    def groups(recs):
        return {r.group_key(group_key) for r in recs}

    g_train, g_val, g_test = groups(train), groups(val), groups(test)
    return {
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "n_groups_train": len(g_train),
        "n_groups_val": len(g_val),
        "n_groups_test": len(g_test),
        "group_overlap_train_val": len(g_train & g_val),
        "group_overlap_train_test": len(g_train & g_test),
        "group_overlap_val_test": len(g_val & g_test),
        "group_key": group_key,
        "split_pin": pin or None,
    }
