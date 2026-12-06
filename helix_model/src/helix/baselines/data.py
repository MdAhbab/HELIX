"""Prepared evaluation tasks for the external baselines.

Reads a prepared JSONL file with its official ``source_split`` partitions (the same
reader HELIX itself uses), keeps the rows that carry a ``function_label``, and gives every
model the same train / validation / test lists.

Validation: an official validation (``dev``) partition is used as is. Where a task has
none, a seeded 10% of train is carved out for validation. The carve is grouped when the
records carry a group key (homology / cluster / chromosome / species) and otherwise
grouped by exact sequence, so a duplicate sequence never straddles train and validation.
What was done is recorded in :attr:`TaskData.split_info` and written to every result.

The train rows used for the deduplicated test split are always the full official train
partition (the carved validation rows included), see :mod:`helix.eval.dedup`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from helix.data.pipeline import _official_partitions
from helix.data.schema import SequenceRecord, read_jsonl

DEFAULT_VAL_FRACTION = 0.1
DEFAULT_VAL_MAX = 5000  # validation rows scored at each early-stopping check


class TaskSkippedError(ValueError):
    """The task cannot be scored as a classification task (no ``function_label``)."""


@dataclass
class TaskData:
    """One classification task, split and indexed for training."""

    name: str
    path: str
    modality: str
    classes: list[str]
    train: list[SequenceRecord]
    val: list[SequenceRecord]
    test: list[SequenceRecord]
    official_train: list[SequenceRecord]  # train + carved validation rows (dedup reference)
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    split_info: dict[str, Any] = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def sequences(self, split: str) -> list[str]:
        return [record.sequence for record in getattr(self, split)]


def class_order(labels: Any) -> list[str]:
    """Class names in a fixed order: numerically for integer-like labels, else sorted.

    Integer-like labels sort numerically, so ``"1"`` always gets the higher index in a
    ``"0"``/``"1"`` task. Binary AUPRC scores the higher index as the positive class.
    """
    unique = {str(label) for label in labels if label is not None}

    def is_int(text: str) -> bool:
        try:
            int(text)
        except ValueError:
            return False
        return True

    if unique and all(is_int(text) for text in unique):
        return sorted(unique, key=int)
    return sorted(unique)


def _group_keys(records: list[SequenceRecord]) -> tuple[str, list[str]]:
    """The grouping used for the validation carve, and one group id per record."""
    candidates = (
        ("ortholog_group", lambda r: r.ortholog_group),
        ("rfam_cluster", lambda r: r.meta.get("rfam_cluster")),
        ("chromosome", lambda r: r.chrom),
        ("species", lambda r: r.species),
    )
    for name, getter in candidates:
        values = [getter(record) for record in records]
        if all(value for value in values) and len({str(v) for v in values}) >= 10:
            return name, [str(value) for value in values]
    digests = [
        hashlib.blake2b("".join(r.sequence.upper().split()).replace("U", "T").encode(),
                        digest_size=12).hexdigest()
        for r in records
    ]
    if len(set(digests)) >= 2:
        return "exact_sequence", digests
    return "record", [str(index) for index in range(len(records))]


def carve_validation(
    records: list[SequenceRecord], fraction: float = DEFAULT_VAL_FRACTION, seed: int = 0
) -> tuple[list[SequenceRecord], list[SequenceRecord], dict[str, Any]]:
    """Split ``records`` into (train, validation) with no group crossing the boundary.

    Whole groups are moved to validation in a seeded random order until about
    ``fraction`` of the rows are there; a group that would push validation past 1.5x the
    target is skipped. Deterministic given ``seed``.
    """
    if not 0.0 < fraction < 0.5:
        raise ValueError("validation fraction must be in (0, 0.5)")
    if len(records) < 2:
        raise ValueError("Need at least 2 training rows to carve a validation split")
    grouping, keys = _group_keys(records)
    groups: dict[str, list[int]] = {}
    for index, key in enumerate(keys):
        groups.setdefault(key, []).append(index)
    names = sorted(groups)
    order = np.random.default_rng(seed).permutation(len(names))
    target = max(1, round(fraction * len(records)))
    chosen: list[int] = []
    for position in order:
        members = groups[names[int(position)]]
        if chosen and len(chosen) + len(members) > 1.5 * target:
            continue
        chosen.extend(members)
        if len(chosen) >= target:
            break
    chosen_set = set(chosen)
    if len(chosen_set) >= len(records):
        raise ValueError("Validation carve would leave no training rows")
    val = [records[i] for i in sorted(chosen_set)]
    train = [record for i, record in enumerate(records) if i not in chosen_set]
    info = {
        "val_source": "carved_from_train",
        "carve_fraction": fraction,
        "carve_seed": seed,
        "carve_grouping": grouping,
        "carve_n_groups": len(groups),
        "carve_n_groups_in_val": len({keys[i] for i in chosen_set}),
    }
    return train, val, info


def _labelled(records: list[SequenceRecord]) -> list[SequenceRecord]:
    return [record for record in records if record.function_label is not None]


def load_task(
    path: str | Path,
    *,
    task: str | None = None,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    split_seed: int = 0,
    val_max: int | None = DEFAULT_VAL_MAX,
) -> TaskData:
    """Read a prepared JSONL task and return its official train / validation / test lists.

    Raises :class:`TaskSkippedError` for tasks without function labels (BEACON secondary
    structure) and ``ValueError`` when the file carries no official split labels or has
    an empty train or test partition.
    """
    path = Path(path)
    records = read_jsonl(str(path))
    name = task or path.stem
    if not any(record.function_label is not None for record in records):
        raise TaskSkippedError(f"{name}: no function_label on any record; not a classification task")
    partitions = _official_partitions(records)
    if partitions is None:
        raise ValueError(
            f"{name}: records carry no official source_split labels; the baselines score the "
            "official partitions only"
        )
    raw_train, raw_val, raw_test = partitions
    train, val, test = _labelled(raw_train), _labelled(raw_val), _labelled(raw_test)
    n_unlabelled = len(records) - len(train) - len(val) - len(test)
    if not train or not test:
        raise ValueError(f"{name}: needs non-empty train and test partitions "
                         f"(train={len(train)}, test={len(test)})")

    classes = class_order(record.function_label for record in train + val + test)
    index = {label: i for i, label in enumerate(classes)}
    if len({str(r.function_label) for r in train}) < 2:
        raise ValueError(f"{name}: the train partition has fewer than two classes")

    official_train = list(train)
    info: dict[str, Any] = {"n_unlabelled_dropped": n_unlabelled}
    if val:
        info.update(val_source="official", n_val_official=len(val))
    else:
        train, val, carve = carve_validation(train, val_fraction, split_seed)
        info.update(carve)
    if val_max and len(val) > val_max:
        keep = np.sort(np.random.default_rng(split_seed).choice(len(val), size=val_max, replace=False))
        info["val_subsampled_from"] = len(val)
        val = [val[int(i)] for i in keep]
    info.update(n_train=len(train), n_val=len(val), n_test=len(test), n_official_train=len(official_train))

    def encode(rows: list[SequenceRecord]) -> np.ndarray:
        return np.asarray([index[str(row.function_label)] for row in rows], dtype=np.int64)

    modalities = [r.modality for r in train if r.modality]
    modality = max(set(modalities), key=modalities.count) if modalities else "DNA"
    return TaskData(
        name=name,
        path=str(path),
        modality=modality.upper(),
        classes=classes,
        train=train,
        val=val,
        test=test,
        official_train=official_train,
        y_train=encode(train),
        y_val=encode(val),
        y_test=encode(test),
        split_info=info,
    )


def prep_sequence(sequence: str, alphabet: str, max_nt: int) -> str:
    """Upper case, read T/U as the model's alphabet, and centre-crop to ``max_nt``.

    ``alphabet`` is ``"DNA"`` (U becomes T) or ``"RNA"`` (T becomes U). Cropping keeps the
    middle ``max_nt`` bases, the same rule for every model and every task.
    """
    text = "".join(sequence.split()).upper()
    text = text.replace("U", "T") if alphabet == "DNA" else text.replace("T", "U")
    if max_nt and len(text) > max_nt:
        start = (len(text) - max_nt) // 2
        text = text[start : start + max_nt]
    return text
