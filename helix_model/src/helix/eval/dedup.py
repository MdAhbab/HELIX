"""Deduplicated-test evaluation protocol.

Several prepared benchmarks share exact sequences between their official train and
test partitions (15 of the 39 prepared tasks). A model can score those rows by
memorisation, so every model is scored two ways:

``official``
    the benchmark's own test (or validation) split, comparable with published numbers
    but flagged as leaky when it shares sequences with train;
``dedup``
    the same split with every row whose sequence occurs in the training partition
    removed. Canonical records carry the split name ``<split>_dedup``.

Duplicates are exact matches on the normalized sequence: upper case, whitespace
removed, ``U`` read as ``T``. By default only the forward strand is compared. With
``reverse_complement=True`` a row also counts as a duplicate when its reverse
complement occurs in train. That option is off by default because the published
benchmark leakage figures are forward-strand exact matches, and turning it on changes
which rows are dropped.

The dedup split is a subset of the official split, so a model is trained once and
scored once. The dedup metrics are recomputed from the row-level predictions of that
single scoring pass (:func:`rescore_predictions`).
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from helix.data.dataset import HelixDataset
from helix.data.schema import SequenceRecord
from helix.eval.metrics import classification_metrics

TEST_PROTOCOLS = ("official", "dedup", "both")
DEDUP_SUFFIX = "_dedup"
# Metric names produced by ``classification_metrics``; everything else in a metrics
# dict (trainable fraction, efficiency, compression) is carried over unchanged.
CLASSIFICATION_KEYS = frozenset({"accuracy", "mcc", "macro_f1", "auroc", "auprc"})

# IUPAC complements, so a degenerate base maps to its degenerate complement.
_COMPLEMENT = str.maketrans("ACGTRYKMBDHVSWN", "TGCAYRMKVHDBSWN")


def normalize_sequence(sequence: str) -> str:
    """Upper case, drop whitespace, read ``U`` as ``T``."""
    return "".join(sequence.upper().split()).replace("U", "T")


def reverse_complement_sequence(normalized: str) -> str:
    """Reverse complement of an already normalized sequence."""
    return normalized.translate(_COMPLEMENT)[::-1]


def _digest(normalized: str) -> bytes:
    return hashlib.blake2b(normalized.encode("utf-8"), digest_size=16).digest()


def sequence_key(sequence: str) -> bytes:
    """Hash of the normalized sequence (the forward-strand comparison key)."""
    return _digest(normalize_sequence(sequence))


def train_sequence_keys(
    train_records: Sequence[SequenceRecord], *, reverse_complement: bool = False
) -> frozenset[bytes]:
    """Keys of every training sequence, plus its reverse complement when requested."""
    keys: set[bytes] = set()
    for record in train_records:
        normalized = normalize_sequence(record.sequence)
        keys.add(_digest(normalized))
        if reverse_complement:
            keys.add(_digest(reverse_complement_sequence(normalized)))
    return frozenset(keys)


def dedup_split_name(split: str) -> str:
    """Canonical split name of the deduplicated copy of ``split``."""
    return split if split.endswith(DEDUP_SUFFIX) else f"{split}{DEDUP_SUFFIX}"


@dataclass(frozen=True)
class DedupReport:
    """Which evaluation rows occur in train, and the counts the records carry.

    ``keep`` is aligned with the evaluation records passed in (True = not in train).
    ``n_duplicate_sequences`` counts distinct evaluation sequences shared with train
    (the figure in the leakage audit); ``n_dropped_train_duplicates`` counts rows.
    """

    n_eval_before: int
    n_eval_after: int
    n_dropped_train_duplicates: int
    n_duplicate_sequences: int
    reverse_complement: bool
    keep: tuple[bool, ...] = field(repr=False)

    def counts(self) -> dict[str, Any]:
        return {
            "n_eval_before": self.n_eval_before,
            "n_eval_after": self.n_eval_after,
            "n_dropped_train_duplicates": self.n_dropped_train_duplicates,
            "leakage_exact_duplicates": self.n_duplicate_sequences,
            "dedup_reverse_complement": self.reverse_complement,
        }


def dedup_report(
    train_records: Sequence[SequenceRecord],
    eval_records: Sequence[SequenceRecord],
    *,
    reverse_complement: bool = False,
    train_keys: frozenset[bytes] | None = None,
) -> DedupReport:
    """Mark the evaluation rows whose normalized sequence occurs in train."""
    keys = (
        train_keys
        if train_keys is not None
        else train_sequence_keys(train_records, reverse_complement=reverse_complement)
    )
    keep: list[bool] = []
    shared: set[bytes] = set()
    for record in eval_records:
        key = sequence_key(record.sequence)
        duplicate = key in keys
        if duplicate:
            shared.add(key)
        keep.append(not duplicate)
    n_after = sum(keep)
    return DedupReport(
        n_eval_before=len(keep),
        n_eval_after=n_after,
        n_dropped_train_duplicates=len(keep) - n_after,
        n_duplicate_sequences=len(shared),
        reverse_complement=reverse_complement,
        keep=tuple(keep),
    )


def dedup_records(
    train_records: Sequence[SequenceRecord],
    eval_records: Sequence[SequenceRecord],
    *,
    reverse_complement: bool = False,
) -> tuple[list[SequenceRecord], DedupReport]:
    """Return the evaluation records absent from train, and the counts."""
    report = dedup_report(train_records, eval_records, reverse_complement=reverse_complement)
    kept = [record for record, keep in zip(eval_records, report.keep, strict=True) if keep]
    return kept, report


def dedup_splits(
    train_records: Sequence[SequenceRecord],
    splits: Mapping[str, Sequence[SequenceRecord]],
    *,
    reverse_complement: bool = False,
) -> dict[str, tuple[list[SequenceRecord], DedupReport]]:
    """Dedup several evaluation splits (e.g. validation and test) against train.

    The result is keyed by the dedup split name (``validation_dedup``, ``test_dedup``).
    Train is hashed once.
    """
    keys = train_sequence_keys(train_records, reverse_complement=reverse_complement)
    out: dict[str, tuple[list[SequenceRecord], DedupReport]] = {}
    for name, records in splits.items():
        report = dedup_report(
            train_records, records, reverse_complement=reverse_complement, train_keys=keys
        )
        kept = [record for record, keep in zip(records, report.keep, strict=True) if keep]
        out[dedup_split_name(name)] = (kept, report)
    return out


def dedup_dataset(
    train_ds: HelixDataset, eval_ds: HelixDataset, *, reverse_complement: bool = False
) -> tuple[HelixDataset, DedupReport]:
    """A copy of ``eval_ds`` without the rows whose sequence occurs in ``train_ds``."""
    kept, report = dedup_records(
        train_ds.records, eval_ds.records, reverse_complement=reverse_complement
    )
    clone = copy.copy(eval_ds)
    clone.records = kept
    ortholog_records: dict[str, list[SequenceRecord]] = {}
    for record in kept:
        if record.ortholog_group:
            ortholog_records.setdefault(record.ortholog_group, []).append(record)
    clone._ortholog_records = ortholog_records
    return clone, report


def labeled_keep(records: Sequence[SequenceRecord], keep: Sequence[bool]) -> list[bool]:
    """Restrict a keep mask to the records that carry a function label.

    Prediction rows exist only for labelled records, in dataset order, so a mask over
    all records must be restricted before it is applied to them.
    """
    return [flag for record, flag in zip(records, keep, strict=True) if record.function_label is not None]


def has_function_labels(records: Sequence[SequenceRecord]) -> bool:
    """True when at least one record has a function label (per-base tasks have none)."""
    return any(record.function_label is not None for record in records)


def rescore_predictions(
    metrics: Mapping[str, Any],
    predictions: Sequence[Mapping[str, Any]],
    keep: Sequence[bool],
    metric_names: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Recompute classification metrics on the kept prediction rows.

    ``keep`` is aligned with ``predictions``. Entries of ``metrics`` that are not
    classification scores (trainable fraction, efficiency, compression) are carried
    over unchanged. The head is not retrained: this is a second view of one scoring
    pass.
    """
    if len(keep) != len(predictions):
        raise ValueError(
            f"Dedup mask has {len(keep)} entries but there are {len(predictions)} prediction rows"
        )
    carried = {key: value for key, value in metrics.items() if key not in CLASSIFICATION_KEYS}
    kept = [dict(row) for row, flag in zip(predictions, keep, strict=True) if flag]
    if not kept:
        return carried, []
    y_true = np.asarray([row["true_label"] for row in kept])
    y_pred = np.asarray([row["predicted_label"] for row in kept])
    y_prob = np.asarray([row["probabilities"] for row in kept], dtype=np.float64)
    return {**classification_metrics(y_true, y_pred, y_prob, metric_names), **carried}, kept


def protocol_provenance(
    protocol: str, report: DedupReport, *, eval_split: str
) -> dict[str, Any]:
    """Provenance fields every record of the protocol carries."""
    dedup = protocol == "dedup"
    return {
        "test_protocol": protocol,
        "eval_split": eval_split,
        "n_eval_before": report.n_eval_before,
        "n_eval_after": report.n_eval_after if dedup else report.n_eval_before,
        "n_dropped_train_duplicates": report.n_dropped_train_duplicates if dedup else 0,
        "leakage_exact_duplicates": report.n_duplicate_sequences,
        "official_split_leaky": report.n_duplicate_sequences > 0,
        "dedup_reverse_complement": report.reverse_complement,
    }


def leak_warning(report: DedupReport, split: str, task: str = "") -> str | None:
    """One-line warning for an official split that shares sequences with train."""
    if not report.n_duplicate_sequences:
        return None
    label = f"[{task}] " if task else ""
    return (
        f"{label}LEAKY official {split} split: {report.n_duplicate_sequences} exact "
        f"sequence(s) ({report.n_dropped_train_duplicates} of {report.n_eval_before} rows) "
        "also occur in train"
    )


@dataclass
class ProtocolVariant:
    """One canonical record to write: a split name, its protocol, metrics and rows."""

    split: str
    protocol: str
    metrics: dict[str, Any]
    predictions: list[dict[str, Any]]
    provenance: dict[str, Any]


def apply_test_protocol(
    protocol: str,
    split: str,
    train_records: Sequence[SequenceRecord],
    eval_records: Sequence[SequenceRecord],
    metrics: Mapping[str, Any],
    predictions: Sequence[Mapping[str, Any]],
    *,
    metric_names: list[str] | None = None,
    reverse_complement: bool = False,
    task: str = "",
    log: Callable[[str], None] = print,
) -> list[ProtocolVariant]:
    """Turn one scoring pass over ``eval_records`` into the requested records.

    ``official`` keeps the scored split as is, flagged with its leakage count.
    ``dedup`` rescores the rows not in train under ``<split>_dedup``; ``both`` yields
    the two. An emptied dedup split is skipped with a warning under ``both`` and is an
    error under ``dedup``.
    """
    if protocol not in TEST_PROTOCOLS:
        raise ValueError(f"test protocol must be one of {TEST_PROTOCOLS}, got {protocol!r}")
    report = dedup_report(train_records, eval_records, reverse_complement=reverse_complement)
    label = f"[{task}] " if task else ""
    variants: list[ProtocolVariant] = []
    warning = leak_warning(report, split, task)
    if warning:
        log(warning)
    if protocol in ("official", "both"):
        variants.append(
            ProtocolVariant(
                split=split,
                protocol="official",
                metrics=dict(metrics),
                predictions=[dict(row) for row in predictions],
                provenance=protocol_provenance("official", report, eval_split=split),
            )
        )
    if protocol in ("dedup", "both"):
        if report.n_eval_after == 0:
            message = (
                f"{label}{split} split is empty after removing train duplicates "
                f"({report.n_eval_before} rows)"
            )
            if protocol == "dedup":
                raise ValueError(message)
            log(f"{message}; no {dedup_split_name(split)} record written")
        else:
            # A degenerate probe (one training class) returns no rows and no metrics.
            mask = labeled_keep(eval_records, report.keep) if predictions else []
            rescored, kept_rows = rescore_predictions(metrics, predictions, mask, metric_names)
            variants.append(
                ProtocolVariant(
                    split=dedup_split_name(split),
                    protocol="dedup",
                    metrics=rescored,
                    predictions=kept_rows,
                    provenance=protocol_provenance("dedup", report, eval_split=split),
                )
            )
    return variants
