"""Leakage-safe character k-mer TF-IDF sequence baselines.

The vectorizer and classifier are fitted on the training partition only.  The
caller is responsible for constructing that partition with HELIX's official or
grouped split machinery; this module additionally rejects exact-sequence and
configured-group overlap before fitting.

Exact-sequence overlap is refused by default. The deduplicated-test protocol
(``helix.eval.dedup``) passes ``allow_exact_duplicates=True`` for an official split
that is known to be leaky: the overlap is then counted in the leakage report instead
of raising, and the deduplicated rows are scored from the same fit.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from helix.data.dataset import HelixDataset
from helix.data.schema import SequenceRecord
from helix.eval.dedup import dedup_report
from helix.eval.metrics import classification_metrics


@dataclass
class ClassicalBaselineResult:
    """Metrics, row-level predictions, and fit provenance for one baseline."""

    metrics: dict[str, float]
    predictions: list[dict[str, Any]]
    metadata: dict[str, Any]
    feature_names: tuple[str, ...]
    # Metrics and rows re-scored on named subsets of the evaluation rows (same fit).
    subsets: dict[str, tuple[dict[str, float], list[dict[str, Any]]]] = field(default_factory=dict)


def _normalized_sequence(record: SequenceRecord) -> str:
    return "".join(record.sequence.upper().split())


def _label(record: SequenceRecord) -> str:
    if record.function_label is None:
        raise ValueError(
            f"Classical baselines require function_label on every row; "
            f"missing on {record.record_id or '<no id>'}"
        )
    return str(record.function_label)


def _group_value(record: SequenceRecord, group_key: str | None) -> str | None:
    if group_key == "homology":
        return record.ortholog_group
    if group_key == "chromosome":
        return record.chrom
    if group_key == "species":
        return record.species
    return None


def assert_classical_split_safe(
    train_records: list[SequenceRecord],
    eval_records: list[SequenceRecord],
    *,
    group_key: str | None,
    allow_exact_duplicates: bool = False,
) -> dict[str, Any]:
    """Reject exact duplicate sequences and complete configured-group overlap.

    Sequences are compared after upper-casing, whitespace removal and ``U`` -> ``T``.
    With ``allow_exact_duplicates`` the exact-sequence overlap is counted and reported
    (``leakage_exact_duplicates``) instead of raising. Configured-group overlap stays a
    refusal: it means the split itself was built wrongly, not that a published
    partition repeats sequences.
    """
    if not train_records or not eval_records:
        raise ValueError("Classical baseline requires non-empty train and evaluation splits")

    n_duplicates = dedup_report(train_records, eval_records).n_duplicate_sequences
    if n_duplicates and not allow_exact_duplicates:
        raise ValueError(
            f"Leakage detected: {n_duplicates} exact sequence(s) occur in "
            "both train and evaluation (--test-protocol official|both records this "
            "instead of refusing)"
        )

    official_names = {
        "train",
        "training",
        "validation",
        "valid",
        "val",
        "dev",
        "test",
    }
    source_partitioned = all(
        str(record.meta.get("source_split", "")).strip().lower() in official_names
        for record in train_records + eval_records
    )
    train_groups = [_group_value(record, group_key) for record in train_records]
    eval_groups = [_group_value(record, group_key) for record in eval_records]
    complete_groups = (
        not source_partitioned
        and bool(group_key)
        and all(value is not None for value in train_groups + eval_groups)
    )
    overlap: set[str] = set()
    if complete_groups:
        overlap = {str(value) for value in train_groups} & {
            str(value) for value in eval_groups
        }
        if overlap:
            raise ValueError(
                f"Leakage detected: configured {group_key} groups occur in both "
                f"train and evaluation: {sorted(overlap)[:5]}"
            )

    return {
        "exact_sequence_overlap": n_duplicates,
        "leakage_exact_duplicates": n_duplicates,
        "exact_overlap_allowed": allow_exact_duplicates,
        "group_key": group_key,
        "group_overlap_checked": complete_groups,
        "group_overlap": 0 if complete_groups else None,
        "official_partitions_preserved": source_partitioned,
    }


def _confidence_scores(classifier: Any, matrix: Any) -> np.ndarray:
    """Return class-aligned confidence scores for metric computation."""
    if hasattr(classifier, "predict_proba"):
        return np.asarray(classifier.predict_proba(matrix), dtype=np.float64)
    decision = np.asarray(classifier.decision_function(matrix), dtype=np.float64)
    if decision.ndim == 1:
        decision = np.column_stack((-decision, decision))
    decision -= decision.max(axis=1, keepdims=True)
    exp = np.exp(decision)
    return exp / exp.sum(axis=1, keepdims=True)


def run_classical_baseline(
    train_ds: HelixDataset,
    eval_ds: HelixDataset,
    *,
    model_name: str,
    seed: int,
    metrics: list[str] | None = None,
    k_min: int = 3,
    k_max: int = 6,
    min_df: int = 1,
    max_features: int | None = 250_000,
    c: float = 1.0,
    allow_exact_duplicates: bool = False,
    eval_subsets: Mapping[str, Sequence[bool]] | None = None,
) -> ClassicalBaselineResult:
    """Fit a character k-mer TF-IDF logistic or linear-SVM baseline.

    ``allow_exact_duplicates`` records train/evaluation sequence overlap instead of
    refusing it (the official-split side of the dedup protocol). ``eval_subsets`` maps a
    name to a keep mask over the evaluation rows; each non-empty subset is re-scored
    from the one fit and returned in ``ClassicalBaselineResult.subsets``.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    if model_name not in {"logistic", "svm"}:
        raise ValueError("model_name must be 'logistic' or 'svm'")
    if not 1 <= k_min <= k_max:
        raise ValueError("Expected 1 <= k_min <= k_max")
    if min_df < 1:
        raise ValueError("min_df must be at least 1")
    if c <= 0:
        raise ValueError("C must be positive")

    train_records = list(train_ds.records)
    eval_records = list(eval_ds.records)
    leakage = assert_classical_split_safe(
        train_records,
        eval_records,
        group_key=train_ds.config.split_group_key,
        allow_exact_duplicates=allow_exact_duplicates,
    )
    train_sequences = [_normalized_sequence(record) for record in train_records]
    eval_sequences = [_normalized_sequence(record) for record in eval_records]
    train_labels = [_label(record) for record in train_records]
    eval_labels = [_label(record) for record in eval_records]
    classes = sorted(set(train_labels))
    if len(classes) < 2:
        raise ValueError("Classical baseline training split must contain at least two classes")
    unseen = sorted(set(eval_labels) - set(classes))
    if unseen:
        raise ValueError(f"Evaluation contains labels absent from training: {unseen}")
    class_to_id = {label: index for index, label in enumerate(classes)}
    y_train = np.asarray([class_to_id[label] for label in train_labels], dtype=np.int64)
    y_eval = np.asarray([class_to_id[label] for label in eval_labels], dtype=np.int64)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(k_min, k_max),
        lowercase=False,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    x_train = vectorizer.fit_transform(train_sequences)
    x_eval = vectorizer.transform(eval_sequences)
    if model_name == "logistic":
        classifier: Any = LogisticRegression(
            C=c,
            max_iter=2_000,
            random_state=seed,
            solver="liblinear" if len(classes) == 2 else "lbfgs",
        )
    else:
        classifier = LinearSVC(C=c, random_state=seed, max_iter=10_000)
    classifier.fit(x_train, y_train)

    y_pred = np.asarray(classifier.predict(x_eval), dtype=np.int64)
    confidence = _confidence_scores(classifier, x_eval)
    metric_values = classification_metrics(y_eval, y_pred, confidence, metrics)
    decision = np.asarray(classifier.decision_function(x_eval), dtype=np.float64)
    if decision.ndim == 1:
        decision = np.column_stack((-decision, decision))

    predictions = []
    for index, record in enumerate(eval_records):
        row: dict[str, Any] = {
            "record_id": record.record_id or f"idx{index}",
            "source_split": record.meta.get("source_split"),
            "ortholog_group": record.ortholog_group,
            "true_label": eval_labels[index],
            "predicted_label": classes[int(y_pred[index])],
            "decision_scores": decision[index].tolist(),
        }
        if model_name == "logistic":
            row["probabilities"] = confidence[index].tolist()
        predictions.append(row)

    feature_names = tuple(str(value) for value in vectorizer.get_feature_names_out())
    vocabulary_sha256 = hashlib.sha256(
        json.dumps(feature_names, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    metadata = {
        "model": model_name,
        "feature_extractor": "character_kmer_tfidf",
        "k_min": k_min,
        "k_max": k_max,
        "min_df": min_df,
        "max_features": max_features,
        "c": c,
        "seed": seed,
        "n_train": len(train_records),
        "n_evaluation": len(eval_records),
        "classes": classes,
        "vocabulary_size": len(feature_names),
        "vocabulary_sha256": vocabulary_sha256,
        "fit_scope": "train_only",
        "leakage_checks": leakage,
    }
    subsets: dict[str, tuple[dict[str, float], list[dict[str, Any]]]] = {}
    for subset_name, mask in (eval_subsets or {}).items():
        if len(mask) != len(eval_records):
            raise ValueError(
                f"Subset {subset_name!r} has {len(mask)} flags for {len(eval_records)} rows"
            )
        rows = np.flatnonzero(np.asarray(mask, dtype=bool))
        if rows.size:
            subsets[subset_name] = (
                classification_metrics(y_eval[rows], y_pred[rows], confidence[rows], metrics),
                [predictions[int(row)] for row in rows],
            )
    return ClassicalBaselineResult(
        metrics=metric_values,
        predictions=predictions,
        metadata=metadata,
        feature_names=feature_names,
        subsets=subsets,
    )
