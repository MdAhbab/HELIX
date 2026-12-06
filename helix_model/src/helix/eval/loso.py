"""Leave-One-Species-Out (LOSO) domain-generalisation evaluation.

Trains a frozen-embedding linear probe on all-but-one species and evaluates on both a
held-in test split (in-domain) and the held-out species (out-of-domain), reporting the
in- vs out-of-domain MCC gap -- the headline domain-generalisation metric.

With ``dedup=True`` each fold is also scored on its evaluation rows that do not occur
in the fold's training set (``helix.eval.dedup``), from the same fitted probe. The
result then carries a ``dedup`` entry with the same fields as the official one.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from helix.config.schema import DataConfig
from helix.data.dataset import HelixDataset, LabelVocab
from helix.data.schema import SequenceRecord
from helix.data.splits import grouped_split
from helix.eval.dedup import dedup_report, labeled_keep
from helix.eval.metrics import domain_gap
from helix.eval.supervised import extract_embeddings
from helix.model.helix import HelixModel


def _make_dataset(records, config, fvocab, dvocab, seed) -> HelixDataset:
    return HelixDataset(
        records, config, training=False, seed=seed,
        domain_vocab=dvocab, function_vocab=fvocab, apply_masking=False,
    )


def in_domain_group_key(records: list[SequenceRecord]) -> str:
    """Choose a complete homology or chromosome key.

    A key is usable only when every in-domain record has it. Partial metadata
    would otherwise become one group per unlabeled record, which is a shuffle.
    Homology wins when both keys are complete.
    """
    if records and all(record.ortholog_group for record in records):
        return "homology"
    if records and all(record.chrom for record in records):
        return "chromosome"
    raise ValueError(
        "LOSO requires ortholog_group or chrom on every in-domain record. "
        "Partial metadata is rejected because missing keys would be split per record."
    )


def partition_in_domain(
    records: list[SequenceRecord],
    held_out_species: str,
    *,
    seed: int = 0,
) -> tuple[list[SequenceRecord], list[SequenceRecord], list[SequenceRecord], str]:
    """Return in-domain train, in-domain test, held-out records, and the group key."""
    in_recs = [record for record in records if record.species != held_out_species]
    out_recs = [record for record in records if record.species == held_out_species]
    if not in_recs or not out_recs:
        raise ValueError(
            f"LOSO fold for {held_out_species!r} needs both in-domain and held-out records"
        )
    group_key = in_domain_group_key(in_recs)
    n_groups = len({record.group_key(group_key) for record in in_recs})
    if n_groups < 2:
        raise ValueError(
            f"LOSO needs at least two in-domain {group_key} groups for "
            f"held-out species {held_out_species!r}"
        )
    in_train, _, in_test = grouped_split(
        in_recs,
        group_key=group_key,
        val_fraction=0.0,
        test_fraction=max(0.2, 1.0 / n_groups),
        seed=seed,
    )
    if not in_test:
        raise RuntimeError("Grouped LOSO split unexpectedly produced an empty test set")
    overlap = {record.group_key(group_key) for record in in_train} & {
        record.group_key(group_key) for record in in_test
    }
    if overlap:
        raise RuntimeError(f"LOSO in-domain split leaked groups: {sorted(overlap)}")
    return in_train, in_test, out_recs, group_key


def _mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import matthews_corrcoef

    return float(matthews_corrcoef(y_true, y_pred)) if np.unique(y_true).size > 1 else 0.0


def leave_one_species_out(
    model: HelixModel, records: list[SequenceRecord], data_config: DataConfig, device,
    held_out_species: str, *, batch_size: int = 16, seed: int = 0,
    include_predictions: bool = False, dedup: bool = False,
    dedup_reverse_complement: bool = False,
) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression

    fvocab = LabelVocab.build_sorted(
        r.function_label for r in records if r.function_label is not None
    )
    dvocab = LabelVocab.build((r.species or "unknown") for r in records)

    in_recs = [record for record in records if record.species != held_out_species]
    out_present = [record for record in records if record.species == held_out_species]
    if not in_recs or not out_present:
        return {}
    in_train, in_test, out_recs, group_key = partition_in_domain(
        records, held_out_species, seed=seed
    )

    ds_tr = _make_dataset(in_train, data_config, fvocab, dvocab, seed)
    ds_inte = _make_dataset(in_test, data_config, fvocab, dvocab, seed)
    ds_out = _make_dataset(out_recs, data_config, fvocab, dvocab, seed)

    x_tr, y_tr = extract_embeddings(model, ds_tr, data_config, device, batch_size)
    if np.unique(y_tr).size < 2:
        return {}
    clf = LogisticRegression(max_iter=1000, random_state=seed).fit(x_tr, y_tr)

    x_in, y_in = extract_embeddings(model, ds_inte, data_config, device, batch_size)
    x_out, y_out = extract_embeddings(model, ds_out, data_config, device, batch_size)
    pred_in, pred_out = clf.predict(x_in), clf.predict(x_out)
    prob_in, prob_out = clf.predict_proba(x_in), clf.predict_proba(x_out)
    in_mcc = _mcc(y_in, pred_in)
    out_mcc = _mcc(y_out, pred_out)
    result: dict[str, Any] = dict(domain_gap(in_mcc, out_mcc))
    result["held_out_species"] = held_out_species
    result["in_domain_group_key"] = group_key
    duplicate_flags: dict[str, list[bool]] = {}
    if dedup:
        # Exact duplicates of the fold's training sequences, per evaluation partition.
        reports = {
            "in_domain_test": dedup_report(
                ds_tr.records, ds_inte.records, reverse_complement=dedup_reverse_complement
            ),
            "held_out_species": dedup_report(
                ds_tr.records, ds_out.records, reverse_complement=dedup_reverse_complement
            ),
        }
        keep_in = np.asarray(
            labeled_keep(ds_inte.records, reports["in_domain_test"].keep), dtype=bool
        )
        keep_out = np.asarray(
            labeled_keep(ds_out.records, reports["held_out_species"].keep), dtype=bool
        )
        duplicate_flags = {
            "in_domain_test": [not flag for flag in keep_in],
            "held_out_species": [not flag for flag in keep_out],
        }
        counts = {
            "held_out_species": held_out_species,
            "n_in_domain_before": reports["in_domain_test"].n_eval_before,
            "n_in_domain_after": reports["in_domain_test"].n_eval_after,
            "n_held_out_before": reports["held_out_species"].n_eval_before,
            "n_held_out_after": reports["held_out_species"].n_eval_after,
            "leakage_exact_duplicates": reports["in_domain_test"].n_duplicate_sequences
            + reports["held_out_species"].n_duplicate_sequences,
        }
        if keep_in.any() and keep_out.any():
            dedup_in = _mcc(y_in[keep_in], pred_in[keep_in])
            dedup_out = _mcc(y_out[keep_out], pred_out[keep_out])
            result["dedup"] = {**domain_gap(dedup_in, dedup_out), **counts}
        else:
            result["dedup"] = {**counts, "skipped": "an evaluation partition is empty after dedup"}
    if include_predictions:
        rows: list[dict[str, Any]] = []
        for split_name, dataset, y_true, y_pred, y_prob in (
            ("in_domain_test", ds_inte, y_in, pred_in, prob_in),
            ("held_out_species", ds_out, y_out, pred_out, prob_out),
        ):
            labeled = [
                record for record in dataset.records if record.function_label is not None
            ]
            rows.extend(
                {
                    "record_id": record.record_id or f"idx{index}",
                    "held_out_species": held_out_species,
                    "evaluation_partition": split_name,
                    "true_label": int(y_true[index]),
                    "predicted_label": int(y_pred[index]),
                    "probabilities": y_prob[index].tolist(),
                    **(
                        {"exact_train_duplicate": duplicate_flags[split_name][index]}
                        if dedup
                        else {}
                    ),
                }
                for index, record in enumerate(labeled)
            )
        result["predictions"] = rows
    return result


def loso_sweep(
    model: HelixModel, records: list[SequenceRecord], data_config: DataConfig, device,
    *, batch_size: int = 16, seed: int = 0, include_predictions: bool = False,
    dedup: bool = False, dedup_reverse_complement: bool = False,
) -> dict:
    """Run LOSO for every species and average the gaps.

    With ``dedup`` the result also has a ``dedup`` entry: the per-fold deduplicated
    scores, their means over the folds that kept both partitions non-empty, and the
    totals of rows dropped. Prediction rows carry ``exact_train_duplicate``.
    """
    species = sorted({r.species for r in records if r.species})
    folds = []
    for sp in species:
        res = leave_one_species_out(
            model,
            records,
            data_config,
            device,
            sp,
            batch_size=batch_size,
            seed=seed,
            include_predictions=include_predictions,
            dedup=dedup,
            dedup_reverse_complement=dedup_reverse_complement,
        )
        if res:
            folds.append(res)
    if not folds:
        return {"folds": []}
    predictions = [
        row
        for fold in folds
        for row in fold.pop("predictions", [])
    ]
    result = {
        "folds": folds,
        "mean_in_domain_mcc": float(np.mean([f["in_domain_mcc"] for f in folds])),
        "mean_out_domain_mcc": float(np.mean([f["out_domain_mcc"] for f in folds])),
        "mean_mcc_gap": float(np.mean([f["mcc_gap"] for f in folds])),
    }
    if dedup:
        fold_dedup = [fold.pop("dedup") for fold in folds]
        usable = [entry for entry in fold_dedup if "skipped" not in entry]
        dedup_result: dict[str, Any] = {
            "folds": fold_dedup,
            "n_folds_skipped": len(fold_dedup) - len(usable),
            "n_eval_before": sum(
                e["n_in_domain_before"] + e["n_held_out_before"] for e in fold_dedup
            ),
            "n_eval_after": sum(
                e["n_in_domain_after"] + e["n_held_out_after"] for e in fold_dedup
            ),
            "leakage_exact_duplicates": sum(e["leakage_exact_duplicates"] for e in fold_dedup),
        }
        if usable:
            dedup_result["mean_in_domain_mcc"] = float(np.mean([e["in_domain_mcc"] for e in usable]))
            dedup_result["mean_out_domain_mcc"] = float(np.mean([e["out_domain_mcc"] for e in usable]))
            dedup_result["mean_mcc_gap"] = float(np.mean([e["mcc_gap"] for e in usable]))
        result["dedup"] = dedup_result
    if include_predictions:
        result["predictions"] = predictions
    return result
