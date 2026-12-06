"""Deduplicated-test evaluation protocol: helper counts, CLI records, tables, skips."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from helix.build import build_model
from helix.config import load_config
from helix.config.loader import save_config
from helix.data.schema import SequenceRecord, write_jsonl
from helix.eval.dedup import (
    apply_test_protocol,
    dedup_records,
    dedup_report,
    dedup_split_name,
    dedup_splits,
    normalize_sequence,
    rescore_predictions,
    reverse_complement_sequence,
)
from helix.eval.metrics import classification_metrics
from helix.eval.results import load_canonical_results, summarize_results, write_summary_tables
from helix.train.checkpoint import Checkpointable, CheckpointManager, TrainState


# ---------------------------------------------------------------- helpers ----------
def _dna(rng: np.random.Generator, n: int = 60) -> str:
    return "".join(rng.choice(list("ACGT"), n))


def _record(sequence: str, label: int | None, split: str, name: str, **kw) -> SequenceRecord:
    return SequenceRecord(
        sequence=sequence,
        modality="DNA",
        function_label=None if label is None else str(label),
        record_id=name,
        meta={"source_split": split},
        **kw,
    )


def _leaky_task(n_train: int = 24, n_test: int = 12, seed: int = 0) -> list[SequenceRecord]:
    """Official train/test task whose test split repeats three train sequences.

    Test rows 0-2 are an exact copy, a lower-case copy and a copy with a different label
    of train rows 0-2. The other test rows are fresh. Test labels alternate, so the
    deduplicated split keeps both classes.
    """
    rng = np.random.default_rng(seed)
    train = [_record(_dna(rng), i % 2, "train", f"tr{i}") for i in range(n_train)]
    test = [_record(_dna(rng), i % 2, "test", f"te{i}") for i in range(n_test)]
    test[0].sequence = train[0].sequence
    test[1].sequence = train[1].sequence.lower()
    test[2].sequence = train[2].sequence
    return train + test


def _save_run(tmp_path: Path, cfg, run_name: str) -> None:
    cfg.run.run_name = run_name
    run_dir = tmp_path / cfg.run.output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    CheckpointManager(tmp_path / cfg.run.checkpoint_root / run_name).save(
        Checkpointable(model=build_model(cfg, initialize_motifs=False)),
        TrainState(step=1),
        cfg.to_dict(),
        tag="best",
        manifest_hashes={"data_jsonl": "0" * 64},
    )


def _canonical(tmp_path: Path, run: str, cfg=None) -> dict[str, dict]:
    cfg = cfg or load_config("tiny")
    folder = tmp_path / cfg.run.output_root / run / "canonical"
    return {path.name: json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))}


# ------------------------------------------------------------------ helper ---------
def test_dedup_helper_counts_normalization_and_split_names():
    rng = np.random.default_rng(1)
    train = [_record(_dna(rng), i % 2, "train", f"tr{i}") for i in range(6)]
    fresh = [_record(_dna(rng), 0, "test", f"new{i}") for i in range(3)]
    exact = _record(train[0].sequence, 0, "test", "exact")
    lower = _record(train[1].sequence.lower(), 1, "test", "lower")
    spaced = _record(" ".join([train[2].sequence[:30], train[2].sequence[30:]]), 0, "test", "spaced")
    rna = _record(train[3].sequence.replace("T", "U"), 1, "test", "rna")
    rc = _record(reverse_complement_sequence(train[4].sequence), 0, "test", "rc")
    again = _record(train[0].sequence, 1, "test", "again")  # same sequence twice in test
    test = fresh + [exact, lower, spaced, rna, rc, again]

    kept, report = dedup_records(train, test)
    assert [r.record_id for r in kept] == ["new0", "new1", "new2", "rc"]
    assert report.n_eval_before == 9 and report.n_eval_after == 4
    assert report.n_dropped_train_duplicates == 5
    assert report.n_duplicate_sequences == 4  # distinct sequences; "exact" and "again" share one
    assert report.reverse_complement is False
    assert report.counts()["leakage_exact_duplicates"] == 4

    # The reverse-complement option is off by default and documented as opt in.
    kept_rc, report_rc = dedup_records(train, test, reverse_complement=True)
    assert [r.record_id for r in kept_rc] == ["new0", "new1", "new2"]
    assert report_rc.n_dropped_train_duplicates == 6 and report_rc.reverse_complement is True

    assert normalize_sequence(" acgu\nN ") == "ACGTN"
    assert reverse_complement_sequence("AACGT") == "ACGTT"

    # Validation is deduplicated against train too, and the names are canonical.
    parts = dedup_splits(train, {"validation": [exact, fresh[0]], "test": test})
    assert set(parts) == {"validation_dedup", "test_dedup"}
    assert parts["validation_dedup"][1].n_dropped_train_duplicates == 1
    assert [r.record_id for r in parts["test_dedup"][0]] == [r.record_id for r in kept]
    assert dedup_split_name("test") == "test_dedup" == dedup_split_name("test_dedup")


def test_rescoring_a_subset_equals_scoring_that_subset():
    rng = np.random.default_rng(2)
    prob = rng.dirichlet([1.0, 1.0], size=12)
    y_true = rng.integers(0, 2, size=12)
    y_pred = prob.argmax(axis=1)
    rows = [
        {"true_label": int(t), "predicted_label": int(p), "probabilities": q.tolist()}
        for t, p, q in zip(y_true, y_pred, prob, strict=True)
    ]
    keep = [i % 3 != 0 for i in range(12)]
    metrics = {**classification_metrics(y_true, y_pred, prob), "trainable_fraction": 0.5}
    new_metrics, kept_rows = rescore_predictions(metrics, rows, keep)
    mask = np.asarray(keep)
    expected = classification_metrics(y_true[mask], y_pred[mask], prob[mask])
    assert len(kept_rows) == int(mask.sum())
    assert new_metrics["trainable_fraction"] == 0.5
    for key, value in expected.items():
        assert new_metrics[key] == pytest.approx(value)
    with pytest.raises(ValueError, match="prediction rows"):
        rescore_predictions(metrics, rows, keep[:-1])


def test_apply_test_protocol_variants_and_empty_dedup():
    records = _leaky_task()
    train = [r for r in records if r.meta["source_split"] == "train"]
    test = [r for r in records if r.meta["source_split"] == "test"]
    rows = [
        {"true_label": int(r.function_label), "predicted_label": int(r.function_label),
         "probabilities": [0.0, 1.0] if r.function_label == "1" else [1.0, 0.0]}
        for r in test
    ]
    messages: list[str] = []
    both = apply_test_protocol(
        "both", "test", train, test, {"mcc": 1.0}, rows, task="demo", log=messages.append
    )
    assert [(v.split, v.protocol) for v in both] == [("test", "official"), ("test_dedup", "dedup")]
    official, dedup = both
    assert official.provenance["leakage_exact_duplicates"] == 3
    assert official.provenance["official_split_leaky"] is True
    assert official.provenance["n_dropped_train_duplicates"] == 0
    assert dedup.provenance["n_eval_before"] == 12 and dedup.provenance["n_eval_after"] == 9
    assert dedup.provenance["n_dropped_train_duplicates"] == 3
    assert len(official.predictions) == 12 and len(dedup.predictions) == 9
    assert len(messages) == 1 and "LEAKY" in messages[0] and "demo" in messages[0]
    assert [v.split for v in apply_test_protocol("official", "test", train, test, {}, rows)] == ["test"]
    only = apply_test_protocol("dedup", "validation", train, test, {}, rows)
    assert [v.split for v in only] == ["validation_dedup"]
    with pytest.raises(ValueError, match="must be one of"):
        apply_test_protocol("none", "test", train, test, {}, rows)
    # Every test row is a train sequence: both skips the dedup record, dedup refuses.
    everything = [_record(r.sequence, 0, "test", f"x{i}") for i, r in enumerate(train[:4])]
    quiet = apply_test_protocol(
        "both", "test", train, everything, {}, [], log=messages.append
    )
    assert [v.split for v in quiet] == ["test"]
    with pytest.raises(ValueError, match="empty after removing"):
        apply_test_protocol("dedup", "test", train, everything, {}, [])


# ------------------------------------------------------ classical baseline ---------
def _classical(tmp_path: Path, data: Path, run: str, *extra: str, models=("logistic", "svm")) -> None:
    from helix.cli import main

    main([
        "--base-dir", str(tmp_path), "classical-baseline", "--config", "tiny",
        "--run-name", run, "--data", str(data), "--models", *models,
        "--seeds", "0", "--k-min", "3", "--k-max", "3", *extra,
    ])


def test_classical_both_writes_official_and_dedup_records_per_model(tmp_path):
    data = tmp_path / "gue__leaky.jsonl"
    write_jsonl(_leaky_task(), str(data))
    _classical(tmp_path, data, "both")  # --test-protocol defaults to both
    results = _canonical(tmp_path, "both")
    assert sorted(results) == [
        "gue__leaky__classical_logistic_test_dedup_seed0.json",
        "gue__leaky__classical_logistic_test_seed0.json",
        "gue__leaky__classical_svm_test_dedup_seed0.json",
        "gue__leaky__classical_svm_test_seed0.json",
    ]
    for model in ("logistic", "svm"):
        official = results[f"gue__leaky__classical_{model}_test_seed0.json"]
        dedup = results[f"gue__leaky__classical_{model}_test_dedup_seed0.json"]
        assert official["split"] == "test" and dedup["split"] == "test_dedup"
        assert official["provenance"]["test_protocol"] == "official"
        assert official["provenance"]["leakage_exact_duplicates"] == 3
        assert official["provenance"]["official_split_leaky"] is True
        assert official["provenance"]["leakage_checks"]["exact_sequence_overlap"] == 3
        assert official["provenance"]["leakage_checks"]["exact_overlap_allowed"] is True
        assert official["resolved_config"]["classical_baseline"]["n_evaluation"] == 12
        prov = dedup["provenance"]
        assert prov["test_protocol"] == "dedup" and prov["eval_split"] == "test"
        assert (prov["n_eval_before"], prov["n_eval_after"]) == (12, 9)
        assert prov["n_dropped_train_duplicates"] == 3 and prov["dedup_reverse_complement"] is False
        assert prov["leakage_checks"]["exact_sequence_overlap"] == 0
        assert dedup["resolved_config"]["classical_baseline"]["n_evaluation"] == 9
        predictions = (tmp_path / "results" / "runs" / "both" / dedup["artifacts"]["raw_predictions"])
        ids = [json.loads(line)["record_id"] for line in predictions.read_text().splitlines()]
        assert len(ids) == 9 and not {"te0", "te1", "te2"} & set(ids)

    # The dedup record of `both` is what a dedup-only run produces from its own fit.
    _classical(tmp_path, data, "only", "--test-protocol", "dedup")
    only = _canonical(tmp_path, "only")
    assert sorted(only) == [
        "gue__leaky__classical_logistic_test_dedup_seed0.json",
        "gue__leaky__classical_svm_test_dedup_seed0.json",
    ]
    for name, payload in only.items():
        assert payload["metrics"] == pytest.approx(results[name]["metrics"])
        assert payload["provenance"]["leakage_checks"]["exact_overlap_allowed"] is False

    _classical(tmp_path, data, "official", "--test-protocol", "official", models=("logistic",))
    assert sorted(_canonical(tmp_path, "official")) == ["gue__leaky__classical_logistic_test_seed0.json"]


def test_classical_refuses_leaky_split_only_when_duplicates_are_not_allowed(tmp_path, tiny_config):
    from helix.data.pipeline import build_datasets
    from helix.eval.classical import run_classical_baseline

    train, _, test = build_datasets(_leaky_task(), tiny_config.data, seed=0)
    with pytest.raises(ValueError, match="exact sequence"):
        run_classical_baseline(train, test, model_name="logistic", seed=0, k_min=3, k_max=3)
    result = run_classical_baseline(
        train, test, model_name="logistic", seed=0, k_min=3, k_max=3,
        allow_exact_duplicates=True,
        eval_subsets={"dedup": dedup_report(train.records, test.records).keep},
    )
    assert result.metadata["leakage_checks"]["leakage_exact_duplicates"] == 3
    metrics, rows = result.subsets["dedup"]
    assert len(rows) == 9 and set(metrics) <= {"accuracy", "mcc", "macro_f1", "auroc", "auprc"}
    # An explicit flag lifts the refusal for a dedup-only run too (a no-op there).
    data = tmp_path / "gue__leaky.jsonl"
    write_jsonl(_leaky_task(), str(data))
    _classical(tmp_path, data, "flag", "--test-protocol", "dedup", "--allow-train-test-duplicates",
               models=("logistic",))
    assert len(_canonical(tmp_path, "flag")) == 1


def test_classical_dedup_reverse_complement_drops_more(tmp_path):
    records = _leaky_task()
    test4 = next(r for r in records if r.record_id == "te4")
    train4 = next(r for r in records if r.record_id == "tr4")
    test4.sequence = reverse_complement_sequence(train4.sequence)
    data = tmp_path / "gue__rc.jsonl"
    write_jsonl(records, str(data))
    _classical(tmp_path, data, "fwd", models=("logistic",))
    _classical(tmp_path, data, "rc", "--dedup-reverse-complement", models=("logistic",))
    fwd = _canonical(tmp_path, "fwd")["gue__rc__classical_logistic_test_dedup_seed0.json"]
    rc = _canonical(tmp_path, "rc")["gue__rc__classical_logistic_test_dedup_seed0.json"]
    assert fwd["provenance"]["n_dropped_train_duplicates"] == 3
    assert rc["provenance"]["n_dropped_train_duplicates"] == 4
    assert rc["provenance"]["dedup_reverse_complement"] is True


def test_tasks_without_function_labels_are_skipped(tmp_path, capsys):
    rng = np.random.default_rng(3)
    per_base = [
        _record(_dna(rng), None, split, f"{split}{i}", structure=[0] * 60)
        for split in ("train", "test")
        for i in range(8)
    ]
    data = tmp_path / "beacon__secondary_structure.jsonl"
    write_jsonl(per_base, str(data))
    _classical(tmp_path, data, "skip", models=("logistic",))
    assert "[skip] beacon__secondary_structure" in capsys.readouterr().out
    assert not (tmp_path / "results" / "runs" / "skip" / "canonical").exists()

    from helix.cli import main

    cfg = load_config("tiny")
    _save_run(tmp_path, cfg, "ckpt")
    for command in ("benchmark", "compression-sweep", "loso"):
        main([
            "--base-dir", str(tmp_path), command, "--config", "tiny", "--run-name", "ckpt",
            "--data", str(data), "--seeds", "0",
        ])
        assert "[skip] beacon__secondary_structure" in capsys.readouterr().out
    assert not (tmp_path / "results" / "runs" / "ckpt" / "canonical").exists()


# ------------------------------------------------------------- benchmark -----------
@pytest.mark.parametrize("mode", ["probe", "probe_torch", "lora", "full"])
def test_benchmark_writes_official_and_dedup_from_one_scoring_pass(tmp_path, mode):
    from helix.cli import main

    data = tmp_path / "gue__leaky.jsonl"
    write_jsonl(_leaky_task(), str(data))
    cfg = load_config("tiny")
    _save_run(tmp_path, cfg, "bench")
    main([
        "--base-dir", str(tmp_path), "benchmark", "--config", "tiny", "--run-name", "bench",
        "--data", str(data), "--mode", mode, "--seeds", "0", "--steps", "2",
    ])
    results = _canonical(tmp_path, "bench")
    official = results[f"gue__leaky__benchmark_full_{mode}_test_seed0.json"]
    dedup = results[f"gue__leaky__benchmark_full_{mode}_test_dedup_seed0.json"]
    assert len(results) == 2
    assert (official["workflow"], official["split"]) == ("benchmark", "test")
    assert dedup["split"] == "test_dedup"
    assert official["provenance"]["leakage_exact_duplicates"] == 3
    assert official["provenance"]["test_protocol"] == "official"
    prov = dedup["provenance"]
    assert (prov["test_protocol"], prov["n_eval_before"], prov["n_eval_after"]) == ("dedup", 12, 9)
    assert prov["n_dropped_train_duplicates"] == 3 and prov["split"] == "test_dedup"
    for payload in (official, dedup):
        assert "mcc" in payload["metrics"] and "efficiency" in payload["metrics"]
    run_dir = tmp_path / "results" / "runs" / "bench"
    rows = [json.loads(line) for line in (run_dir / dedup["artifacts"]["raw_predictions"]).read_text().splitlines()]
    assert len(rows) == 9 and not {"te0", "te1", "te2"} & {row["record_id"] for row in rows}
    # The dedup score is the official predictions re-scored on the kept rows.
    y_true = np.array([row["true_label"] for row in rows])
    y_pred = np.array([row["predicted_label"] for row in rows])
    y_prob = np.array([row["probabilities"] for row in rows])
    expected = classification_metrics(y_true, y_pred, y_prob, cfg.eval.metrics)
    for key, value in expected.items():
        assert dedup["metrics"][key] == pytest.approx(value)

    # --test-protocol official keeps the old single record.
    main([
        "--base-dir", str(tmp_path), "benchmark", "--config", "tiny", "--run-name", "bench",
        "--data", str(data), "--mode", "probe", "--seeds", "0", "--test-protocol", "official",
        "--condition", "official_only",
    ])
    assert "gue__leaky__benchmark_official_only_probe_test_seed0.json" in _canonical(tmp_path, "bench")
    assert "gue__leaky__benchmark_official_only_probe_test_dedup_seed0.json" not in _canonical(
        tmp_path, "bench"
    )


def test_compression_sweep_writes_both_protocols_per_setting(tmp_path):
    from helix.cli import main

    data = tmp_path / "gue__leaky.jsonl"
    write_jsonl(_leaky_task(), str(data))
    cfg = load_config("tiny")
    cfg.model.tokenizer.use_rar = True
    cfg.model.tokenizer.max_compression = 4.0
    _save_run(tmp_path, cfg, "knob")
    main([
        "--base-dir", str(tmp_path), "compression-sweep", "--config", "tiny", "--run-name", "knob",
        "--data", str(data), "--thresholds", "0.4", "0.6", "--seeds", "0",
    ])
    results = load_canonical_results(sorted((tmp_path / "results" / "runs" / "knob" / "canonical").glob("*.json")))
    assert sorted((r["condition"], r["split"]) for r in results) == [
        ("knob_t0.4", "test"), ("knob_t0.4", "test_dedup"),
        ("knob_t0.6", "test"), ("knob_t0.6", "test_dedup"),
    ]
    for result in results:
        assert result["metrics"]["compression"]["backbone_tokens_mean"] > 0
        assert result["provenance"]["compression_measured_on"] == "test"
        expected = 9 if result["split"].endswith("_dedup") else 12
        assert result["provenance"]["n_eval_after"] == expected


# ------------------------------------------------------------------- loso ----------
def _loso_task() -> list[SequenceRecord]:
    """Three species with homology groups. One sequence recurs across groups and species."""
    rng = np.random.default_rng(5)
    shared = _dna(rng)
    records = []
    for species in ("sp0", "sp1", "sp2"):
        for group in range(8):
            sequence = shared if group < 3 else _dna(rng)
            records.append(
                _record(
                    sequence, group % 2, "train", f"{species}-g{group}",
                    species=species, ortholog_group=f"g{group}-{species}",
                )
            )
    return records


def test_loso_writes_official_and_dedup_records(tmp_path):
    from helix.cli import main

    data = tmp_path / "cross_species.jsonl"
    write_jsonl(_loso_task(), str(data))
    _save_run(tmp_path, load_config("tiny"), "loso")
    main([
        "--base-dir", str(tmp_path), "loso", "--config", "tiny", "--run-name", "loso",
        "--data", str(data), "--seeds", "0", "--task", "cross_species",
    ])
    results = _canonical(tmp_path, "loso")
    assert sorted(results) == [
        "cross_species__loso_full_dedup_seed0.json",
        "cross_species__loso_full_seed0.json",
    ]
    official = results["cross_species__loso_full_seed0.json"]
    dedup = results["cross_species__loso_full_dedup_seed0.json"]
    assert official["split"] == "leave_one_species_out"
    assert dedup["split"] == "leave_one_species_out_dedup"
    assert "dedup" not in official["metrics"] and "mean_mcc_gap" in dedup["metrics"]
    assert official["provenance"]["leakage_exact_duplicates"] > 0
    prov = dedup["provenance"]
    assert prov["test_protocol"] == "dedup"
    assert prov["n_dropped_train_duplicates"] > 0
    assert prov["n_eval_after"] == prov["n_eval_before"] - prov["n_dropped_train_duplicates"]
    run_dir = tmp_path / "results" / "runs" / "loso"
    official_rows = [json.loads(x) for x in (run_dir / official["artifacts"]["raw_predictions"]).read_text().splitlines()]
    dedup_rows = [json.loads(x) for x in (run_dir / dedup["artifacts"]["raw_predictions"]).read_text().splitlines()]
    assert any(row["exact_train_duplicate"] for row in official_rows)
    assert len(dedup_rows) == len([r for r in official_rows if not r["exact_train_duplicate"]])


# ---------------------------------------------------------------- tables -----------
def _table_result(tmp_path: Path, split: str, seed: int, value: float, **provenance) -> None:
    from helix.eval.results import write_canonical_result

    write_canonical_result(
        tmp_path / "runs" / "demo",
        f"gue__prom_core_tata__classical_{split}_seed{seed}",
        run_id="demo", workflow="classical_baseline", task="gue__prom_core_tata", split=split,
        seed=seed, condition="tfidf_char_logistic", metrics={"mcc": value},
        predictions=[{"record_id": "r"}], efficiency_trace=[],
        provenance={"split": split, **provenance}, config={"seed": seed},
    )


def test_result_tables_keep_official_and_dedup_splits_apart(tmp_path):
    official = {"test_protocol": "official", "n_eval_before": 613, "n_eval_after": 613,
                "n_dropped_train_duplicates": 0, "leakage_exact_duplicates": 16}
    dedup = {"test_protocol": "dedup", "n_eval_before": 613, "n_eval_after": 585,
             "n_dropped_train_duplicates": 28, "leakage_exact_duplicates": 16}
    for seed, (high, low) in enumerate(((0.9, 0.8), (0.92, 0.82), (0.88, 0.78))):
        _table_result(tmp_path, "test", seed, high, **official)
        _table_result(tmp_path, "test_dedup", seed, low, **dedup)
    paths = sorted((tmp_path / "runs" / "demo" / "canonical").glob("*.json"))
    rows = summarize_results(load_canonical_results(paths), required_seeds=[0, 1, 2])
    by_split = {row["split"]: row for row in rows}
    assert set(by_split) == {"test", "test_dedup"}
    assert by_split["test"]["mean"] == pytest.approx(0.9)
    assert by_split["test_dedup"]["mean"] == pytest.approx(0.8)
    assert (by_split["test"]["protocol"], by_split["test_dedup"]["protocol"]) == ("official", "dedup")
    assert by_split["test_dedup"]["base_split"] == "test"
    assert by_split["test"]["leaky"] is True and by_split["test_dedup"]["leaky"] == ""
    assert (by_split["test"]["n_eval"], by_split["test_dedup"]["n_eval"]) == (613, 585)
    assert by_split["test_dedup"]["n_dropped_train_duplicates"] == 28
    assert by_split["test"]["leakage_exact_duplicates"] == 16

    write_summary_tables(rows, tmp_path / "paper")
    with (tmp_path / "paper" / "metrics.csv").open(encoding="utf-8") as handle:
        table = {row["split"]: row for row in csv.DictReader(handle)}
    assert table["test"]["protocol"] == "official" and table["test"]["leaky"] == "True"
    assert table["test_dedup"]["protocol"] == "dedup" and table["test_dedup"]["n_eval"] == "585"
    tex = (tmp_path / "paper" / "metrics.tex").read_text(encoding="utf-8")
    assert "official (leaky)" in tex and "dedup" in tex and "$t$ & df & Paired p" in tex
    header = next(line for line in tex.splitlines() if line.startswith("Workflow"))
    spec = tex.splitlines()[0].split("{")[-1].rstrip("}")
    assert len(spec) == header.count("&") + 1


def test_results_without_protocol_fields_still_summarize(tmp_path):
    for seed in range(3):
        _table_result(tmp_path, "test", seed, 0.5 + seed / 10)
    paths = sorted((tmp_path / "runs" / "demo" / "canonical").glob("*.json"))
    row = summarize_results(load_canonical_results(paths), required_seeds=[0, 1, 2])[0]
    assert row["protocol"] == "official" and row["n_eval"] == "" and row["leaky"] == ""


def test_dedup_split_without_protocol_provenance_is_rejected(tmp_path):
    _table_result(tmp_path, "test_dedup", 0, 0.5)
    paths = sorted((tmp_path / "runs" / "demo" / "canonical").glob("*.json"))
    with pytest.raises(ValueError, match="test_protocol"):
        load_canonical_results(paths)
    _table_result(tmp_path, "test_dedup", 0, 0.5, test_protocol="dedup")
    with pytest.raises(ValueError, match="n_eval_before"):
        load_canonical_results(paths)
