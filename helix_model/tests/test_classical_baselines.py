"""Leakage, determinism, CLI, and artifact checks for classical baselines."""

from __future__ import annotations

import json

import pytest

from helix.data.pipeline import build_datasets
from helix.data.schema import SequenceRecord, write_jsonl
from helix.eval.classical import run_classical_baseline


def _records() -> list[SequenceRecord]:
    return [
        SequenceRecord(
            sequence="AAAAAACCCCCCAAAAAACCCCCCAAAAAACCCCCC",
            modality="DNA",
            function_label="a",
            record_id="train-a",
            meta={"source_split": "train"},
        ),
        SequenceRecord(
            sequence="CCCCCCAAAAAACCCCCCAAAAAACCCCCCAAAAAA",
            modality="DNA",
            function_label="b",
            record_id="train-b",
            meta={"source_split": "train"},
        ),
        SequenceRecord(
            sequence="AAAACCCCCCAAAACCCCCCAAAACCCCCCAAAA",
            modality="DNA",
            function_label="a",
            record_id="train-a2",
            meta={"source_split": "train"},
        ),
        SequenceRecord(
            sequence="CCCCAAAAAACCCCAAAAAACCCCAAAAAACCCC",
            modality="DNA",
            function_label="b",
            record_id="train-b2",
            meta={"source_split": "train"},
        ),
        SequenceRecord(
            sequence="TTTTTTGGGGGGTTTTTTGGGGGGTTTTTTGGGGGG",
            modality="DNA",
            function_label="a",
            record_id="test-a",
            meta={"source_split": "test"},
        ),
        SequenceRecord(
            sequence="GGGGGGTTTTTTGGGGGGTTTTTTGGGGGGTTTTTT",
            modality="DNA",
            function_label="b",
            record_id="test-b",
            meta={"source_split": "test"},
        ),
    ]


@pytest.mark.parametrize("model_name", ["logistic", "svm"])
def test_classical_vectorizer_fits_train_only_and_is_deterministic(tiny_config, model_name):
    train, _, test = build_datasets(_records(), tiny_config.data, seed=7)
    first = run_classical_baseline(
        train,
        test,
        model_name=model_name,
        seed=3,
        metrics=["accuracy", "mcc"],
        k_min=3,
        k_max=3,
    )
    second = run_classical_baseline(
        train,
        test,
        model_name=model_name,
        seed=3,
        metrics=["accuracy", "mcc"],
        k_min=3,
        k_max=3,
    )
    assert all("T" not in feature and "G" not in feature for feature in first.feature_names)
    assert first.metadata["fit_scope"] == "train_only"
    assert first.metadata["leakage_checks"]["official_partitions_preserved"] is True
    assert first.predictions == second.predictions
    assert first.metrics == second.metrics


def test_classical_rejects_exact_sequence_leakage(tiny_config):
    records = _records()
    records[-1].sequence = records[0].sequence
    train, _, test = build_datasets(records, tiny_config.data, seed=0)
    with pytest.raises(ValueError, match="exact sequence"):
        run_classical_baseline(train, test, model_name="logistic", seed=0)


def test_classical_cli_writes_canonical_artifacts(tmp_path, tiny_config):
    from helix.cli import main

    data_path = tmp_path / "task.jsonl"
    write_jsonl(_records(), str(data_path))
    main(
        [
            "--base-dir",
            str(tmp_path),
            "classical-baseline",
            "--config",
            "tiny",
            "--run-name",
            "classical-demo",
            "--data",
            str(data_path),
            "--models",
            "logistic",
            "--seeds",
            "11",
            "--k-min",
            "3",
            "--k-max",
            "3",
        ]
    )
    run_dir = tmp_path / tiny_config.run.output_root / "classical-demo"
    canonical = run_dir / "canonical" / "task__classical_logistic_test_seed11.json"
    payload = json.loads(canonical.read_text(encoding="utf-8"))
    assert payload["schema"] == "helix.canonical-result.v1"
    assert payload["condition"] == "tfidf_char_logistic"
    assert payload["resolved_config"]["classical_baseline"]["fit_scope"] == "train_only"
    assert payload["provenance"]["leakage_checks"]["exact_sequence_overlap"] == 0
    assert (run_dir / payload["artifacts"]["raw_predictions"]).is_file()


def test_two_tasks_in_one_run_keep_separate_canonical_results(tmp_path, tiny_config):
    """Result files carry the task, so a second task cannot overwrite the first."""
    from helix.cli import main
    from helix.eval.results import load_canonical_results

    for stem in ("gue__task_a", "gue__task_b"):
        data_path = tmp_path / f"{stem}.jsonl"
        write_jsonl(_records(), str(data_path))
        main(
            [
                "--base-dir", str(tmp_path), "classical-baseline", "--config", "tiny",
                "--run-name", "shared-run", "--data", str(data_path), "--models", "logistic",
                "--seeds", "0", "--k-min", "3", "--k-max", "3", "--test-protocol", "official",
            ]
        )
    run_dir = tmp_path / tiny_config.run.output_root / "shared-run"
    # The same discovery as `helix result-tables` and scripts/build_paper_tables.py.
    canonical = sorted((run_dir / "canonical").glob("*.json"))
    assert [path.name for path in canonical] == [
        "gue__task_a__classical_logistic_test_seed0.json",
        "gue__task_b__classical_logistic_test_seed0.json",
    ]
    assert sorted(tmp_path.rglob("canonical/*.json")) == canonical
    results = load_canonical_results(canonical)
    assert [result["task"] for result in results] == ["gue__task_a", "gue__task_b"]
    for result in results:
        assert (run_dir / result["artifacts"]["raw_predictions"]).is_file()
    predictions = sorted(path.name for path in (run_dir / "predictions").glob("*.jsonl"))
    assert len(predictions) == 2
    assert len(list((run_dir / "tables").glob("*_per_seed.csv"))) == 2
