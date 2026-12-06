"""Publication-result generation: seeds, controls, efficiency, and fail-closed tables."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from helix.data.collate import Collator
from helix.data.dataset import HelixDataset
from helix.eval.ablations import EVALUATION_ONLY_CONDITIONS, EXPERIMENT_MATRIX, conditions_for_groups
from helix.eval.efficiency import measure_efficiency
from helix.eval.motif import validate_motifs
from helix.eval.results import summarize_results, write_canonical_result, write_summary_tables


def _result(tmp_path: Path, name: str, seed: int, condition: str, value: float) -> None:
    write_canonical_result(
        tmp_path / "runs" / "demo",
        name,
        run_id="demo",
        workflow="benchmark",
        task="gue_prom",
        split="test",
        seed=seed,
        condition=condition,
        metrics={"mcc": value},
        predictions=[{"record_id": "r", "mcc": value}],
        efficiency_trace=[{"iteration": 0, "forward_ms": 1.0}],
        provenance={
            "run_id": "demo",
            "checkpoint_sha256": "abc",
            "data_hashes": {"data_jsonl": "def"},
            "split": "test",
        },
        config={"profile": "tiny", "seed": seed},
    )


def test_summary_requires_seeds_and_skips_undefined_paired_tests(tmp_path):
    from helix.eval.results import load_canonical_results

    for seed, value in ((0, 0.1), (1, 0.2), (2, 0.3)):
        _result(tmp_path, f"full_seed{seed}", seed, "full", value)
        _result(tmp_path, f"ablated_seed{seed}", seed, "no_nce", value)
    paths = sorted((tmp_path / "runs" / "demo" / "canonical").glob("*.json"))
    rows = summarize_results(load_canonical_results(paths), required_seeds=[0, 1, 2])
    ablated = next(row for row in rows if row["condition"] == "no_nce")
    assert ablated["paired_p_vs_baseline"] == ""
    assert ablated["n_seeds"] == 3
    assert ablated["ci95_low"] < ablated["mean"] < ablated["ci95_high"]
    partial = [path for path in paths if path.name != "ablated_seed2.json"]
    with pytest.raises(ValueError, match="Required seeds"):
        summarize_results(load_canonical_results(partial), required_seeds=[0, 1, 2])
    duplicated = load_canonical_results(paths)
    duplicated.append(next(result for result in duplicated if result["condition"] == "full"))
    with pytest.raises(ValueError, match="duplicated"):
        summarize_results(duplicated, required_seeds=[0, 1, 2])


def test_tables_fail_when_required_runs_or_matrix_groups_are_missing(tmp_path):
    for seed in (0, 1, 2):
        _result(tmp_path, f"full_seed{seed}", seed, "full", 0.2 + seed)
    from helix.eval.results import load_canonical_results

    paths = sorted((tmp_path / "runs" / "demo" / "canonical").glob("*.json"))
    rows = summarize_results(load_canonical_results(paths), required_seeds=[0, 1, 2])
    write_summary_tables(rows, tmp_path / "paper")
    tex = (tmp_path / "paper" / "metrics.tex").read_text(encoding="utf-8")
    csv_text = (tmp_path / "paper" / "metrics.csv").read_text(encoding="utf-8")
    assert "full" in tex and "mcc" in tex
    assert "dummy" not in csv_text.lower()
    assert "mcc" in csv_text
    script = Path(__file__).parents[1] / "scripts" / "build_paper_tables.py"
    import subprocess
    import sys

    missing = subprocess.run(
        [
            sys.executable,
            str(script),
            "--results-root",
            str(tmp_path / "runs"),
            "--run",
            "does-not-exist",
            "--out",
            str(tmp_path / "missing"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode != 0
    assert "Missing requested run" in missing.stderr + missing.stdout

    from helix.cli import cmd_result_tables

    args = type("Args", (), {})()
    args.input = [str(tmp_path / "runs" / "demo")]
    args.out = tmp_path / "cli-paper"
    args.seeds = [0, 1, 2]
    args.metric = None
    args.baseline = "full"
    args.require_condition = []
    args.matrix_group = ["motif_controls"]
    with pytest.raises(ValueError, match="Required result conditions"):
        cmd_result_tables(args)
    assert "random_filter_control" in conditions_for_groups(["motif_controls"])
    assert set(conditions_for_groups(["motif_controls"])) >= EVALUATION_ONLY_CONDITIONS
    trainable = {
        name
        for names in EXPERIMENT_MATRIX.values()
        for name in names
        if name not in EVALUATION_ONLY_CONDITIONS
    }
    from helix.eval.ablations import ABLATIONS

    assert trainable <= set(ABLATIONS)


def test_canonical_artifact_records_provenance(tmp_path, tiny_config):
    from helix.cli import _write_evaluation

    tiny_config.run.run_name = "prov-run"
    path = _write_evaluation(
        tiny_config,
        tmp_path,
        "prov-run",
        "validation",
        workflow="validation",
        task="gue_prom",
        split="validation",
        seed=0,
        condition="full",
        metrics={"mlm_accuracy": 0.5},
        predictions=[{"record_id": "r1", "source_split": "validation"}],
        provenance={
            "run_id": "prov-run",
            "checkpoint_tag": "best",
            "checkpoint_sha256": "c" * 64,
            "data_hashes": {"data_jsonl": "d" * 64, "manifest": "e" * 64},
        },
        efficiency_trace=[{"iteration": 0, "bases_per_s": 10.0, "peak_vram_gb": None}],
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["provenance"]["run_id"] == "prov-run"
    assert payload["provenance"]["checkpoint_sha256"] == "c" * 64
    assert payload["provenance"]["data_hashes"]["data_jsonl"] == "d" * 64
    assert payload["provenance"]["split"] == "validation"
    assert payload["provenance"]["matched_compute"]["seed"] == 0
    assert payload["resolved_config"]["run"]["run_name"] == "prov-run"
    assert payload["environment"]["python"]
    assert Path(payload["artifacts"]["raw_predictions"])
    assert (path.parent.parent / "predictions" / "validation.jsonl").is_file()
    assert (path.parent.parent / "efficiency" / "validation.jsonl").is_file()


def test_random_filters_do_not_change_the_checkpoint(model, synthetic, tiny_config):
    records, n_motifs = synthetic
    dataset = HelixDataset(
        records, tiny_config.data, training=False, n_motif_types=n_motifs, seed=0
    )
    before = model.motif_module.filter_logits.detach().clone()
    learned, learned_rows = validate_motifs(
        model, dataset, tiny_config.data, torch.device("cpu"), seed=1
    )
    control, control_rows = validate_motifs(
        model,
        dataset,
        tiny_config.data,
        torch.device("cpu"),
        seed=1,
        randomize_filters=True,
    )
    assert torch.equal(before, model.motif_module.filter_logits.detach())
    assert learned["macro_auroc"] != control["macro_auroc"] or (
        learned_rows[0]["probabilities"] != control_rows[0]["probabilities"]
    )


def test_efficiency_reports_compute_fields(model, datasets, tiny_config):
    summary, trace = measure_efficiency(
        model,
        datasets[2] if len(datasets[2]) else datasets[0],
        tiny_config.data,
        torch.device("cpu"),
        n_iters=1,
        warmup=0,
        return_trace=True,
    )
    assert summary["params_trainable"] > 0
    assert summary["bases_per_s"] > 0
    assert summary["compression_ratio"] > 0
    assert summary["peak_vram_gb"] is None
    assert trace and "forward_ms" in trace[0]


def test_probe_readout_scores_every_motif_control(tiny_config, synthetic, datasets):
    """no_motif_bank has no presence head, so motif_controls rely on the probe readout."""
    from helix.eval.ablations import make_ablation_config
    from helix.model import HelixModel

    records, n_motifs = synthetic
    train = HelixDataset(
        records[:24], tiny_config.data, training=False, n_motif_types=n_motifs, seed=0,
        apply_masking=False,
    )
    evaluation = HelixDataset(
        records[24:], tiny_config.data, training=False, n_motif_types=n_motifs, seed=0,
        apply_masking=False,
    )
    tiny_config.model.heads.n_domains = max(2, datasets[0].num_domains)
    ablated = make_ablation_config(tiny_config, "no_motif_bank")
    model = HelixModel(ablated.model)
    batch = Collator()([evaluation[0], evaluation[1]])
    assert model(batch["input_ids"], batch["attention_mask"]).presence_logits is None
    with pytest.raises(ValueError, match="probe readout"):
        validate_motifs(model, evaluation, tiny_config.data, torch.device("cpu"))
    for control in (False, True):
        metrics, rows = validate_motifs(
            model, evaluation, tiny_config.data, torch.device("cpu"), seed=0,
            randomize_filters=control, readout="probe", train_dataset=train,
        )
        assert 0.0 <= metrics["macro_auroc"] <= 1.0
        assert metrics["n_probe_features"] == model.config.motif_module.n_filters
        assert len(rows) == len(evaluation)
    with pytest.raises(ValueError, match="training split"):
        validate_motifs(model, evaluation, tiny_config.data, torch.device("cpu"), readout="probe")


def test_paired_test_columns_reach_csv_latex_and_paper_script(tmp_path):
    import csv
    import subprocess
    import sys

    from scipy import stats

    full = (0.50, 0.55, 0.61)
    ablated = (0.41, 0.49, 0.50)
    for seed in (0, 1, 2):
        _result(tmp_path, f"full_seed{seed}", seed, "full", full[seed])
        _result(tmp_path, f"no_nce_seed{seed}", seed, "no_nce", ablated[seed])
    script = Path(__file__).parents[1] / "scripts" / "build_paper_tables.py"
    completed = subprocess.run(
        [
            sys.executable, str(script), "--results-root", str(tmp_path / "runs"),
            "--run", "demo", "--out", str(tmp_path / "paper"), "--seeds", "0", "1", "2",
        ],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    with (tmp_path / "paper" / "metrics.csv").open(encoding="utf-8") as handle:
        rows = {row["condition"]: row for row in csv.DictReader(handle) if row["metric"] == "mcc"}
    expected = stats.ttest_rel(ablated, full)
    row = rows["no_nce"]
    assert row["paired_test"].startswith("paired t-test")
    assert row["baseline"] == "full"
    assert row["df"] == "2"
    assert float(row["t_statistic"]) == pytest.approx(float(expected.statistic))
    assert float(row["paired_p_vs_baseline"]) == pytest.approx(float(expected.pvalue))
    assert rows["full"]["t_statistic"] == "" and rows["full"]["df"] == ""
    tex = (tmp_path / "paper" / "metrics.tex").read_text(encoding="utf-8")
    assert "$t$ & df & Paired p" in tex
