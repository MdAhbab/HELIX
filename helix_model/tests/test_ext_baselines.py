"""External baselines: CNN path, canonical test / test_dedup records, skipping, validation carve."""

from __future__ import annotations

import json

import numpy as np
import pytest

from helix.baselines.cli import main as baselines_main
from helix.baselines.data import TaskSkippedError, carve_validation, load_task
from helix.baselines.registry import MODELS, get_spec
from helix.baselines.runner import Overrides, result_name, run_task
from helix.data.schema import SequenceRecord, write_jsonl

N_DUP = 3
FAST = Overrides(max_steps=6, eval_every=3, patience=2, batch_size=16, grid=({"lr": 1e-3, "dropout": 0.1},))


def _random_seq(rng: np.random.Generator, motif: str, length: int = 60) -> str:
    seq = list("".join(rng.choice(list("ACGT"), size=length)))
    start = int(rng.integers(0, length - len(motif)))
    seq[start : start + len(motif)] = motif
    return "".join(seq)


def _records(*, with_val: bool = False, labelled: bool = True, seed: int = 0) -> list[SequenceRecord]:
    """A two-class task: class 1 carries GATTACA, class 0 carries CCCGGGC. Test has planted train copies."""
    rng = np.random.default_rng(seed)
    motifs = {0: "CCCGGGC", 1: "GATTACA"}
    rows: list[SequenceRecord] = []

    def add(split: str, n: int) -> None:
        for i in range(n):
            label = i % 2
            rows.append(SequenceRecord(
                sequence=_random_seq(rng, motifs[label]), modality="DNA",
                function_label=str(label) if labelled else None,
                record_id=f"{split}-{i}", meta={"source_split": split},
            ))

    add("train", 80)
    if with_val:
        add("validation", 16)
    add("test", 20)
    train = [r for r in rows if r.meta["source_split"] == "train"]
    tests = [r for r in rows if r.meta["source_split"] == "test"]
    for i in range(N_DUP):  # planted duplicates: test rows that are exact copies of train rows
        tests[i].sequence = train[i].sequence
        tests[i].function_label = train[i].function_label
    return rows


@pytest.fixture
def task_file(tmp_path):
    path = tmp_path / "toy__task.jsonl"
    write_jsonl(_records(), str(path))
    return path


def test_registry_lists_every_cli_model():
    assert set(MODELS) == {
        "cnn", "caduceus_ps", "ntv2_50m", "dnabert2", "hyenadna_small",
        "ldarnet_2m", "rinalmo_micro", "rnafm", "helix_t4", "helix_t4_novicreg",
        "helix_g4_final", "helix_g4_p2", "helix_t4_v2", "helix_t4_v2_attn",
        "helix_t4_v2_jepa", "helix_final", "helix_final_best", "helix_final_r1p5",
    }
    for key, spec in MODELS.items():
        assert spec.key == key
        if spec.kind == "helix":
            assert spec.extra["checkpoint_run"] and spec.hf_id is None
        elif spec.kind != "cnn":
            assert spec.hf_id and spec.revision and len(spec.revision) == 40
    with pytest.raises(ValueError, match="Unknown baseline model"):
        get_spec("nope")


def test_cnn_writes_test_and_test_dedup_records(tmp_path, task_file):
    written = run_task(get_spec("cnn"), task_file, run_name="ext", base_dir=tmp_path, seeds=[0],
                       over=FAST, device="cpu", log=lambda _m: None)
    canonical = tmp_path / "results" / "runs" / "ext" / "canonical"
    official = canonical / f"{result_name('toy__task', 'ext_cnn_test_seed0')}.json"
    dedup = canonical / f"{result_name('toy__task', 'ext_cnn_test_dedup_seed0')}.json"
    assert {p.name for p in written} == {official.name, dedup.name}
    assert official.name == "toy__task__ext_cnn_test_seed0.json"
    rec = json.loads(official.read_text())
    ded = json.loads(dedup.read_text())
    assert rec["schema"] == "helix.canonical-result.v1"
    assert rec["split"] == "test" and ded["split"] == "test_dedup"
    assert rec["workflow"] == "ext_baseline" and rec["task"] == "toy__task"
    for key in ("accuracy", "mcc", "macro_f1", "auroc"):
        assert key in rec["metrics"] and key in ded["metrics"]
    assert len(rec["metrics"]) > 0
    prov = rec["provenance"]
    assert prov["validation"]["val_source"] == "carved_from_train"
    assert prov["selection"]["selected"] == {"lr": 1e-3, "dropout": 0.1}
    # Planted duplicates: the dedup split drops exactly the copied test rows.
    dp = ded["provenance"]
    assert dp["n_eval_before"] == 20 and dp["n_dropped_train_duplicates"] == N_DUP
    assert dp["n_eval_after"] == 20 - N_DUP
    pred_dir = tmp_path / "results" / "runs" / "ext" / "predictions"
    n_rows = {f.name: len(f.read_text().splitlines()) for f in pred_dir.iterdir()}
    assert sorted(n_rows.values()) == [20 - N_DUP, 20]


def test_skip_existing_uses_marker(tmp_path, task_file):
    kwargs = {"run_name": "ext", "base_dir": tmp_path, "seeds": [0], "over": FAST, "device": "cpu",
              "log": lambda _m: None}
    assert len(run_task(get_spec("cnn"), task_file, **kwargs)) == 2
    assert run_task(get_spec("cnn"), task_file, skip_existing=True, **kwargs) == []


def test_task_without_function_label_is_skipped(tmp_path, capsys):
    path = tmp_path / "beacon__secondary_structure.jsonl"
    write_jsonl(_records(labelled=False), str(path))
    with pytest.raises(TaskSkippedError):
        load_task(path)
    code = baselines_main(["--model", "cnn", "--data", str(path), "--run-name", "skip",
                           "--base-dir", str(tmp_path), "--device", "cpu"])
    assert code == 0
    assert capsys.readouterr().out.startswith("SKIP")
    assert not (tmp_path / "results" / "runs" / "skip" / "canonical").exists()


def test_validation_is_carved_when_missing_and_official_otherwise(tmp_path):
    no_val = tmp_path / "a.jsonl"
    write_jsonl(_records(), str(no_val))
    task = load_task(no_val, split_seed=1)
    assert task.split_info["val_source"] == "carved_from_train"
    assert task.split_info["carve_seed"] == 1
    assert len(task.train) + len(task.val) == 80 == len(task.official_train)
    assert 4 <= len(task.val) <= 12  # about 10% of 80
    assert not {r.record_id for r in task.train} & {r.record_id for r in task.val}
    again = load_task(no_val, split_seed=1)
    assert [r.record_id for r in again.val] == [r.record_id for r in task.val]
    other = load_task(no_val, split_seed=2)
    assert [r.record_id for r in other.val] != [r.record_id for r in task.val]

    with_val = tmp_path / "b.jsonl"
    write_jsonl(_records(with_val=True), str(with_val))
    official = load_task(with_val)
    assert official.split_info["val_source"] == "official"
    assert len(official.val) == 16 and len(official.train) == 80


def test_carve_never_splits_a_duplicate_sequence_group():
    recs = _records()[:80]
    for i in range(10):  # ten copies of one sequence
        recs[i].sequence = recs[0].sequence
    train, val, info = carve_validation(recs, 0.1, seed=0)
    assert info["carve_grouping"] == "exact_sequence"
    assert not {r.sequence for r in train} & {r.sequence for r in val}


def test_from_pretrained_checked_refuses_untrained_weights():
    """Only the unused pooler may be missing; any other missing weight stops the load."""
    from helix.baselines.hf import from_pretrained_checked

    class Fake:
        missing: list[str] = []

        @classmethod
        def from_pretrained(cls, name, output_loading_info=False, **kwargs):
            assert output_loading_info
            return cls(), {"missing_keys": list(cls.missing), "unexpected_keys": ["lm_head.bias"]}

    Fake.missing = ["pooler.dense.weight", "bert.pooler.dense.bias"]
    assert isinstance(from_pretrained_checked(Fake, "x", "fake"), Fake)
    Fake.missing = ["backbone.layers.3.norm.weight"]
    with pytest.raises(RuntimeError, match="random init"):
        from_pretrained_checked(Fake, "x", "fake")


def _helix_checkpoint(tmp_path, tiny_config, run="tiny-run"):
    """A HELIX checkpoint in the layout helix_ckpt.find_checkpoint looks for: <root>/<run>/best.pt."""
    import torch

    from helix.build import build_model

    tiny_config.model.backbone.ssm_backend = "portable"
    model = build_model(tiny_config, initialize_motifs=False)
    path = tmp_path / "ckpts" / run / "best.pt"
    path.parent.mkdir(parents=True)
    torch.save({"config": tiny_config.to_dict(), "model": model.state_dict(), "train_state": {"step": 7},
                "helix_version": "test"}, path)
    return path, model


def test_helix_checkpoint_is_fine_tuned_with_the_baseline_protocol(tmp_path, task_file, tiny_config, monkeypatch):
    """A HELIX checkpoint loads strictly, runs through the same runner and records its sha256."""
    from dataclasses import replace

    from helix.baselines.helix_ckpt import sha256_file

    path, _ = _helix_checkpoint(tmp_path, tiny_config)
    monkeypatch.setenv("HELIX_CHECKPOINTS", str(tmp_path / "ckpts"))
    spec = replace(get_spec("helix_t4"), extra={"checkpoint_run": "tiny-run", "checkpoint_tag": "best"})
    run_task(spec, task_file, run_name="ext_h", base_dir=tmp_path, seeds=[0], over=FAST, device="cpu",
             log=lambda _m: None)
    rec = json.loads((tmp_path / "results" / "runs" / "ext_h" / "canonical"
                      / "toy__task__ext_helix_t4_full_test_seed0.json").read_text())
    assert rec["provenance"]["checkpoint_sha256"] == sha256_file(path)
    assert rec["provenance"]["checkpoint_tag"] == "best"
    info = rec["resolved_config"]["ext_baseline"]["helix_checkpoint"]
    assert info["step"] == 7 and info["alphabet"] == "DNA" and info["run"] == "tiny-run"


def test_helix_checkpoint_load_is_strict_and_rna_reads_u(tmp_path, tiny_config, monkeypatch):
    import torch

    from helix.baselines.helix_ckpt import HelixCollator, load_helix
    from helix.data.encoding import encode_sequence
    from helix.vocab import CLS_ID, PAD_ID, SEP_ID

    path, _ = _helix_checkpoint(tmp_path, tiny_config)
    monkeypatch.setenv("HELIX_CHECKPOINTS", str(tmp_path / "ckpts"))
    task = load_task(_write_rna_task(tmp_path))
    spec = get_spec("helix_t4")
    from dataclasses import replace

    spec = replace(spec, extra={"checkpoint_run": "tiny-run"})
    loaded, collate = load_helix(spec, task)
    assert collate.alphabet == "RNA" and loaded.encoder.modality == 1
    batch = HelixCollator(10, "RNA", 8)(["acgt", "ACGTACGTACGTAC"])
    ids = batch["input_ids"]
    assert ids.shape == (2, 16)  # 10 bases + CLS/SEP, padded to a multiple of 8
    assert ids[0, 0] == CLS_ID and ids[0, 5] == SEP_ID and ids[0, 6] == PAD_ID
    assert ids[0, 1:5].tolist() == encode_sequence("ACGU").tolist()  # T read as U for RNA
    assert batch["attention_mask"][0].sum() == 6
    hidden = loaded.encoder(**batch)
    assert hidden.shape[:2] == ids.shape and torch.isfinite(hidden).all()
    # A missing weight stops the load instead of leaving it at random init.
    payload = torch.load(path, weights_only=False)
    payload["model"].pop(next(iter(payload["model"])))
    torch.save(payload, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_helix(spec, task)


def _write_rna_task(tmp_path):
    rows = [SequenceRecord(sequence=("ACGT" * 5) if i % 2 else ("TTGCA" * 4), modality="RNA",
                           function_label=str(i % 2), record_id=f"r{i}",
                           meta={"source_split": "train" if i < 30 else "test"}) for i in range(40)]
    path = tmp_path / "toy__rna.jsonl"
    write_jsonl(rows, str(path))
    return path


def test_fit_keeps_the_best_finite_check_when_training_diverges():
    """fp16-style divergence (all outputs non-finite after a while) stops the fit instead of crashing;
    the best check with a finite validation metric is kept, a non-finite check is never selected."""
    import torch
    import torch.nn as nn

    from helix.baselines.train import MAX_BAD_LOSSES, FitConfig, fit

    class Breaks(nn.Module):
        def __init__(self, after: int):
            super().__init__()
            self.lin = nn.Linear(4, 2)
            self.calls, self.after = 0, after

        def forward(self, x):
            if self.training:
                self.calls += 1
            out = self.lin(x)
            return out * float("nan") if self.calls > self.after else out

    def collate(seqs):
        return {"x": torch.tensor([[s.count(c) / max(1, len(s)) for c in "ACGT"] for s in seqs])}

    rng = np.random.default_rng(0)
    seqs = ["".join(rng.choice(list("ACGT"), 20)) for _ in range(40)]
    y = np.array([i % 2 for i in range(40)])
    model = Breaks(after=8)  # 2 micro-batches per step: finite through step 4, then NaN
    cfg = FitConfig(max_steps=200, batch_size=4, grad_accum=2, eval_every=2, patience=1000, amp=False)
    result = fit(model, collate, seqs, y, seqs[:10], y[:10], cfg, torch.device("cpu"), log=lambda _m: None)
    assert result.diverged_at is not None and result.stopped_early
    assert result.best_step in (2, 4)
    assert result.steps_run == result.diverged_at < 4 + MAX_BAD_LOSSES
    assert any(h.get("nonfinite_val") for h in result.history)
    assert any(h.get("diverged") for h in result.history)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_lr_override_gets_its_own_condition_and_marker(tmp_path, task_file, tiny_config, monkeypatch):
    """Points of an lr grid never overwrite or skip each other; the recipe lr keeps the plain name."""
    from dataclasses import replace

    from helix.baselines.runner import condition_name, lr_suffix

    spec = get_spec("helix_t4")
    assert lr_suffix(spec, None) == "" and lr_suffix(spec, spec.lr_full) == ""
    assert condition_name(spec, "full", 3e-4) == "helix_t4_full_lr0.0003"
    assert condition_name(get_spec("cnn"), "full", 3e-4) == "cnn"
    _helix_checkpoint(tmp_path, tiny_config)
    monkeypatch.setenv("HELIX_CHECKPOINTS", str(tmp_path / "ckpts"))
    spec = replace(spec, extra={"checkpoint_run": "tiny-run"})
    for lr in (None, 1e-3):
        over = replace(FAST, lr=lr)
        written = run_task(spec, task_file, run_name="ext_h", base_dir=tmp_path, seeds=[0], over=over,
                           device="cpu", skip_existing=True, log=lambda _m: None)
        assert written, f"lr={lr} was skipped"
    names = {p.name for p in (tmp_path / "results" / "runs" / "ext_h" / "canonical").glob("*_test_seed0.json")}
    assert names == {"toy__task__ext_helix_t4_full_test_seed0.json", "toy__task__ext_helix_t4_full_lr0.001_test_seed0.json"}
