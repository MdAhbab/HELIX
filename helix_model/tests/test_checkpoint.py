"""Checkpoint round-trip, atomic write, and exact-resume determinism (CPU)."""

from __future__ import annotations

import hashlib

import pytest
import torch

from helix.model import HelixModel
from helix.train.checkpoint import Checkpointable, CheckpointManager, TrainState
from helix.train.trainer import Trainer
from helix.utils import seed_everything


def _hash(model):
    h = hashlib.sha256()
    for _, p in sorted(model.state_dict().items()):
        h.update(p.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


def test_checkpoint_roundtrip(tmp_path, model):
    mgr = CheckpointManager(tmp_path, keep_last_n=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    state = TrainState(step=5, tokens_seen=100)
    mgr.save(
        Checkpointable(model=model, optimizer=opt),
        state,
        {"profile": "tiny"},
        periodic=True,
        manifest_hashes={"data_jsonl": "abc"},
    )
    assert mgr.exists("latest") and (tmp_path / "step_5.pt").exists()

    model2 = HelixModel(model.config)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    restored = mgr.load_for_resume(Checkpointable(model=model2, optimizer=opt2), "latest")
    assert restored.step == 5 and restored.tokens_seen == 100
    assert _hash(model) == _hash(model2)


def _run(tiny_config, datasets, base_dir, run_name, resume=False, until=None):
    from helix.model import HelixModel

    tr, va, _ = datasets
    cfg = tiny_config
    cfg.train.max_steps = 12
    cfg.train.eval_every = 10_000
    cfg.train.ckpt_every = 12
    cfg.train.log_every = 10_000
    cfg.run.run_name = run_name
    seed_everything(1337)
    m = HelixModel(cfg.model)
    t = Trainer(cfg, m, tr, va, base_dir=base_dir)
    t.fit(resume=resume, until_step=until)
    return m


def test_checkpoint_requires_manifest_hash(tmp_path, model):
    mgr = CheckpointManager(tmp_path)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    state = TrainState(step=1)
    with pytest.raises(ValueError, match="provenance"):
        mgr.save(Checkpointable(model=model, optimizer=opt), state, {"profile": "tiny"})
    with pytest.raises(ValueError, match="provenance"):
        mgr.save(
            Checkpointable(model=model, optimizer=opt),
            state,
            {"profile": "tiny"},
            manifest_hashes={},
        )


def test_exact_resume_bitwise(tmp_path, tiny_config, datasets):
    tiny_config.model.heads.n_domains = max(2, datasets[0].num_domains)
    a = _run(tiny_config, datasets, tmp_path, "runA")
    _run(tiny_config, datasets, tmp_path, "runR", until=6)
    c = _run(tiny_config, datasets, tmp_path, "runR", resume=True)
    assert _hash(a) == _hash(c)


def _trainer(tiny_config, datasets, base_dir, run_name, *, manifest_hashes=None):
    from helix.model import HelixModel

    tr, va, _ = datasets
    cfg = tiny_config
    cfg.train.max_steps = 8
    cfg.train.eval_every = 3
    cfg.train.ckpt_every = 8
    cfg.train.log_every = 2
    cfg.run.run_name = run_name
    seed_everything(1337)
    return Trainer(
        cfg, HelixModel(cfg.model), tr, va, base_dir=base_dir, manifest_hashes=manifest_hashes
    )


def test_resume_after_validation_log_is_exact(tmp_path, tiny_config, datasets):
    """Resuming after a validation row was logged must not break the CSV logger."""
    import csv

    tiny_config.model.heads.n_domains = max(2, datasets[0].num_domains)
    full = _trainer(tiny_config, datasets, tmp_path, "full")
    full.fit()
    interrupted = _trainer(tiny_config, datasets, tmp_path, "cut")
    interrupted.fit(until_step=5)  # a validation row exists at step 2
    resumed = _trainer(tiny_config, datasets, tmp_path, "cut")
    state = resumed.fit(resume=True)
    assert state.step == 8
    assert _hash(full.model) == _hash(resumed.model)
    assert state.best_metric == full.train_state.best_metric
    with (tmp_path / "results" / "runs" / "cut" / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {row["phase"] for row in rows} == {"train", "val"}


def test_resume_rejects_changed_data_and_missing_or_existing_runs(
    tmp_path, tiny_config, datasets
):
    tiny_config.model.heads.n_domains = max(2, datasets[0].num_domains)
    first = _trainer(
        tiny_config, datasets, tmp_path, "prov", manifest_hashes={"data_jsonl": "a"}
    )
    first.fit(until_step=2)
    changed = _trainer(
        tiny_config, datasets, tmp_path, "prov", manifest_hashes={"data_jsonl": "b"}
    )
    with pytest.raises(ValueError, match="Resume data provenance mismatch"):
        changed.fit(resume=True)
    fresh_again = _trainer(
        tiny_config, datasets, tmp_path, "prov", manifest_hashes={"data_jsonl": "a"}
    )
    with pytest.raises(FileExistsError, match="already has checkpoints"):
        fresh_again.fit()
    missing = _trainer(tiny_config, datasets, tmp_path, "never-started")
    with pytest.raises(FileNotFoundError, match="no 'latest' checkpoint"):
        missing.fit(resume=True)


def test_logged_throughput_counts_every_step_in_the_window(
    tmp_path, tiny_config, datasets, monkeypatch
):
    import json
    import types

    import helix.train.trainer as trainer_module

    clock = iter(float(10 * tick) for tick in range(1000))
    monkeypatch.setattr(trainer_module, "time", types.SimpleNamespace(time=lambda: next(clock)))
    tiny_config.model.heads.n_domains = max(2, datasets[0].num_domains)
    trainer = _trainer(tiny_config, datasets, tmp_path, "throughput")
    trainer.config.train.max_steps = 5
    trainer.config.train.log_every = 4
    trainer.config.train.eval_every = 10_000
    trainer.curriculum.total_steps = trainer.total_steps = 5
    state = trainer.fit()
    rows = [
        json.loads(line)
        for line in (tmp_path / "results" / "runs" / "throughput" / "metrics.jsonl").open()
    ]
    first, second = (row for row in rows if row["phase"] == "train")
    assert first["step"] == 0 and second["step"] == 4
    # Each fake-clock window is 10 s; the second window spans steps 1..4.
    assert second["tokens_per_s"] * 10 == pytest.approx(state.tokens_seen - first["tokens"])


def test_periodic_validation_uses_a_fixed_spread_subset(tmp_path, tiny_config, datasets):
    tiny_config.model.heads.n_domains = max(2, datasets[0].num_domains)
    trainer = _trainer(tiny_config, datasets, tmp_path, "valsubset")
    val = trainer.val_dataset
    seen: list[int] = []
    original = type(val).__getitem__

    class Spy(type(val)):
        def __getitem__(self, index):
            seen.append(index)
            return original(self, index)

    val.__class__ = Spy
    trainer.config.eval.batch_size = 1
    assert len(val) >= 3
    metrics = trainer.evaluate(max_batches=2)
    assert "loss" in metrics
    assert seen == [0, len(val) - 1]  # evenly spaced, not the first rows
    seen.clear()
    trainer.evaluate()
    assert seen == list(range(len(val)))
