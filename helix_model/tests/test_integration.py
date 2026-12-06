"""Integration: a short training run reduces loss; continual + overfit sanity."""

from __future__ import annotations

import pytest
import torch

from helix.losses.composite import compute_composite_loss
from helix.losses.mlm import mlm_accuracy


def test_overfit_single_batch(model, batch, tiny_config):
    """The model can memorise one batch -> MLM loss drops substantially."""
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    first = last = None
    for step in range(30):
        out = model(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
        _, z_pos = model.embed_sequence(batch["pos_input_ids"], batch["pos_attention_mask"], batch["pos_modality"], batch["pos_strand"])
        lo = compute_composite_loss(out, batch, tiny_config.loss,
                                    target_compression=tiny_config.model.tokenizer.target_compression, z_pos=z_pos)
        opt.zero_grad()
        lo.total.backward()
        opt.step()
        if step == 0:
            first = lo.terms["mlm"]
        last = lo.terms["mlm"]
    assert last < first * 0.8  # meaningful reduction
    assert mlm_accuracy(out.mlm_logits, batch["labels"]) > 0.2


def test_trainer_runs_and_evaluates(tiny_config, datasets, tmp_path):
    from helix.train.trainer import Trainer

    tr, va, _ = datasets
    tiny_config.model.heads.n_domains = max(2, tr.num_domains)
    tiny_config.train.max_steps = 8
    tiny_config.train.eval_every = 4
    tiny_config.train.ckpt_every = 8
    tiny_config.train.log_every = 4
    from helix.model import HelixModel

    model = HelixModel(tiny_config.model)
    trainer = Trainer(tiny_config, model, tr, va, base_dir=tmp_path)
    state = trainer.fit()
    assert state.step == 8
    metrics = trainer.evaluate()
    assert "loss" in metrics or metrics == {}


def test_continual_stream_no_forgetting(tiny_config, datasets):

    from helix.data import SyntheticSpec, build_datasets, generate_synthetic_records
    from helix.model import HelixModel
    from helix.peft import ContinualLearner, TaskSpec

    k = tiny_config.model.heads.motif_presence_dim
    tiny_config.model.heads.n_domains = max(2, datasets[0].num_domains)
    model = HelixModel(tiny_config.model)
    learner = ContinualLearner(model, tiny_config.peft, tiny_config.data, device="cpu", seed=0)
    tasks = []
    for t in range(2):
        recs = generate_synthetic_records(SyntheticSpec(n_records=48, n_motif_types=k, n_species=2, n_functions=3, seed=200 + t))
        tr, _, te = build_datasets(recs, tiny_config.data, seed=t, emit_positive=False, n_motif_types=k)
        tasks.append(TaskSpec(f"task{t}", tr, te if len(te) else tr, n_classes=3, domain=f"d{t}"))
    res = learner.run(tasks, steps=20, batch_size=8)
    # Frozen per-task experts retain earlier tasks. That is not evidence for EWC or replay.
    assert res.metrics["forgetting"] <= 1e-6
    assert res.metrics["ewc_active"] == 0.0
    assert res.metrics["replay_active"] == 0.0
    assert res.task_matrix.shape == (2, 2)


def _continual_tasks(tiny_config, n_records=24):
    from helix.data import SyntheticSpec, build_datasets, generate_synthetic_records
    from helix.peft import TaskSpec

    k = tiny_config.model.heads.motif_presence_dim
    tasks = []
    for task_index in range(2):
        records = generate_synthetic_records(
            SyntheticSpec(
                n_records=n_records,
                n_motif_types=k,
                n_species=2,
                n_functions=3,
                seed=500 + task_index,
            )
        )
        train, _, test = build_datasets(
            records,
            tiny_config.data,
            seed=task_index,
            emit_positive=False,
            n_motif_types=k,
        )
        tasks.append(
            TaskSpec(
                f"mode{task_index}",
                train,
                test if len(test) else train,
                n_classes=3,
                domain=f"domain{task_index}",
            )
        )
    return tasks


def test_shared_continual_mode_uses_ewc_and_replay(
    tiny_config, datasets, tmp_path
):
    from helix.model import HelixModel
    from helix.peft import ContinualLearner, adapter_named_parameters

    tiny_config.peft.mode = "shared"
    tiny_config.peft.orthogonality_lambda = 0.0
    tiny_config.peft.ewc_lambda = 1.0
    tiny_config.peft.ewc_fisher_batches = 1
    tiny_config.peft.replay_buffer_size = 32
    tiny_config.peft.replay_batch = 2
    model = HelixModel(tiny_config.model)
    learner = ContinualLearner(model, tiny_config.peft, tiny_config.data, seed=0)
    checkpoint = tmp_path / "shared_continual.pt"
    result = learner.run(
        _continual_tasks(tiny_config),
        steps=3,
        batch_size=4,
        checkpoint_path=checkpoint,
    )
    assert result.task_matrix.shape == (2, 2)
    assert result.metrics["ewc_active"] == 1.0
    assert result.metrics["replay_active"] == 1.0
    assert len(learner.ewc) == 2
    assert len(learner.buffer) > 0
    assert learner.registry.adapter_for_domain("domain0") == "shared"
    shared_keys = set(adapter_named_parameters(learner.model, "shared"))
    assert shared_keys
    assert all(set(snapshot) == shared_keys for snapshot in learner.ewc.snapshots)
    penalty = learner.ewc.penalty(adapter_named_parameters(learner.model, "shared"))
    assert float(penalty.detach()) > 0.0
    assert learner.buffer.items
    assert all(item.meta["continual_label_id"] >= 0 for item in learner.buffer.items)
    assert {item.meta["continual_task"] for item in learner.buffer.items} <= set(learner.tasks)

    restored = ContinualLearner(
        HelixModel(tiny_config.model), tiny_config.peft, tiny_config.data, seed=99
    )
    restored.load_checkpoint(checkpoint)
    assert restored.tasks == learner.tasks
    assert len(restored.ewc) == 2
    assert restored.buffer.n_seen == learner.buffer.n_seen
    assert len(restored.buffer) == len(learner.buffer)
    assert restored.registry.adapter_for_domain("domain1") == "shared"


def test_routed_continual_mode_reports_router_metrics(
    tiny_config, datasets, tmp_path
):
    from helix.model import HelixModel
    from helix.peft import ContinualLearner

    tiny_config.peft.mode = "routed"
    tiny_config.peft.router = "learned"
    tiny_config.peft.ewc_lambda = 0.0
    tiny_config.peft.replay_buffer_size = 0
    tiny_config.peft.replay_batch = 0
    model = HelixModel(tiny_config.model)
    learner = ContinualLearner(model, tiny_config.peft, tiny_config.data, seed=0)
    checkpoint = tmp_path / "routed_continual.pt"
    result = learner.run(
        _continual_tasks(tiny_config),
        steps=3,
        batch_size=4,
        checkpoint_path=checkpoint,
    )
    assert 0.0 <= result.metrics["router_accuracy"] <= 1.0
    assert 0.0 <= result.metrics["routed_task_accuracy"] <= 1.0
    assert 0.0 <= result.metrics["mixture_accuracy"] <= 1.0
    assert result.metrics["router_train_loss"] >= 0.0
    assert result.metrics["ewc_active"] == 0.0
    assert result.metrics["replay_active"] == 0.0

    restored = ContinualLearner(
        HelixModel(tiny_config.model), tiny_config.peft, tiny_config.data, seed=99
    )
    payload = restored.load_checkpoint(checkpoint)
    assert restored.router is not None
    assert restored.router.adapter_names == ["mode0", "mode1"]
    assert restored.registry.adapter_for_domain("domain0") == "mode0"
    assert payload["router"] is not None
    assert payload["replay"]["n_seen"] == 0


@pytest.mark.parametrize("mode", ["isolated", "shared", "shared_plain", "routed"])
def test_continual_cli_runs_every_mode_with_matrix_condition(tmp_path, mode):
    import json

    from helix.cli import main

    main([
        "--base-dir", str(tmp_path), "continual", "--synthetic", "--config", "tiny",
        "--tasks", "2", "--steps", "2", "--mode", mode,
    ])
    result_path = (
        tmp_path / "results" / "runs" / f"synthetic-continual-{mode}" / "canonical"
        / f"synthetic__continual_{mode}_seed1337.json"
    )
    result = json.loads(result_path.read_text())
    assert result["condition"] == f"peft_{mode}"
    assert result["resolved_config"]["peft"]["mode"] == mode.removesuffix("_plain")
    regularized = mode == "shared"
    assert result["metrics"]["ewc_active"] == float(regularized)
    assert result["metrics"]["replay_active"] == float(regularized)


def test_classifier_head_batches_are_shuffled(tiny_config, monkeypatch):
    import helix.eval.supervised as supervised
    from helix.data import build_datasets
    from helix.data.collate import Collator
    from helix.data.schema import SequenceRecord
    from helix.model import HelixModel

    records = [
        SequenceRecord(
            sequence="ACGT" * 10,
            function_label="a" if index < 8 else "b",
            record_id=f"r{index}",
            meta={"source_split": "train"},
        )
        for index in range(16)
    ]
    train, _, _ = build_datasets(records, tiny_config.data, seed=0, apply_masking=False)
    seen: list[int] = []

    class SpyCollator(Collator):
        def __call__(self, batch):
            out = super().__call__(batch)
            seen.extend(out["function"].tolist())
            return out

    monkeypatch.setattr(supervised, "Collator", SpyCollator)
    model = HelixModel(tiny_config.model)
    head = torch.nn.Linear(tiny_config.model.backbone.hidden_size, 2)
    supervised.train_classifier_head(
        model, train, head, list(head.parameters()), tiny_config.data,
        torch.device("cpu"), steps=2, batch_size=4, seed=0,
    )
    # File order is eight "a" rows then eight "b" rows; two batches must mix them.
    assert len(seen) == 8 and set(seen) == {0, 1}


def test_train_refuses_to_fall_back_to_cpu_for_a_cuda_profile(tmp_path, monkeypatch):
    from helix.cli import main

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="cannot see a CUDA GPU"):
        main(["--base-dir", str(tmp_path), "train", "--config", "research_16gb", "--synthetic"])
