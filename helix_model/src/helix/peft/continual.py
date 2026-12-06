"""Sequential-task continual learner.

Learns a stream of classification tasks on a frozen HELIX backbone. It supports
isolated per-task experts, one shared sequential adapter, and routed experts.
Shared mode is regularised by:

* **diagonal-Fisher EWC** anchoring the new expert toward prior importance,
* **supervised experience replay** through prior task heads.

Isolated and routed expert modes can use O-LoRA orthogonality between experts.

After every task it evaluates all seen tasks to fill the task-performance matrix
``R``. Routed mode also trains and evaluates the unknown-domain gate.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.config.schema import DataConfig, PeftConfig
from helix.data.collate import Collator
from helix.data.dataset import HelixDataset
from helix.data.pipeline import build_dataloader
from helix.data.schema import SequenceRecord
from helix.model.helix import HelixModel
from helix.peft.ewc import FisherEWC, compute_diagonal_fisher
from helix.peft.lora import (
    adapter_named_parameters,
    add_adapter,
    freeze_base_model,
    inject_lora,
    lora_parameters,
    set_active_adapter,
    trainable_parameter_fraction,
)
from helix.peft.metrics import continual_metrics
from helix.peft.orthogonality import orthogonality_loss
from helix.peft.registry import (
    AdapterRegistry,
    load_continual,
    restore_adapter_state,
    save_continual,
)
from helix.peft.replay import ReservoirBuffer
from helix.peft.router import LearnedRouter, mixture_class_logits
from helix.utils.env import inference_autocast


@dataclass
class TaskSpec:
    name: str
    train: HelixDataset
    test: HelixDataset
    n_classes: int
    domain: str | None = None


@dataclass
class ContinualResult:
    task_matrix: np.ndarray
    metrics: dict
    pre_acc: list = field(default_factory=list)
    trainable_fraction: float = 0.0


class ContinualLearner:
    def __init__(
        self,
        model: HelixModel,
        peft_config: PeftConfig,
        data_config: DataConfig,
        device: torch.device | str = "cpu",
        seed: int = 0,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.config = peft_config
        if peft_config.mode not in {"isolated", "shared", "routed"}:
            raise ValueError("Continual mode must be isolated, shared, or routed")
        if peft_config.mode != "routed" and peft_config.router == "learned":
            raise ValueError("Learned routing is only active in routed mode")
        if peft_config.mode == "shared" and peft_config.orthogonality_lambda > 0:
            raise ValueError("Adapter orthogonality is only active in expert modes")
        if peft_config.mode != "shared" and (
            peft_config.ewc_lambda > 0
            or peft_config.replay_buffer_size > 0
            or peft_config.replay_batch > 0
        ):
            raise ValueError("EWC and replay are only active in shared mode")
        if (peft_config.replay_buffer_size > 0) != (peft_config.replay_batch > 0):
            raise ValueError("Replay buffer size and batch must be enabled together")
        self.data_config = data_config
        self.hidden = model.config.backbone.hidden_size
        self.collator = Collator(data_config.pad_to_multiple)

        self.wrapped = inject_lora(self.model, peft_config.target_modules)
        freeze_base_model(self.model)

        self.heads: dict[str, nn.Linear] = {}
        self.ewc = FisherEWC()
        self.buffer = ReservoirBuffer(peft_config.replay_buffer_size, seed)
        self.registry = AdapterRegistry()
        self.router: LearnedRouter | None = None
        self.router_train_loss: float | None = None
        self.tasks: list[str] = []
        self.pre_acc: list[float] = []
        self.baselines: list[float] = []
        self._R_rows: list[list[float]] = []
        self._task_tests: dict[str, HelixDataset] = {}
        self._seed = seed

    # ---- helpers ----------------------------------------------------------------
    def _to_device(self, batch: dict) -> dict:
        return {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    def _pooled(self, batch: dict) -> torch.Tensor:
        pooled, _ = self.model.embed_sequence(
            batch["input_ids"], batch["attention_mask"],
            batch.get("modality"), batch.get("strand"),
        )
        return pooled

    def _records_to_batch(self, records: list[SequenceRecord]) -> dict:
        ds = HelixDataset(
            records, self.data_config, training=False, seed=self._seed, apply_masking=False
        )
        return self._to_device(self.collator([ds[i] for i in range(len(ds))]))

    @torch.no_grad()
    def evaluate(self, task: str, dataset: HelixDataset) -> float:
        if task not in self.heads or len(dataset) == 0:
            return 0.0
        self.model.eval()
        set_active_adapter(self.model, self._adapter_name(task))
        head = self.heads[task]
        bs = max(1, self.config.replay_batch * 2)
        correct = total = 0
        for start in range(0, len(dataset), bs):
            batch = self._to_device(
                self.collator([dataset[i] for i in range(start, min(start + bs, len(dataset)))])
            )
            with inference_autocast(self.model, self.device):  # training dtype on CUDA
                logits = head(self._pooled(batch))
            pred = logits.argmax(dim=-1)
            correct += int((pred == batch["function"]).sum())
            total += int(batch["function"].numel())
        self.model.train()
        return correct / max(1, total)

    def _adapter_name(self, task: str) -> str:
        return "shared" if self.config.mode == "shared" else task

    # ---- learn one task ---------------------------------------------------------
    def learn_task(
        self, spec: TaskSpec, steps: int = 100, lr: float = 1e-3, batch_size: int = 8
    ) -> None:
        name = spec.name
        if name in self.tasks:
            raise ValueError(f"Continual task already learned: {name}")
        priors = list(self.tasks)
        adapter_name = self._adapter_name(name)
        if self.config.mode != "shared" or not self.tasks:
            add_adapter(
                self.model,
                adapter_name,
                self.config.lora_rank,
                self.config.lora_alpha,
                self.config.lora_dropout,
            )
        self.heads[name] = nn.Linear(self.hidden, spec.n_classes).to(self.device)
        set_active_adapter(self.model, adapter_name)
        self.registry.register(name, spec.domain, adapter_name)

        # Forward-transfer probe: accuracy before training this task's expert.
        self.pre_acc.append(self.evaluate(name, spec.test))
        self.baselines.append(1.0 / spec.n_classes)

        params = list(lora_parameters(self.model, adapter_name)) + list(
            self.heads[name].parameters()
        )
        opt = torch.optim.AdamW(params, lr=lr)
        loader = build_dataloader(
            spec.train, self.data_config, batch_size=batch_size, shuffle=True, seed=self._seed
        )
        it = iter(loader)
        self.model.train()

        for _ in range(steps):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            batch = self._to_device(batch)
            set_active_adapter(self.model, adapter_name)
            logits = self.heads[name](self._pooled(batch))
            loss = F.cross_entropy(logits, batch["function"].clamp_min(0))

            if (
                self.config.mode != "shared"
                and priors
                and self.config.orthogonality_lambda > 0
            ):
                loss = loss + self.config.orthogonality_lambda * orthogonality_loss(
                    self.model, adapter_name, [self._adapter_name(p) for p in priors]
                )
            if (
                self.config.mode == "shared"
                and self.config.ewc_lambda > 0
                and len(self.ewc) > 0
            ):
                loss = loss + self.config.ewc_lambda * self.ewc.penalty(
                    adapter_named_parameters(self.model, adapter_name)
                ).to(self.device)
            if (
                self.config.mode == "shared"
                and len(self.buffer) > 0
                and self.config.replay_batch > 0
            ):
                loss = loss + 0.5 * self._shared_replay_loss()

            opt.zero_grad()
            loss.backward()
            opt.step()

        self._consolidate(spec, batch_size)
        self.tasks.append(name)
        self._append_R_row()

    def _shared_replay_loss(self) -> torch.Tensor:
        """Supervised rehearsal for the shared adapter using prior task heads."""
        records = self.buffer.sample(min(self.config.replay_batch, len(self.buffer)))
        if not records:
            return torch.zeros((), device=self.device)
        losses = []
        for task in sorted({str(r.meta["continual_task"]) for r in records}):
            selected = [
                r
                for r in records
                if str(r.meta["continual_task"]) == task
                and int(r.meta.get("continual_label_id", -1)) >= 0
            ]
            if task not in self.heads or not selected:
                continue
            batch = self._records_to_batch(selected)
            targets = torch.tensor(
                [int(r.meta["continual_label_id"]) for r in selected],
                dtype=torch.long,
                device=self.device,
            )
            set_active_adapter(self.model, "shared")
            losses.append(F.cross_entropy(self.heads[task](self._pooled(batch)), targets))
        return torch.stack(losses).mean() if losses else torch.zeros((), device=self.device)

    def _consolidate(self, spec: TaskSpec, batch_size: int) -> None:
        """After a task: register a Fisher snapshot and add examples to the replay buffer."""
        adapter_name = self._adapter_name(spec.name)
        if self.config.mode == "shared" and self.config.ewc_lambda > 0:
            named = adapter_named_parameters(self.model, adapter_name)
            loader = build_dataloader(
                spec.train,
                self.data_config,
                batch_size=batch_size,
                shuffle=True,
                seed=self._seed,
            )
            iterator = iter(loader)

            def loss_fn() -> torch.Tensor:
                nonlocal iterator
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                batch = self._to_device(batch)
                set_active_adapter(self.model, adapter_name)
                logits = self.heads[spec.name](self._pooled(batch))
                return F.cross_entropy(logits, batch["function"].clamp_min(0))

            fisher = compute_diagonal_fisher(named, loss_fn, self.config.ewc_fisher_batches)
            self.ewc.register_task(named, fisher)
        if self.config.mode != "shared" or self.buffer.capacity <= 0:
            return

        # Buffer a sample of this task's raw records for future shared-adapter rehearsal.
        replay_records = []
        for record in spec.train.records:
            label_id = spec.train.function_vocab.get(record.function_label) - 1
            if label_id < 0:
                continue
            stored = copy.deepcopy(record)
            stored.meta["continual_task"] = spec.name
            stored.meta["continual_label_id"] = label_id
            replay_records.append(stored)
        self.buffer.add_many(replay_records)

    def _append_R_row(self) -> None:
        row = [self.evaluate(t, self._test_of(t)) for t in self.tasks]
        self._R_rows.append(row)

    def _test_of(self, task: str) -> HelixDataset:
        return self._task_tests[task]

    # ---- run the whole stream ---------------------------------------------------
    def run(
        self,
        tasks: list[TaskSpec],
        steps: int = 100,
        lr: float = 1e-3,
        batch_size: int = 8,
        *,
        checkpoint_path: str | Path | None = None,
    ) -> ContinualResult:
        self._task_tests.update({t.name: t.test for t in tasks})
        for spec in tasks:
            self.learn_task(spec, steps=steps, lr=lr, batch_size=batch_size)
        routed_metrics = {}
        if self.config.mode == "routed" and self.config.router == "learned":
            self._fit_router(tasks, steps=max(20, steps), lr=lr, batch_size=batch_size)
            routed_metrics = self._evaluate_router(tasks)
        R = self._dense_matrix()
        metrics = continual_metrics(R, self.pre_acc, self.baselines)
        metrics.update(routed_metrics)
        metrics["ewc_active"] = float(
            self.config.mode == "shared"
            and self.config.ewc_lambda > 0
            and len(self.ewc) > 0
        )
        metrics["replay_active"] = float(
            self.config.mode == "shared"
            and self.config.replay_batch > 0
            and len(self.buffer) > 0
        )
        result = ContinualResult(
            task_matrix=R,
            metrics=metrics,
            pre_acc=self.pre_acc,
            trainable_fraction=trainable_parameter_fraction(self.model),
        )
        if checkpoint_path is not None:
            self.save_checkpoint(checkpoint_path)
        return result

    def _fit_router(
        self,
        tasks: list[TaskSpec],
        *,
        steps: int,
        lr: float,
        batch_size: int,
    ) -> None:
        self.router = LearnedRouter(self.hidden, [task.name for task in tasks]).to(self.device)
        optimizer = torch.optim.AdamW(self.router.parameters(), lr=lr)
        loaders = [
            iter(
                build_dataloader(
                    task.train,
                    self.data_config,
                    batch_size=batch_size,
                    shuffle=True,
                    seed=self._seed + index,
                )
            )
            for index, task in enumerate(tasks)
        ]
        self.router.train()
        for step in range(steps):
            task_index = step % len(tasks)
            try:
                batch = next(loaders[task_index])
            except StopIteration:
                loaders[task_index] = iter(
                    build_dataloader(
                        tasks[task_index].train,
                        self.data_config,
                        batch_size=batch_size,
                        shuffle=True,
                        seed=self._seed + task_index + step,
                    )
                )
                batch = next(loaders[task_index])
            batch = self._to_device(batch)
            set_active_adapter(self.model, None)
            with torch.no_grad():
                pooled = self._pooled(batch)
            logits = self.router.gate(pooled)
            target = torch.full(
                (pooled.shape[0],), task_index, dtype=torch.long, device=self.device
            )
            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.router_train_loss = float(loss.detach())

    def _subset_sequence_batch(self, batch: dict, selector: torch.Tensor) -> dict:
        """Keep sequence tensors for the rows selected by a boolean mask."""
        subset = {}
        for key in ("input_ids", "attention_mask", "modality", "strand", "function"):
            value = batch.get(key)
            if isinstance(value, torch.Tensor) and value.shape[0] == selector.shape[0]:
                subset[key] = value[selector]
        return subset

    @torch.no_grad()
    def _evaluate_router(self, tasks: list[TaskSpec]) -> dict[str, float]:
        """Score the gate, the hard-routed expert, and the soft expert mixture.

        ``router_accuracy`` is whether the gate names the true task.
        ``routed_task_accuracy`` uses the argmax expert and that expert's head.
        ``mixture_accuracy`` mixes class logits with the gate weights. These are
        different predictions: a soft mixture can disagree with the argmax expert.
        """
        if self.router is None:
            return {}
        self.router.eval()
        names = list(self.router.adapter_names)
        uniform_classes = len({self.heads[name].out_features for name in names}) == 1
        route_correct = route_total = 0
        hard_correct = hard_total = 0
        mix_correct = mix_total = 0
        for task_index, task in enumerate(tasks):
            bs = max(8, self.config.replay_batch * 2)
            for start in range(0, len(task.test), bs):
                batch = self._to_device(
                    self.collator(
                        [
                            task.test[i]
                            for i in range(start, min(start + bs, len(task.test)))
                        ]
                    )
                )
                labels = batch["function"]
                set_active_adapter(self.model, None)
                base_pooled = self._pooled(batch)
                route_logits = self.router.gate(base_pooled)
                predicted = route_logits.argmax(dim=-1)
                route_correct += int((predicted == task_index).sum())
                route_total += int(base_pooled.shape[0])

                true_width = self.heads[task.name].out_features
                for expert_index, name in enumerate(names):
                    selected = predicted == expert_index
                    if not bool(selected.any()):
                        continue
                    set_active_adapter(self.model, name)
                    subset = self._subset_sequence_batch(batch, selected)
                    expert_logits = self.heads[name](self._pooled(subset))
                    hard_total += int(selected.sum())
                    if expert_logits.shape[-1] != true_width:
                        continue
                    hard_correct += int((expert_logits.argmax(dim=-1) == labels[selected]).sum())

                weights = torch.softmax(route_logits, dim=-1)
                if uniform_classes:
                    self.router.route(self.model, base_pooled)
                    mixed_pooled = self._pooled(batch)
                    head_logits = [self.heads[name](mixed_pooled) for name in names]
                    mixed = mixture_class_logits(weights, head_logits)
                    mix_correct += int((mixed.argmax(dim=-1) == labels).sum())
                    mix_total += int(labels.numel())
        set_active_adapter(self.model, None)
        metrics = {
            "router_accuracy": route_correct / max(1, route_total),
            "routed_task_accuracy": hard_correct / max(1, hard_total),
        }
        if mix_total:
            metrics["mixture_accuracy"] = mix_correct / mix_total
        if self.router_train_loss is not None:
            metrics["router_train_loss"] = self.router_train_loss
        return metrics

    def save_checkpoint(self, path: str | Path) -> None:
        """Atomically checkpoint all state needed to serve or continue the learner."""
        save_continual(
            path,
            self.model,
            self.heads,
            self.registry,
            self.ewc.state_dict()["snapshots"],
            router=self.router,
            replay_state=self.buffer.state_dict(),
            learner_state={
                "mode": self.config.mode,
                "tasks": list(self.tasks),
                "pre_acc": list(self.pre_acc),
                "baselines": list(self.baselines),
                "R_rows": [list(row) for row in self._R_rows],
                "seed": self._seed,
                "router_train_loss": self.router_train_loss,
            },
        )

    def load_checkpoint(self, path: str | Path) -> dict:
        """Restore adapters, heads, routing, Fisher snapshots, and replay state."""
        payload = load_continual(path, map_location="cpu")
        learner_state = payload.get("learner", {})
        saved_mode = learner_state.get("mode")
        if saved_mode is not None and saved_mode != self.config.mode:
            raise ValueError(
                f"Continual checkpoint mode is {saved_mode!r}, "
                f"but learner mode is {self.config.mode!r}"
            )

        restore_adapter_state(self.model, payload)
        registry_state = payload.get(
            "registry",
            {
                "task_order": payload.get("task_order", []),
                "domain_to_adapter": payload.get("domain_to_adapter", {}),
            },
        )
        self.registry.load_state_dict(registry_state)

        self.heads = {}
        output_dims = payload.get("head_output_dims", {})
        for name, state in payload.get("heads", {}).items():
            n_classes = int(output_dims.get(name, state["weight"].shape[0]))
            head = nn.Linear(self.hidden, n_classes).to(self.device)
            head.load_state_dict(state)
            self.heads[name] = head

        self.ewc.load_state_dict(
            {"snapshots": payload.get("fisher_snapshots", [])}
        )
        if payload.get("replay") is not None:
            self.buffer.load_state_dict(payload["replay"])

        router_state = payload.get("router")
        if router_state is not None:
            self.router = LearnedRouter(
                self.hidden, list(router_state["adapter_names"])
            ).to(self.device)
            self.router.load_state_dict(router_state["state_dict"])
        else:
            self.router = None

        self.tasks = list(learner_state.get("tasks", self.registry.task_order))
        self.router_train_loss = learner_state.get("router_train_loss")
        self.pre_acc = list(learner_state.get("pre_acc", []))
        self.baselines = list(learner_state.get("baselines", []))
        self._R_rows = [list(row) for row in learner_state.get("R_rows", [])]
        self._seed = int(learner_state.get("seed", self._seed))
        set_active_adapter(self.model, None)
        return payload

    def _dense_matrix(self) -> np.ndarray:
        t = len(self.tasks)
        R = np.zeros((t, t))
        for i, row in enumerate(self._R_rows):
            for j, v in enumerate(row):
                R[i, j] = v
        return R
