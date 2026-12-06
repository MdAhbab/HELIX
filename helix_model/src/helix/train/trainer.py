"""The HELIX pre-training loop.

Deterministic trainer with BF16/FP16 autocast, gradient accumulation + clipping,
activation checkpointing, a NaN/overflow guard, throughput/VRAM measurement, the staged
curriculum (length + loss-weight scaling + GRL annealing), periodic validation with
best-model selection and early stopping, and atomic exact-resume checkpoints. It runs
identically on CPU/MPS (correctness) and CUDA (speed) with no custom kernels required.

The curriculum length is applied by the dataset, which crops every window to the
stage length at a seeded random start (no batch-level truncation). The optimizer step
syncs with the device once for the NaN guard and the gradient norm; loss terms stay
on the device as detached tensors and are read back only on log steps.

The batch, its positive view and its reverse complement go through the encoder as one
stacked batch (``train.fuse_views``). On log steps only, the step is timed per phase
(data, forward with its passes, loss, backward, optimizer) with a device sync at each
phase boundary, and the times go into ``metrics.jsonl`` as ``time_*_s``.
"""

from __future__ import annotations

import contextlib
import time
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from helix.config.schema import HelixConfig
from helix.data.collate import Collator
from helix.data.dataset import HelixDataset
from helix.data.manifest import records_sha256
from helix.data.masking import IGNORE_INDEX
from helix.losses.composite import compute_composite_loss, terms_to_floats
from helix.losses.mlm import mlm_accuracy
from helix.model.helix import HelixModel
from helix.model.ssm import fused_route_active
from helix.train.checkpoint import Checkpointable, CheckpointManager, TrainState
from helix.train.curriculum import Curriculum
from helix.train.logging import MetricLogger, RunManager
from helix.train.optim import build_optimizer, build_scheduler
from helix.train.rc_batch import reverse_complement_batch
from helix.train.stream import DeterministicStream
from helix.utils.env import (
    autocast_context,
    autocast_dtype,
    resolve_device,
    validate_environment,
)
from helix.utils.seeding import seed_everything

# Per-sample label tensors whose CPU copies the loss reads for label-only decisions
# (active strata, labelled pairs, per-modality compression logging), so those
# decisions never wait on the GPU.
_HOST_KEYS = ("function", "has_function", "domain", "has_motif_labels", "modality", "attention_mask")
# Forward phases summed into ``time_fwd_s`` (the loss is timed separately).
_FORWARD_PHASES = ("fwd_main", "fwd_pos", "fwd_rc", "fwd_views", "fwd_target")


class PhaseTimer:
    """Per-phase wall time of one optimizer step, summed over its micro-batches.

    Each :meth:`lap` synchronises the device first, so asynchronous CUDA work is
    charged to the phase that launched it. The trainer builds one only on log steps;
    other steps run with no timer and no extra syncs.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.totals: dict[str, float] = defaultdict(float)
        self._sync()
        self.started = self._last = perf_counter()

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def lap(self, phase: str) -> None:
        """Charge the time since the previous lap to ``phase``."""
        self._sync()
        now = perf_counter()
        self.totals[phase] += now - self._last
        self._last = now

    def metrics(self) -> dict[str, float]:
        out = {f"time_{phase}_s": value for phase, value in self.totals.items()}
        out["time_fwd_s"] = sum(self.totals.get(phase, 0.0) for phase in _FORWARD_PHASES)
        out["time_step_s"] = self._last - self.started
        return out


class Trainer:
    def __init__(
        self,
        config: HelixConfig,
        model: HelixModel,
        train_dataset: HelixDataset,
        val_dataset: HelixDataset | None = None,
        *,
        base_dir: str | Path = ".",
        run: RunManager | None = None,
        manifest_hashes: dict | None = None,
    ):
        self.config = config
        self.device = resolve_device(config.device)
        self.autocast_dtype = autocast_dtype(self.device, config.dtype)
        seed_everything(config.seed, deterministic=config.deterministic)

        model.compute_dtype = config.dtype  # evaluation autocasts with the training dtype
        self.model = model.to(self.device)
        self.model.set_gradient_checkpointing(config.train.activation_checkpointing)
        if config.train.compile:
            self.model = torch.compile(self.model)  # type: ignore[assignment]

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.collator = Collator(config.data.pad_to_multiple)

        self.curriculum = Curriculum(
            config.curriculum, config.loss, config.data.max_length, config.train.max_steps
        )
        self.total_steps = self.curriculum.total_steps

        self.optimizer = build_optimizer(self.model, config.train.optimizer, self.device)
        self.scheduler = build_scheduler(
            self.optimizer, config.train.scheduler, self.total_steps
        )
        use_fp16 = self.autocast_dtype == torch.float16 and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(enabled=use_fp16)

        self.stream = DeterministicStream(
            train_dataset,
            self.collator,
            config.train.batch_size,
            seed=config.seed,
            num_workers=config.data.num_workers,
            pin_memory=config.data.pin_memory and self.device.type == "cuda",
        )

        self.run = run or RunManager(config, base_dir)
        self.ckpt = CheckpointManager(self.run.ckpt_dir, config.train.keep_last_n)
        self.logger = MetricLogger(self.run)
        self.manifest_hashes = manifest_hashes or {
            "in_memory_records": records_sha256(
                [
                    *self.train_dataset.records,
                    *(self.val_dataset.records if self.val_dataset is not None else []),
                ]
            )
        }

        es = config.train.early_stopping
        self.train_state = TrainState(best_mode=es.mode)

        # Whether a positive view / RC view is needed at all (skip the extra forward if not).
        self.use_positive = (
            config.loss.lambda_nce > 0
            or config.loss.lambda_supcon > 0
            or config.loss.lambda_vicreg > 0
        )
        self.use_rc = config.loss.lambda_rc > 0
        self._timer: PhaseTimer | None = None  # per-phase timer of the current log step
        self._step = 0  # optimizer step of the current _forward_loss call

    # ---- helpers ----------------------------------------------------------------
    def _autocast(self):
        if self.autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)

    def _to_device(self, batch: dict) -> dict:
        out: dict[str, Any] = {}
        for k, v in batch.items():
            out[k] = v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        out["host"] = {k: batch[k] for k in _HOST_KEYS if isinstance(batch.get(k), torch.Tensor)}
        return out

    def _views(self, batch: dict) -> list[tuple[str, dict]]:
        """The extra encoder inputs of a step: the positive view and the RC view."""
        views: list[tuple[str, dict]] = []
        if self.use_positive and "pos_input_ids" in batch:
            views.append(("pos", {
                "input_ids": batch["pos_input_ids"],
                "attention_mask": batch["pos_attention_mask"],
                "modality": batch.get("pos_modality"),
                "strand": batch.get("pos_strand"),
                "aux_tracks": batch.get("pos_aux_tracks"),
            }))
        if self.use_rc:
            views.append(("rc", reverse_complement_batch(batch, self.device)))
        return views

    def _forward_loss(self, batch: dict, grl: float, scales: dict):
        timer = self._timer  # set by _optimizer_step on timed (log) steps

        def lap(phase: str) -> None:
            if timer is not None:
                timer.lap(phase)

        main = (
            batch["input_ids"], batch["attention_mask"],
            batch.get("modality"), batch.get("strand"), batch.get("aux_tracks"),
        )
        views = self._views(batch)
        # One stacked encoder pass for the batch and its views. Under torch.compile the main
        # forward is the compiled graph, so the views keep their own (eager) passes.
        if views and self.config.train.fuse_views and not self.config.train.compile:
            out, embedded = self.model.forward_with_views(
                *main, grl_lambda=grl, views=[view for _, view in views]
            )
            lap("fwd_views")
        else:
            out = self.model(*main, grl_lambda=grl)
            lap("fwd_main")
            embedded = []
            for name, view in views:
                embedded.append(self.model.embed_sequence(
                    view["input_ids"], view["attention_mask"], view["modality"],
                    view["strand"], view["aux_tracks"], normalize=False,
                ))
                lap(f"fwd_{name}")
        jepa_target = None
        if self.config.loss.lambda_jepa * scales.get("lambda_jepa", 1.0) > 0:
            # The clean window: MLM labels hold the original token at every masked position.
            clean = torch.where(
                batch["labels"].ne(IGNORE_INDEX), batch["labels"], batch["input_ids"]
            )
            jepa_target = self.model.latent_targets(clean, *main[1:])
            lap("fwd_target")
        z_pos = p_pos = z_rc = None
        for (name, _), (_, raw) in zip(views, embedded, strict=True):
            unit = F.normalize(raw, dim=-1) if raw is not None else None
            if name == "pos":
                p_pos, z_pos = raw, unit
            else:
                z_rc = unit
        loss = compute_composite_loss(
            out, batch, self.config.loss,
            target_compression=self.config.model.tokenizer.target_compression,
            z_pos=z_pos, p_pos=p_pos, z_rc=z_rc, scales=scales,
            step=self._step, jepa_target=jepa_target,
        )
        lap("loss")
        return loss, out

    # ---- one optimizer step -----------------------------------------------------
    def _optimizer_step(self, step: int, timed: bool = False) -> dict:
        """One optimizer step; ``timed`` (log steps) adds the per-phase ``time_*_s``."""
        cfg = self.config.train
        grl = self.curriculum.grl_lambda(step)
        scales = self.curriculum.loss_scales(step)
        max_len = self.curriculum.max_length(step)
        timer = self._timer = PhaseTimer(self.device) if timed else None
        self._step = step  # seeds SIGReg's directions in _forward_loss

        self.optimizer.zero_grad(set_to_none=True)
        agg: dict[str, Any] = {}
        tokens = 0
        nonfinite: torch.Tensor | None = None  # micro-batches with a non-finite loss
        for _ in range(cfg.grad_accum_steps):
            if timer is not None:
                timer.lap("opt")  # zero_grad, or the previous micro-batch's bookkeeping
            # The dataset already cropped every window to the stage length.
            host_batch = self.stream.next_batch(max_len)
            tokens += int(host_batch["attention_mask"].sum())  # CPU tensor: no sync
            batch = self._to_device(host_batch)
            if timer is not None:
                timer.lap("data")
            with self._autocast():
                lo, _ = self._forward_loss(batch, grl, scales)
                loss = lo.total / cfg.grad_accum_steps
            if cfg.nan_guard:
                bad = (~torch.isfinite(loss.detach())).to(torch.int32)
                nonfinite = bad if nonfinite is None else nonfinite + bad
            self.scaler.scale(loss).backward()
            if timer is not None:
                timer.lap("bwd")
            for k, v in lo.terms.items():
                agg[k] = agg.get(k, 0.0) + v / cfg.grad_accum_steps

        grad_norm: torch.Tensor | None = None
        if cfg.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        # The step's only host sync: the NaN-guard count and the gradient norm together.
        checks = [value.float() for value in (nonfinite, grad_norm) if value is not None]
        read = torch.stack(checks).tolist() if checks else []
        n_nonfinite = int(read[0]) if nonfinite is not None else 0
        grad_norm_value = float(read[-1]) if grad_norm is not None else 0.0

        if n_nonfinite:
            # A non-finite micro-batch poisons the accumulated gradients, so the whole
            # optimizer step is skipped and the scheduler does not advance.
            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler.is_enabled() and cfg.grad_clip > 0:
                self.scaler.update()  # unscale_ ran: reset its state and back off
            agg["nan_skips"] = float(n_nonfinite)
            agg["skipped_step"] = 1.0
            tokens = 0
        else:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

        self.train_state.tokens_seen += tokens
        agg["lr"] = float(self.scheduler.get_last_lr()[0])
        agg["grad_norm"] = grad_norm_value
        agg["grl_lambda"] = grl
        agg["seq_len"] = max_len
        agg["tokens"] = tokens
        if timer is not None:
            timer.lap("opt")
            agg.update(timer.metrics())
            agg["ssm_fused"] = float(fused_route_active())
        self._timer = None
        return agg

    # ---- validation -------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, max_batches: int | None = None) -> dict:
        """Score the validation split, or ``max_batches`` batches of evenly spaced records.

        The subset is a fixed function of the split size, so every periodic evaluation
        of a run scores the same records and best-checkpoint selection is comparable.
        """
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return {}
        self.model.eval()
        n = len(self.val_dataset)
        bs = self.config.eval.batch_size
        if max_batches is not None and max_batches > 0 and n > max_batches * bs:
            indices = np.unique(np.linspace(0, n - 1, max_batches * bs).round().astype(int))
        else:
            indices = np.arange(n)
        totals: dict[str, Any] = {}
        count = 0
        accs = []
        for start in range(0, len(indices), bs):
            chunk = indices[start : start + bs]
            batch = self.collator([self.val_dataset[int(i)] for i in chunk])
            batch = self._to_device(batch)
            # Training dtype on CUDA; CPU evaluation stays in fp32.
            with autocast_context(self.device, self.config.dtype, cuda_only=True):
                out = self.model(
                    batch["input_ids"], batch["attention_mask"],
                    batch.get("modality"), batch.get("strand"), batch.get("aux_tracks"),
                    grl_lambda=0.0,
                )
                lo = compute_composite_loss(
                    out, batch, self.config.loss,
                    target_compression=self.config.model.tokenizer.target_compression,
                )
            for k, v in lo.terms.items():
                totals[k] = totals.get(k, 0.0) + v
            if out.mlm_logits is not None:
                accs.append(mlm_accuracy(out.mlm_logits, batch["labels"]))
            count += 1
        self.model.train()
        if count == 0:
            return {}
        metrics = terms_to_floats({k: v / count for k, v in totals.items()})
        if accs:
            metrics["mlm_acc"] = sum(accs) / len(accs)
        metrics["loss"] = metrics.get("total", 0.0)
        return metrics

    # ---- checkpoint -------------------------------------------------------------
    def _objects(self) -> Checkpointable:
        from helix.build import motif_init_metadata

        # Filter origins of a database-primed PWM bank travel as checkpoint metadata.
        sources = motif_init_metadata(self.model)
        return Checkpointable(
            model=self.model, optimizer=self.optimizer, scheduler=self.scheduler,
            scaler=self.scaler, stream=self.stream,
            extra={"motif_init": sources} if sources else {},
        )

    def save_checkpoint(self, *, periodic: bool = False, is_best: bool = False) -> Path:
        return self.ckpt.save(
            self._objects(), self.train_state, self.config.to_dict(),
            tag="latest", periodic=periodic, is_best=is_best,
            manifest_hashes=self.manifest_hashes,
            env=validate_environment().to_dict(),
        )

    # ---- main loop --------------------------------------------------------------
    def fit(self, resume: bool = False, until_step: int | None = None) -> TrainState:
        """Train from the current step to ``total_steps`` (or ``until_step`` if given).

        ``until_step`` lets a run stop early *without* changing the schedule horizon --
        used to simulate an interruption for exact-resume, and to extend a run.
        """
        has_checkpoint = self.ckpt.exists("latest")
        if resume:
            if not has_checkpoint:
                raise FileNotFoundError(
                    f"Resume requested but no 'latest' checkpoint exists in "
                    f"{self.ckpt.ckpt_dir}. Check the run name, or start it without --resume."
                )
            self.train_state = self.ckpt.load_for_resume(
                self._objects(),
                "latest",
                map_location=str(self.device),
                expected_manifest_hashes=self.manifest_hashes,
            )
        else:
            if has_checkpoint:
                raise FileExistsError(
                    f"Run '{self.run.run_id}' already has checkpoints in {self.ckpt.ckpt_dir}. "
                    "Use --resume to continue it, or choose a new --run-name."
                )
            self.run.save_provenance(data_hashes=self.manifest_hashes)

        self.model.train()
        start = self.train_state.step
        end = self.total_steps if until_step is None else min(self.total_steps, until_step)
        es = self.config.train.early_stopping
        stop = False
        t0 = time.time()
        window_tokens = 0  # tokens since the last train log, for throughput
        for step in range(start, end):
            log_step = step % self.config.train.log_every == 0
            metrics = self._optimizer_step(step, timed=log_step)
            self.train_state.step = step + 1
            window_tokens += int(metrics.get("tokens", 0))

            if log_step:
                metrics = terms_to_floats(metrics)  # the only read-back of loss terms
                dt = time.time() - t0
                metrics["tokens_per_s"] = window_tokens / max(dt, 1e-6)
                if self.device.type == "cuda":
                    metrics["vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
                    torch.cuda.reset_peak_memory_stats()
                self.logger.log(metrics, step, "train")
                t0 = time.time()
                window_tokens = 0

            do_eval = (step + 1) % self.config.train.eval_every == 0
            if do_eval and self.val_dataset is not None:
                val = self.evaluate(max_batches=self.config.train.val_max_batches or None)
                if val:
                    self.logger.log(val, step, "val")
                    metric_key = es.metric.split("/")[-1]
                    value = val.get(metric_key, val.get("loss"))
                    if value is not None and self.train_state.is_improvement(value):
                        self.train_state.best_metric = value
                        self.train_state.best_step = step
                        self.train_state.patience = 0
                        self.save_checkpoint(is_best=True)
                    else:
                        self.train_state.patience += 1
                    if es.enabled and self.train_state.patience >= es.patience:
                        stop = True

            if (step + 1) % self.config.train.ckpt_every == 0:
                self.save_checkpoint(periodic=True)
            if stop:
                break

        self.save_checkpoint(periodic=True)
        self.stream.close()
        self.logger.close()
        return self.train_state
