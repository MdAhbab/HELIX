"""Atomic, exact-resume checkpointing.

A checkpoint bundles everything needed to continue a run bit-for-bit: model weights,
optimizer/scheduler/scaler state, RNG states, the data-stream cursor, step/epoch/
tokens-seen counters, the resolved config, dataset-manifest hashes and an environment
report. Writes are atomic (temp file + ``os.replace``) so an interrupted write never
corrupts an existing checkpoint; stray ``*.tmp`` files are ignored on load.

Three roles are maintained: ``latest.pt`` (every save), ``step_<n>.pt`` (periodic,
retained ``keep_last_n``) and ``best.pt`` (metric-selected).
"""

from __future__ import annotations

import dataclasses
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from helix import __version__
from helix.utils.seeding import RngState, capture_rng_state, restore_rng_state


@dataclass
class TrainState:
    step: int = 0
    epoch: int = 0
    tokens_seen: int = 0
    best_metric: float | None = None
    best_step: int = -1
    best_mode: str = "min"
    patience: int = 0  # validations since the last improvement (early stopping)

    def is_improvement(self, value: float) -> bool:
        if self.best_metric is None:
            return True
        return value < self.best_metric if self.best_mode == "min" else value > self.best_metric

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> TrainState:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Checkpointable:
    """The live objects a checkpoint reads from / writes to."""

    model: torch.nn.Module
    optimizer: torch.optim.Optimizer | None = None
    scheduler: Any = None
    scaler: Any = None
    stream: Any = None
    extra: dict = field(default_factory=dict)  # e.g. PEFT adapter / Fisher summaries


class CheckpointManager:
    def __init__(self, ckpt_dir: str | Path, keep_last_n: int = 3):
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = keep_last_n

    # ---- save -------------------------------------------------------------------
    def _atomic_write(self, payload: dict, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)  # atomic on POSIX and Windows

    def save(
        self,
        objects: Checkpointable,
        train_state: TrainState,
        config: dict,
        *,
        tag: str = "latest",
        periodic: bool = False,
        is_best: bool = False,
        manifest_hashes: dict | None = None,
        env: dict | None = None,
        rng_state: RngState | None = None,
    ) -> Path:
        if not manifest_hashes:
            raise ValueError(
                "Checkpoint provenance requires at least one dataset or manifest hash"
            )
        payload = {
            "helix_version": __version__,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_id": config.get("run", {}).get("run_name"),
            "train_state": train_state.to_dict(),
            "config": config,
            "model": objects.model.state_dict(),
            "optimizer": objects.optimizer.state_dict() if objects.optimizer else None,
            "scheduler": objects.scheduler.state_dict() if objects.scheduler else None,
            "scaler": objects.scaler.state_dict()
            if (objects.scaler is not None and objects.scaler.is_enabled())
            else None,
            "stream": objects.stream.state_dict() if objects.stream else None,
            "rng": (rng_state or capture_rng_state()).to_dict(),
            "manifest_hashes": dict(manifest_hashes),
            "env": env or {},
            "extra": objects.extra,
        }
        path = self.ckpt_dir / f"{tag}.pt"
        self._atomic_write(payload, path)
        if periodic:
            step_path = self.ckpt_dir / f"step_{train_state.step}.pt"
            self._atomic_write(payload, step_path)
            self._prune_periodic()
        if is_best:
            self._atomic_write(payload, self.ckpt_dir / "best.pt")
        return path

    def _prune_periodic(self) -> None:
        steps = sorted(
            self.ckpt_dir.glob("step_*.pt"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        for old in steps[: -self.keep_last_n] if self.keep_last_n > 0 else []:
            old.unlink(missing_ok=True)

    # ---- load -------------------------------------------------------------------
    def exists(self, tag: str = "latest") -> bool:
        return (self.ckpt_dir / f"{tag}.pt").exists()

    def load_payload(self, tag: str = "latest", map_location: str = "cpu") -> dict:
        path = self.ckpt_dir / f"{tag}.pt" if not str(tag).endswith(".pt") else Path(tag)
        # Our own checkpoints are trusted; weights_only=False is required to restore
        # the pickled RNG/config objects.
        return torch.load(path, map_location=map_location, weights_only=False)

    def load_for_resume(
        self,
        objects: Checkpointable,
        tag: str = "latest",
        map_location: str = "cpu",
        *,
        restore_rng: bool = True,
        expected_manifest_hashes: dict | None = None,
    ) -> TrainState:
        """Restore all state into ``objects`` and return the resumed :class:`TrainState`.

        When ``expected_manifest_hashes`` is given, the checkpoint must have been
        written for exactly that dataset; a mismatch raises before anything is restored.
        """
        payload = self.load_payload(tag, map_location)
        if expected_manifest_hashes is not None:
            saved = payload.get("manifest_hashes") or {}
            if dict(saved) != dict(expected_manifest_hashes):
                raise ValueError(
                    f"Resume data provenance mismatch: checkpoint={saved}, "
                    f"loaded={dict(expected_manifest_hashes)}"
                )
        objects.model.load_state_dict(payload["model"])
        if objects.optimizer is not None and payload.get("optimizer"):
            objects.optimizer.load_state_dict(payload["optimizer"])
        if objects.scheduler is not None and payload.get("scheduler"):
            objects.scheduler.load_state_dict(payload["scheduler"])
        if objects.scaler is not None and payload.get("scaler"):
            objects.scaler.load_state_dict(payload["scaler"])
        if objects.stream is not None and payload.get("stream"):
            objects.stream.load_state_dict(payload["stream"])
        objects.extra.update(payload.get("extra", {}))
        if restore_rng and payload.get("rng"):
            restore_rng_state(RngState.from_dict(payload["rng"]))
        return TrainState.from_dict(payload["train_state"])

    def load_weights(
        self, model: torch.nn.Module, tag: str = "best", map_location: str = "cpu",
        strict: bool = True,
    ) -> None:
        """Weights-only load (for evaluation / fine-tuning off a pre-trained base)."""
        payload = self.load_payload(tag, map_location)
        model.load_state_dict(payload["model"], strict=strict)
