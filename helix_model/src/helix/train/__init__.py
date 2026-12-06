"""Training: trainer, curriculum, optimizer/scheduler, checkpoints, logging."""

from __future__ import annotations

from helix.train.checkpoint import Checkpointable, CheckpointManager, TrainState
from helix.train.curriculum import Curriculum
from helix.train.logging import MetricLogger, RunManager, generate_run_id
from helix.train.optim import build_optimizer, build_scheduler
from helix.train.stream import DeterministicStream
from helix.train.trainer import Trainer

__all__ = [
    "Checkpointable",
    "CheckpointManager",
    "Curriculum",
    "DeterministicStream",
    "MetricLogger",
    "RunManager",
    "TrainState",
    "Trainer",
    "build_optimizer",
    "build_scheduler",
    "generate_run_id",
]
