"""Deterministic seeding and RNG-state capture/restore.

Exact-resume checkpoints require bit-for-bit continuation of the pseudo-random
stream. We therefore capture the Python, NumPy and Torch (CPU + CUDA) RNG states
and restore them verbatim on resume. Dataloader workers are seeded from a base
seed plus their worker id so shuffling/masking is reproducible yet decorrelated.
"""

from __future__ import annotations

import contextlib
import os
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy and Torch, and optionally force deterministic kernels.

    ``deterministic=True`` sets cuDNN to deterministic mode and requests
    deterministic algorithms where available. We keep ``warn_only=True`` so ops
    without a deterministic implementation (rare on the CPU/portable path) degrade
    gracefully instead of raising during smoke tests.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # cuBLAS determinism for matmuls on CUDA.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        with contextlib.suppress(Exception):
            torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:  # pragma: no cover - exercised via DataLoader
    """``worker_init_fn`` for ``DataLoader`` giving each worker a distinct seed.

    Torch seeds each worker's base generator; we derive NumPy/Python seeds from it
    so any NumPy/random use inside the dataset is reproducible per worker.
    """
    base = torch.initial_seed() % (2**32)
    np.random.seed(base)
    random.seed(base)


@dataclass
class RngState:
    """A serialisable snapshot of every RNG stream we control."""

    python: Any
    numpy: Any
    torch_cpu: torch.Tensor
    torch_cuda: list[torch.Tensor]

    def to_dict(self) -> dict:
        return {
            "python": self.python,
            "numpy": self.numpy,
            "torch_cpu": self.torch_cpu,
            "torch_cuda": self.torch_cuda,
        }

    @classmethod
    def from_dict(cls, d: dict) -> RngState:
        return cls(
            python=d["python"],
            numpy=d["numpy"],
            torch_cpu=d["torch_cpu"],
            torch_cuda=list(d.get("torch_cuda", [])),
        )


def capture_rng_state() -> RngState:
    """Capture the current RNG state of all controlled streams."""
    cuda_states: list[torch.Tensor] = []
    if torch.cuda.is_available():
        cuda_states = list(torch.cuda.get_rng_state_all())
    return RngState(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch_cpu=torch.get_rng_state(),
        torch_cuda=cuda_states,
    )


def restore_rng_state(state: RngState) -> None:
    """Restore RNG streams captured by :func:`capture_rng_state`."""
    random.setstate(state.python)
    np.random.set_state(state.numpy)
    torch.set_rng_state(_as_byte_tensor(state.torch_cpu))
    if torch.cuda.is_available() and state.torch_cuda:
        torch.cuda.set_rng_state_all([_as_byte_tensor(s) for s in state.torch_cuda])


def _as_byte_tensor(t: Any) -> torch.Tensor:
    """RNG states must be CPU ByteTensors; checkpoints may reload them as generic tensors."""
    if isinstance(t, torch.Tensor):
        return t.to(dtype=torch.uint8, device="cpu")
    return torch.as_tensor(t, dtype=torch.uint8)
