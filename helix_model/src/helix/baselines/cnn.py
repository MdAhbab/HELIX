"""A one-hot CNN trained from scratch: the "no pretraining" baseline.

Four conv blocks (conv, batch-norm, ReLU, dropout, max-pool) and masked global
mean-plus-max pooling into a linear classifier, about 0.7 M parameters. Inputs are
centre-cropped to the model's ``max_nt``, ``N`` and padding are all-zero one-hot columns,
and padding is excluded from the batch-norm output and the global pooling through a mask
that is max-pooled alongside the activations. DNA and RNA share the encoding (``U`` = ``T``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.baselines.data import prep_sequence

PAD_ID = 5
N_ID = 4
# lr x dropout grid, selected on validation MCC (per task and seed).
CNN_GRID: tuple[dict[str, float], ...] = tuple(
    {"lr": lr, "dropout": dropout} for lr in (1e-3, 3e-4) for dropout in (0.1, 0.3)
)

_LUT = np.full(256, N_ID, dtype=np.uint8)
for _code, _base in enumerate("ACGT"):
    _LUT[ord(_base)] = _code
_LUT[ord("U")] = 3


def encode_ids(sequence: str) -> np.ndarray:
    """Base ids (A=0, C=1, G=2, T/U=3, anything else=4) of a nucleotide string."""
    raw = np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8)
    return _LUT[raw]


class CnnCollator:
    """Strings to a padded id batch ``{"ids": (B, L) long}``."""

    def __init__(self, max_nt: int):
        self.max_nt = max_nt

    def length(self, sequence: str) -> int:
        return min(len("".join(sequence.split())), self.max_nt)

    def __call__(self, sequences: Sequence[str]) -> dict[str, torch.Tensor]:
        arrays = [encode_ids(prep_sequence(s, "DNA", self.max_nt)) for s in sequences]
        width = max(1, max(len(a) for a in arrays))
        ids = np.full((len(arrays), width), PAD_ID, dtype=np.int64)
        for row, array in enumerate(arrays):
            ids[row, : len(array)] = array
        return {"ids": torch.from_numpy(ids)}


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dropout: float, pool: int = 2):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2)
        self.norm = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(dropout)
        self.pool = pool

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.norm(self.conv(x))) * mask
        x = self.drop(x)
        return (
            F.max_pool1d(x, self.pool, ceil_mode=True),
            F.max_pool1d(mask, self.pool, ceil_mode=True),
        )


class OneHotCNN(nn.Module):
    """Conv blocks, masked global mean+max pooling, linear classifier."""

    def __init__(
        self,
        n_classes: int,
        dropout: float = 0.1,
        channels: Sequence[int] = (64, 128, 256, 256),
        kernels: Sequence[int] = (9, 7, 5, 5),
    ):
        super().__init__()
        widths = [4, *channels]
        self.blocks = nn.ModuleList(
            ConvBlock(widths[i], widths[i + 1], kernels[i], dropout) for i in range(len(channels))
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * channels[-1], n_classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids != PAD_ID).unsqueeze(1).to(torch.float32)
        onehot = F.one_hot(ids.clamp(max=PAD_ID), PAD_ID + 1)[..., :4]
        x = onehot.permute(0, 2, 1).to(self.head.weight.dtype)
        mask = mask.to(x.dtype)
        for block in self.blocks:
            x, mask = block(x, mask)
        denom = mask.sum(dim=-1).clamp_min(1.0)
        mean = x.sum(dim=-1) / denom
        peak = x.masked_fill(mask == 0, float("-inf")).amax(dim=-1)
        peak = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
        return self.head(self.drop(torch.cat([mean, peak], dim=-1)))


def build_cnn(n_classes: int, dropout: float) -> OneHotCNN:
    return OneHotCNN(n_classes, dropout=dropout)
