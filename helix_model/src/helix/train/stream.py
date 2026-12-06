"""Deterministic, resumable data stream.

The stream's entire resumable state is ``(epoch, position)``: the per-epoch index
permutation is a pure function of ``(seed, epoch)``, and every example is a pure
function of its key ``(idx, epoch, max_length)`` (see
:class:`~helix.data.dataset.HelixDataset`). Combined with Torch RNG restore (for
dropout), this yields bit-exact resume.

With ``num_workers > 0`` the examples are built in a ``torch.utils.data.DataLoader``
whose batch sampler replays exactly the same key sequence from the consumed cursor.
Batches are therefore identical with and without workers. The loader is rebuilt
(from the consumed cursor, so prefetched batches are never skipped or repeated) on
resume and whenever the requested crop length changes at a curriculum stage boundary.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from helix.data.collate import Collator
from helix.data.dataset import HelixDataset

Key = tuple[int, int, int]  # (index, epoch, max_length)


def _epoch_order(seed: int, epoch: int, n: int, shuffle: bool) -> np.ndarray:
    if shuffle:
        return np.random.default_rng((seed, epoch)).permutation(n)
    return np.arange(n)


class _Cursor:
    """Walks the epoch permutations from ``(epoch, position)``, batch by batch."""

    def __init__(self, n: int, seed: int, shuffle: bool, epoch: int, position: int):
        self.n, self.seed, self.shuffle = n, seed, shuffle
        self.epoch, self.position = epoch, position
        self._order_epoch = -1
        self._order = np.empty(0, dtype=np.int64)

    def take(self, count: int, max_length: int) -> list[Key]:
        keys: list[Key] = []
        while len(keys) < count:
            if self._order_epoch != self.epoch:
                self._order = _epoch_order(self.seed, self.epoch, self.n, self.shuffle)
                self._order_epoch = self.epoch
            if self.position >= self.n:
                self.epoch += 1
                self.position = 0
                continue
            keys.append((int(self._order[self.position]), self.epoch, max_length))
            self.position += 1
        return keys


class _StreamBatchSampler(Sampler[list[Key]]):
    """Infinite batch sampler yielding the stream's keys from a cursor snapshot."""

    def __init__(
        self, n: int, batch_size: int, seed: int, shuffle: bool,
        epoch: int, position: int, max_length: int,
    ):
        self.args = (n, seed, shuffle, epoch, position)
        self.batch_size = batch_size
        self.max_length = max_length

    def __iter__(self) -> Iterator[list[Key]]:
        cursor = _Cursor(*self.args)
        while True:
            yield cursor.take(self.batch_size, self.max_length)


class DeterministicStream:
    def __init__(
        self,
        dataset: HelixDataset,
        collator: Collator,
        batch_size: int,
        seed: int = 0,
        shuffle: bool = True,
        *,
        num_workers: int = 0,
        pin_memory: bool = False,
        prefetch_factor: int = 2,
    ):
        self.dataset = dataset
        self.collator = collator
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.num_workers = max(0, int(num_workers))
        self.pin_memory = pin_memory
        self.prefetch_factor = prefetch_factor
        self.samples_seen = 0
        self._cursor = _Cursor(len(dataset), seed, shuffle, 0, 0)
        self._loader_iter: Iterator[dict] | None = None
        self._loader_length: int | None = None

    @property
    def epoch(self) -> int:
        return self._cursor.epoch

    @property
    def position(self) -> int:
        return self._cursor.position

    def _advance(self, max_length: int) -> list[Key]:
        keys = self._cursor.take(self.batch_size, max_length)
        self.samples_seen += len(keys)
        return keys

    def _start_loader(self, max_length: int) -> None:
        self.close()
        sampler = _StreamBatchSampler(
            len(self.dataset), self.batch_size, self.seed, self.shuffle,
            self.epoch, self.position, max_length,
        )
        # A dedicated generator: the loader must not draw its worker base seed from
        # the global Torch RNG, which also drives dropout and is checkpointed.
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        loader = DataLoader(
            self.dataset,
            batch_sampler=sampler,
            num_workers=self.num_workers,
            collate_fn=self.collator,
            pin_memory=self.pin_memory,
            prefetch_factor=self.prefetch_factor,
            generator=generator,
        )
        self._loader_iter = iter(loader)
        self._loader_length = max_length

    def next_batch(self, max_length: int | None = None) -> dict:
        """Return the next collated batch, cropped to ``max_length`` (default: config)."""
        length = self.dataset.config.max_length if max_length is None else max_length
        if len(self.dataset) == 0:
            raise ValueError("Cannot draw training batches from an empty dataset")
        if self.num_workers == 0:
            keys = self._advance(length)
            return self.collator([self.dataset[k] for k in keys])
        if self._loader_iter is None or self._loader_length != length:
            self._start_loader(length)
        assert self._loader_iter is not None
        batch = next(self._loader_iter)
        self._advance(length)  # the consumed cursor follows the loader in lockstep
        return batch

    def close(self) -> None:
        """Shut down any worker processes (they restart lazily on the next batch)."""
        self._loader_iter = None
        self._loader_length = None

    def state_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "position": self.position,
            "samples_seen": self.samples_seen,
            "seed": self.seed,
        }

    def load_state_dict(self, state: dict) -> None:
        self.close()
        self.seed = state.get("seed", self.seed)
        self.samples_seen = state.get("samples_seen", 0)
        self._cursor = _Cursor(
            len(self.dataset), self.seed, self.shuffle, state["epoch"], state["position"]
        )
