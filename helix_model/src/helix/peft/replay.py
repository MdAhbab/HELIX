"""Bounded reservoir replay buffer for shared-adapter continual learning.

Keeps a small, uniform random sample of past-task examples so a bit of prior data is
interleaved while learning a new task, further reducing forgetting. Reservoir sampling
gives a uniform sample over the whole stream with fixed memory.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from helix.data.schema import SequenceRecord


class ReservoirBuffer:
    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = capacity
        self.items: list[SequenceRecord] = []
        self.n_seen = 0
        self._rng = np.random.default_rng(seed)

    def add(self, item: SequenceRecord) -> None:
        self.n_seen += 1
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            j = int(self._rng.integers(0, self.n_seen))
            if j < self.capacity:
                self.items[j] = item

    def add_many(self, items: list[SequenceRecord]) -> None:
        for it in items:
            self.add(it)

    def sample(self, k: int) -> list[SequenceRecord]:
        if not self.items:
            return []
        k = min(k, len(self.items))
        idx = self._rng.choice(len(self.items), size=k, replace=False)
        return [self.items[i] for i in idx]

    def state_dict(self) -> dict:
        """Serialize examples plus reservoir counters and RNG metadata."""
        return {
            "capacity": self.capacity,
            "n_seen": self.n_seen,
            "items": [asdict(item) for item in self.items],
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict) -> None:
        self.capacity = int(state["capacity"])
        self.n_seen = int(state["n_seen"])
        self.items = [SequenceRecord.from_dict(item) for item in state.get("items", [])]
        self._rng = np.random.default_rng()
        if "rng_state" in state:
            self._rng.bit_generator.state = state["rng_state"]

    def __len__(self) -> int:
        return len(self.items)
