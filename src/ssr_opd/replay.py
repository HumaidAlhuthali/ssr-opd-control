from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import TeacherTarget


@dataclass
class Example:
    uid: str
    features: np.ndarray
    target: TeacherTarget
    policy_version: int
    behavior: str
    iteration: int


class ReplayBuffer:
    """Bounded FIFO storage, uniform recent/history mixing; no priority scheduler."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.items: list[Example] = []
        self.total_labels = 0
        self._resident_ids: set[str] = set()

    def add(self, example: Example) -> None:
        if example.uid in self._resident_ids:
            raise ValueError("Duplicate label request")
        self.items.append(example)
        self._resident_ids.add(example.uid)
        self.total_labels += 1
        if len(self.items) > self.capacity:
            self._resident_ids.remove(self.items.pop(0).uid)

    def sample(
        self, size: int, iteration: int, recent_fraction: float, rng: np.random.Generator
    ) -> list[Example]:
        if not self.items or size < 1 or not 0 <= recent_fraction <= 1:
            raise ValueError("Invalid replay sample request")
        recent = [x for x in self.items if x.iteration == iteration]
        history = [x for x in self.items if x.iteration != iteration]
        n_recent = round(size * recent_fraction)
        if not recent:
            n_recent = 0
        if not history:
            n_recent = size
        batch = []
        for pool, count in ((recent, n_recent), (history, size - n_recent)):
            batch.extend(pool[i] for i in rng.integers(len(pool), size=count)) if count else None
        rng.shuffle(batch)
        return batch
