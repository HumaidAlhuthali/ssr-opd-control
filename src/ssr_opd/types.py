from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class Observation:
    features: np.ndarray
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class TeacherTarget:
    """One label per observation, with either full probabilities or K action samples."""

    kind: str
    values: np.ndarray

    def __post_init__(self) -> None:
        self.values = np.array(self.values, dtype=np.float32, copy=True)
        if not np.isfinite(self.values).all():
            raise ValueError("Teacher targets must be finite")
        if self.kind == "categorical":
            if self.values.ndim != 1 or len(self.values) < 2:
                raise ValueError("Expected categorical probabilities [A]")
            if (self.values < 0).any() or not np.isclose(self.values.sum(), 1, atol=1e-5):
                raise ValueError("Categorical probabilities must be nonnegative and sum to one")
        elif self.kind == "samples":
            if self.values.ndim != 2 or self.values.shape[0] < 2 or self.values.shape[1] < 1:
                raise ValueError("Distributional targets require at least two samples [K, A]")
        else:
            raise ValueError(f"Unsupported target kind: {self.kind}")

    def action(self, rng: np.random.Generator) -> int | np.ndarray:
        if self.kind == "categorical":
            return int(rng.choice(len(self.values), p=self.values / self.values.sum()))
        return self.values[rng.integers(len(self.values))].copy()


class Teacher(Protocol):
    def label(self, observation: Observation) -> TeacherTarget: ...


class Environment(Protocol):
    feature_dim: int
    action_dim: int
    action_kind: str

    def reset(self, seed: int) -> Observation: ...
    def step(self, action: int | np.ndarray) -> tuple[Observation, bool, bool]: ...
    def close(self) -> None: ...
