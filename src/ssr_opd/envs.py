from __future__ import annotations

import numpy as np

from .types import Observation, TeacherTarget


class PickPlace:
    """Small grid manipulation diagnostic, NOT a LIBERO or PEAR performance proxy.

    Move a gripper to an object, close, carry it to a goal, then release. Two
    equally good axis orders provide genuinely multimodal categorical targets.
    """

    feature_dim, action_dim, action_kind = 11, 6, "categorical"
    moves = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])

    def __init__(self, size: int = 5, max_steps: int = 50):
        self.size, self.max_steps = size, max_steps

    def reset(self, seed: int):
        rng = np.random.default_rng(seed)
        # Partition actual initial arrangements, not just RNG seeds: two
        # different seeds must not alias the same train and held-out start.
        split = seed // 1_000_000_000
        if split not in (0, 1, 2):
            raise ValueError("Grid seed must be in the train/validation/test namespaces")
        n = self.size**2
        total = n * (n - 1) * (n - 2)
        rank = 3 * int(rng.integers(total // 3)) + split
        available, cells = list(range(n)), []
        for divisor in ((n - 1) * (n - 2), n - 2, 1):
            index, rank = divmod(rank, divisor)
            cells.append(available.pop(index))
        self.gripper, self.object, self.goal = [
            np.array([c // self.size, c % self.size]) for c in cells
        ]
        self.carrying, self.steps = False, 0
        return self._observe()

    def _observe(self):
        target = self.goal if self.carrying else self.object
        features = np.concatenate(
            [self.gripper, self.object, self.goal, target - self.gripper, self.goal - self.object]
        ) / (self.size - 1)
        return Observation(
            np.append(features, float(self.carrying)).astype(np.float32),
            dict(
                gripper=self.gripper.copy(),
                object=self.object.copy(),
                goal=self.goal.copy(),
                carrying=self.carrying,
            ),
        )

    def step(self, action):
        if not isinstance(action, (int, np.integer)) or not 0 <= action < 6:
            raise ValueError("Invalid grid action")
        self.steps += 1
        success = False
        if action < 4:
            self.gripper = np.clip(self.gripper + self.moves[action], 0, self.size - 1)
        elif action == 4 and np.array_equal(self.gripper, self.object):
            self.carrying = True
        elif action == 5 and self.carrying:
            self.carrying = False
            success = np.array_equal(self.object, self.goal)
        if self.carrying:
            self.object = self.gripper.copy()
        return self._observe(), bool(success or self.steps >= self.max_steps), bool(success)

    def close(self):
        pass


class GridTeacher:
    def label(self, observation):
        c = observation.context
        target = c["goal"] if c["carrying"] else c["object"]
        delta = target - c["gripper"]
        probabilities = np.zeros(6, dtype=np.float32)
        if np.all(delta == 0):
            probabilities[5 if c["carrying"] else 4] = 1
        else:
            for axis, value in enumerate(delta):
                if value:
                    probabilities[axis * 2 + int(value < 0)] = 1
            probabilities /= probabilities.sum()
        return TeacherTarget("categorical", probabilities)


class Reach:
    """Continuous two-dimensional diagnostic for sampled mixture distillation."""

    feature_dim, action_dim, action_kind = 6, 2, "samples"

    def __init__(self, max_steps: int = 30):
        self.max_steps = max_steps

    def reset(self, seed: int):
        rng = np.random.default_rng(seed)
        self.position, self.goal = rng.uniform(-1, 1, (2, 2))
        self.steps = 0
        return self._observe()

    def _observe(self):
        delta = self.goal - self.position
        return Observation(
            np.concatenate((self.position, self.goal, delta)).astype(np.float32),
            {"delta": delta.copy()},
        )

    def step(self, action):
        action = np.asarray(action)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Invalid reach action")
        self.position += 0.2 * np.clip(action, -1, 1)
        self.steps += 1
        success = np.linalg.norm(self.goal - self.position) < 0.08
        return self._observe(), bool(success or self.steps >= self.max_steps), bool(success)

    def close(self):
        pass


class ReachTeacher:
    def __init__(self, samples: int = 8):
        self.samples = samples

    def label(self, observation):
        # Stateless per-observation seed makes concurrent labeling reproducible.
        import hashlib

        seed = int.from_bytes(hashlib.sha256(observation.features.tobytes()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        center = np.clip(observation.context["delta"] / 0.2, -1, 1)
        samples = center + rng.normal(0, 0.025, (self.samples, 2))
        return TeacherTarget("samples", samples)
