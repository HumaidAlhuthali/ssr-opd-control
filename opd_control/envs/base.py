"""Simulator adapter (LIBERO first). Kept out of the scheduler core."""
from __future__ import annotations

from typing import Any, Protocol


class RobotEnv(Protocol):
    control_period_ms: float

    def reset(self, seed: int) -> Any: ...

    def step(self, action: Any) -> tuple[Any, float, bool, dict]:
        """Return (observation, reward, done, info); info['task_id'] is used as the scheduler cluster id."""
