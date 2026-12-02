"""Measured runtime distributions and conservative upper bounds per operation bin (spec 4.1, 10.1).

A bound is `max(quantile_q(window) * safety_multiplier, max(last k samples))`. Bins with fewer than
`min_samples` observations have NO bound (cold start): the gate must then deny live admission.
Finite-sample bounds are empirical, not worst-case guarantees.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

from .types import ProfileKey


def quantile(xs: list[float], q: float) -> float:
    if not xs:
        raise ValueError("quantile of empty list")
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


class RuntimeProfile:
    def __init__(self, quantile_q: float = 0.99, safety_multiplier: float = 1.3, min_samples: int = 20,
                 window: int = 256, recent_max_window: int = 8) -> None:
        self.q = quantile_q
        self.mult = safety_multiplier
        self.min_samples = min_samples
        self.window = window
        self.recent_max_window = recent_max_window
        self._bins: dict[ProfileKey, deque[float]] = {}
        self._max_seen: dict[ProfileKey, float] = {}

    def record(self, key: ProfileKey, ms: float) -> None:
        if not (ms >= 0.0):  # also rejects NaN
            raise ValueError(f"invalid duration {ms!r} for {key.as_str()}")
        self._bins.setdefault(key, deque(maxlen=self.window)).append(float(ms))
        self._max_seen[key] = max(self._max_seen.get(key, 0.0), float(ms))

    def count(self, key: ProfileKey) -> int:
        return len(self._bins.get(key, ()))

    def upper_bound_ms(self, key: ProfileKey) -> float | None:
        xs = self._bins.get(key)
        if xs is None or len(xs) < self.min_samples:
            return None
        recent = list(xs)[-self.recent_max_window:]
        return max(quantile(list(xs), self.q) * self.mult, max(recent))

    def median_ms(self, key: ProfileKey) -> float | None:
        xs = self._bins.get(key)
        if not xs or len(xs) < self.min_samples:
            return None
        return quantile(list(xs), 0.5)

    def stats(self, key: ProfileKey) -> dict:
        xs = list(self._bins.get(key, ()))
        if not xs:
            return {"key": key.as_str(), "n": 0}
        return {"key": key.as_str(), "n": len(xs), "p50": quantile(xs, 0.5), "p95": quantile(xs, 0.95),
                "p99": quantile(xs, 0.99), "max": max(xs), "max_ever": self._max_seen[key],
                "upper_bound": self.upper_bound_ms(key)}

    def keys(self) -> list[ProfileKey]:
        return list(self._bins)

    def reset(self, key: ProfileKey | None = None) -> None:
        if key is None:
            self._bins.clear()
            self._max_seen.clear()
        else:
            self._bins.pop(key, None)
            self._max_seen.pop(key, None)

    def load_json(self, path: str | Path) -> dict:
        """Seed bins from a `cli profile` result. Returns the profile's meta block."""
        data = json.loads(Path(path).read_text())
        for op in data.get("ops", []):
            key = ProfileKey(op["kind"], op.get("component", "-"), op.get("objective", "-"),
                             int(op.get("batch_size", 0)))
            for ms in op["samples_ms"]:
                self.record(key, float(ms))
        return data.get("meta", {})

    def summary(self) -> list[dict]:
        return [self.stats(k) for k in self._bins]
