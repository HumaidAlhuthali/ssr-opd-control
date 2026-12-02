"""Monotonic clock abstraction. All control decisions use integer nanoseconds (spec Sec. 3)."""
from __future__ import annotations

import time
from typing import Protocol

NS_PER_MS = 1_000_000


def ms_to_ns(ms: float) -> int:
    return int(round(ms * NS_PER_MS))


def ns_to_ms(ns: int) -> float:
    return ns / NS_PER_MS


class Clock(Protocol):
    is_virtual: bool

    def now_ns(self) -> int: ...
    def advance(self, dt_ns: int) -> None: ...
    def advance_to(self, t_ns: int) -> None: ...


class VirtualClock:
    """Deterministic clock for the mock: operations advance time explicitly, nothing sleeps."""

    is_virtual = True

    def __init__(self, start_ns: int = 0) -> None:
        self._t = int(start_ns)

    def now_ns(self) -> int:
        return self._t

    def advance(self, dt_ns: int) -> None:
        if dt_ns < 0:
            raise ValueError("virtual clock cannot go backwards")
        self._t += int(dt_ns)

    def advance_to(self, t_ns: int) -> None:
        if t_ns > self._t:
            self._t = int(t_ns)


class MonotonicClock:
    """Real clock (time.monotonic_ns). advance/advance_to sleep; GPU work advances it naturally."""

    is_virtual = False

    def now_ns(self) -> int:
        return time.monotonic_ns()

    def advance(self, dt_ns: int) -> None:
        if dt_ns > 0:
            time.sleep(dt_ns / 1e9)

    def advance_to(self, t_ns: int) -> None:
        self.advance(t_ns - self.now_ns())
