"""Rolling training-compute budget (token bucket) and resource ledgers (spec 4.2).

Reserve the predicted upper bound at admission, reconcile to the actual GPU time afterwards.
Tokens never exceed `capacity_ms` and never go below `-max_debt_ms`; any actual usage beyond that
is recorded in `overspend_clamped_ms` rather than silently forgiven.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Reservation:
    rid: int
    amount_ms: float
    t_ns: int
    settled: bool = False


class TokenBucket:
    def __init__(self, rate_ms_per_minute: float | None, capacity_ms: float, max_debt_ms: float,
                 start_ns: int = 0) -> None:
        self.unlimited = rate_ms_per_minute is None
        self.rate_per_ns = 0.0 if self.unlimited else rate_ms_per_minute / 60e9
        self.capacity = capacity_ms
        self.max_debt = max_debt_ms
        self.tokens = capacity_ms
        self._last_ns = start_ns
        self._next_id = 0
        self.outstanding: dict[int, Reservation] = {}
        self.total_reserved_ms = 0.0
        self.total_charged_ms = 0.0
        self.overspend_clamped_ms = 0.0

    def _refill(self, now_ns: int) -> None:
        if now_ns > self._last_ns:
            self.tokens = min(self.capacity, self.tokens + (now_ns - self._last_ns) * self.rate_per_ns)
            self._last_ns = now_ns

    def available(self, now_ns: int) -> float:
        if self.unlimited:
            return math.inf
        self._refill(now_ns)
        return self.tokens

    def can_reserve(self, amount_ms: float, now_ns: int) -> bool:
        return self.unlimited or self.available(now_ns) >= amount_ms

    def reserve(self, amount_ms: float, now_ns: int) -> Reservation | None:
        if amount_ms < 0 or math.isnan(amount_ms):
            raise ValueError("reservation must be a non-negative number")
        if not self.can_reserve(amount_ms, now_ns):
            return None
        if not self.unlimited:
            self.tokens -= amount_ms
        res = Reservation(self._next_id, amount_ms, now_ns)
        self._next_id += 1
        self.outstanding[res.rid] = res
        self.total_reserved_ms += amount_ms
        return res

    def reconcile(self, res: Reservation, actual_ms: float, now_ns: int) -> None:
        if res.settled or res.rid not in self.outstanding:
            raise ValueError(f"reservation {res.rid} already settled")
        res.settled = True
        del self.outstanding[res.rid]
        self.total_charged_ms += actual_ms
        if self.unlimited:
            return
        self._refill(now_ns)
        self.tokens += res.amount_ms - actual_ms
        if self.tokens < -self.max_debt:
            self.overspend_clamped_ms += -self.max_debt - self.tokens
            self.tokens = -self.max_debt
        self.tokens = min(self.tokens, self.capacity)

    def reconcile_failed(self, res: Reservation, actual_ms: float | None, now_ns: int) -> None:
        """Failed op: charge whatever GPU time was actually consumed (0 if unknown)."""
        self.reconcile(res, actual_ms if actual_ms is not None else 0.0, now_ns)

    def time_until_available_ns(self, amount_ms: float, now_ns: int) -> int | None:
        if self.unlimited:
            return 0
        if amount_ms > self.capacity or self.rate_per_ns <= 0:
            return None
        deficit = amount_ms - self.available(now_ns)
        return 0 if deficit <= 0 else int(math.ceil(deficit / self.rate_per_ns))


@dataclass
class ResourceLedger:
    """Local resource accounting. The remote teacher lives in TeacherLedger, never here."""

    inference_gpu_ms: float = 0.0
    train_gpu_ms: float = 0.0
    probe_gpu_ms: float = 0.0
    promotion_gpu_ms: float = 0.0
    scheduling_cpu_ms: float = 0.0
    train_wall_ms: float = 0.0
    energy_mj: float | None = None
    counts: dict[str, int] = field(default_factory=dict)

    def bump(self, name: str, n: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + n


@dataclass
class TeacherLedger:
    queries: int = 0
    labels_arrived: int = 0
    labels_invalid: int = 0
    rate_limited: int = 0
    total_latency_ms: float = 0.0

    def as_dict(self) -> dict:
        return {"queries": self.queries, "labels_arrived": self.labels_arrived,
                "labels_invalid": self.labels_invalid, "rate_limited": self.rate_limited,
                "mean_latency_ms": self.total_latency_ms / self.labels_arrived if self.labels_arrived else None}


class HorizonBudget:
    """Front-loadable training budget: a total GPU budget over a horizon plus a dual price.

    A per-minute token bucket caps spending at a constant rate, so it can never spend more while the
    student is far from the teacher. Here the run owns `total_ms` of training GPU time for the whole
    `horizon_ms` and a price `lambda` (predicted gain per GPU-ms) that every job must beat:

        train a job  iff  predicted_gain > price * cost_ms     (and the hard cap allows it)

    The price moves multiplicatively with the gap between actual spend and a linear target curve,
    so the run spends about its budget overall, but spends it where predicted gains are high: early,
    and again after a new task or a shift raises them. That is the optimal allocation for
    diminishing returns (equalize marginal gain per ms over time). `reserve_frac` of the budget is
    released only linearly with time, so a burst early can never starve a shift late in the run.
    """

    def __init__(self, total_ms: float, horizon_ms: float, reserve_frac: float = 0.2,
                 eta: float = 3.0, warmup_decisions: int = 30) -> None:
        self.total = float(total_ms)
        self.horizon = float(horizon_ms)
        self.reserve = reserve_frac
        self.eta = eta
        self.spent = 0.0
        self.log_price = 0.0
        self.scale: float | None = None   # set from the first gain/cost ratios seen
        self._warm: list[float] = []
        self.warmup = warmup_decisions

    def cap(self, t_ms: float) -> float:
        frac = min(max(t_ms / self.horizon, 0.0), 1.0)
        return self.total * ((1.0 - self.reserve) + self.reserve * frac)

    def target(self, t_ms: float) -> float:
        return self.total * min(max(t_ms / self.horizon, 0.0), 1.0)

    @property
    def price(self) -> float:
        return 0.0 if self.scale is None else self.scale * math.exp(self.log_price)

    def can_spend(self, cost_ms: float, t_ms: float) -> bool:
        return self.spent + cost_ms <= self.cap(t_ms)

    def observe_ratio(self, gain: float, cost_ms: float) -> None:
        """Calibrate the price's scale from the first predicted gain/cost ratios (unit-free start)."""
        if self.scale is None and cost_ms > 0 and math.isfinite(gain):
            self._warm.append(max(gain, 0.0) / cost_ms)
            if len(self._warm) >= self.warmup:
                pos = sorted(x for x in self._warm if x > 0)
                self.scale = pos[len(pos) // 2] if pos else 1e-12

    def charge(self, cost_ms: float) -> None:
        self.spent += cost_ms

    def update_price(self, t_ms: float) -> None:
        err = (self.spent - self.target(t_ms)) / max(self.total, 1e-9)
        self.log_price = float(min(max(self.log_price + self.eta * err * 0.05, -12.0), 12.0))
