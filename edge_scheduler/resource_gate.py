"""Hard feasibility filter for every non-inference GPU op (spec 4.1). It can veto any proposal.

Timing rule (strict, conservative at the exact boundary):
    admit only if  now + C_ub + guard  <  next_inference_release_bound
The spec's 4.1 text uses `<=` while its test list says "reaches or exceeds" -> reject; we follow
the stricter reading so an op that would end exactly at the guard edge is denied.
"""
from __future__ import annotations

import math
from collections import deque

from .budgets import TokenBucket
from .config import ResourceGateConfig
from .profiles import RuntimeProfile
from .types import AdmissionDecision, GpuOp, HardwareSnapshot

MB = 1024 * 1024


class CircuitBreaker:
    """Disables training (never inference). Timed trips reopen; latched trips need reset()."""

    def __init__(self) -> None:
        self.open_until_ns: int | None = None
        self.latched_reason: str | None = None
        self.reason: str | None = None
        self.trips: list[dict] = []

    def trip(self, reason: str, now_ns: int, cooldown_ns: int | None) -> dict:
        if cooldown_ns is None:
            self.latched_reason = reason
        else:
            self.open_until_ns = max(self.open_until_ns or 0, now_ns + cooldown_ns)
        self.reason = reason
        rec = {"reason": reason, "at_ns": now_ns, "latched": cooldown_ns is None,
               "reopen_ns": None if cooldown_ns is None else self.open_until_ns}
        self.trips.append(rec)
        return rec

    def open_reason(self, now_ns: int) -> str | None:
        if self.latched_reason is not None:
            return self.latched_reason
        if self.open_until_ns is not None and now_ns < self.open_until_ns:
            return self.reason
        return None

    def reopen_ns(self, now_ns: int) -> int | None:
        if self.latched_reason is not None:
            return None
        if self.open_until_ns is not None and now_ns < self.open_until_ns:
            return self.open_until_ns
        return None

    def reset(self) -> None:
        self.open_until_ns = None
        self.latched_reason = None
        self.reason = None


class MissTracker:
    def __init__(self, window: int) -> None:
        self._w: deque[bool] = deque(maxlen=window)

    def add(self, missed: bool) -> None:
        self._w.append(bool(missed))

    def __len__(self) -> int:
        return len(self._w)

    def fraction(self) -> float:
        return sum(self._w) / len(self._w) if self._w else 0.0


class ResourceGate:
    def __init__(self, cfg: ResourceGateConfig, guard_ms: float, profile: RuntimeProfile,
                 budget: TokenBucket, breaker: CircuitBreaker, *,
                 allow_without_release_bound: bool = False,
                 energy_budget: TokenBucket | None = None) -> None:
        self.cfg = cfg
        self.guard_ms = guard_ms
        self.profile = profile
        self.budget = budget
        self.breaker = breaker
        self.allow_without_release_bound = allow_without_release_bound
        self.energy_budget = energy_budget
        self.denials: dict[str, int] = {}
        self.admissions = 0

    def slack_ms(self, snap: HardwareSnapshot) -> float | None:
        if snap.next_inference_release_ns is None:
            return None
        return max(0.0, (snap.next_inference_release_ns - snap.monotonic_ns) / 1e6 - self.guard_ms)

    def timing_fits(self, ub_ms: float, slack_ms: float | None) -> bool:
        if slack_ms is None:
            return self.allow_without_release_bound
        return ub_ms < slack_ms

    def _deny(self, reason: str, ub: float, slack: float | None, mem: int | None) -> AdmissionDecision:
        key = reason.split(":")[0]
        self.denials[key] = self.denials.get(key, 0) + 1
        return AdmissionDecision(False, reason, ub, -1.0 if slack is None else slack, mem)

    def admit_atomic_step(self, op: GpuOp, snap: HardwareSnapshot) -> AdmissionDecision:
        now = snap.monotonic_ns
        mem = op.predicted_memory_bytes
        slack = self.slack_ms(snap)
        deny_invalid = self.cfg.on_invalid_telemetry == "deny"

        reason = self.breaker.open_reason(now)
        if reason is not None:
            return self._deny(f"circuit_open:{reason}", 0.0, slack, mem)
        if snap.ready_inference_count > 0:
            return self._deny("inference_pending", 0.0, slack, mem)
        if snap.gpu_busy:
            return self._deny("gpu_busy", 0.0, slack, mem)
        if not snap.telemetry_valid and deny_invalid:
            return self._deny("telemetry_invalid", 0.0, slack, mem)
        if self.cfg.thermal_cutoff_c is not None:
            if snap.temperature_c is None or not math.isfinite(snap.temperature_c):
                if deny_invalid:
                    return self._deny("temperature_unavailable", 0.0, slack, mem)
            elif snap.temperature_c >= self.cfg.thermal_cutoff_c:
                self.breaker.trip("thermal_cutoff", now, int(self.cfg.thermal_cooldown_s * 1e9))
                return self._deny("thermal_cutoff", 0.0, slack, mem)

        ub = self.profile.upper_bound_ms(op.profile_key)
        if ub is None:
            return self._deny("unprofiled", 0.0, slack, mem)
        if slack is None and not self.allow_without_release_bound:
            return self._deny("no_release_bound", ub, slack, mem)
        if not self.timing_fits(ub, slack):
            return self._deny("insufficient_slack", ub, slack, mem)

        if mem is not None:
            if snap.memory_available_bytes is None:
                if deny_invalid:
                    return self._deny("memory_telemetry_missing", ub, slack, mem)
            elif mem + self.cfg.gpu_memory_reserved_headroom_mb * MB > snap.memory_available_bytes:
                return self._deny("memory", ub, slack, mem)

        if self.cfg.enforce_energy_budget:
            if snap.power_mw is None or not math.isfinite(snap.power_mw):
                return self._deny("energy_telemetry_missing", ub, slack, mem)
            est_mj = ub * snap.power_mw / 1000.0  # rough proxy: ub_ms * current power
            if self.energy_budget is not None and not self.energy_budget.can_reserve(est_mj, now):
                return self._deny("energy_budget", ub, slack, mem)

        if op.charge_budget and not self.budget.can_reserve(ub, now):
            return self._deny("budget", ub, slack, mem)

        self.admissions += 1
        return AdmissionDecision(True, "ok", ub, -1.0 if slack is None else slack, mem)
