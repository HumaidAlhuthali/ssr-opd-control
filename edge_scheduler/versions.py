"""Active / shadow policy versions and safe promotion (spec Sec. 11).

Versions are globally unique integers (every completed optimizer step mints a new one); a
`lineage` id changes whenever the shadow is rolled back, so stale outcomes can never be attributed
to the wrong trajectory. Promotion swaps references only between GPU ops (serialized owner), never
while an inference forward is in flight.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import PromotionConfig
from .probes import ProbeSnapshot


class UnsafePromotion(RuntimeError):
    pass


@dataclass
class PromotionCheck:
    verdict: str            # promote | defer | reject
    reason: str
    max_regression: float
    worst_cluster: str | None
    weighted_gain: float


class PolicyVersionManager:
    def __init__(self) -> None:
        self.active_version = 0
        self.active_lineage = 0
        self.shadow_version = 0
        self.shadow_lineage = 0
        self._next_version = 1
        self._next_lineage = 1
        self.promotions = 0
        self.rejections = 0
        self.deferrals = 0
        self.promotion_cooldown_until_ns = 0
        self.inference_in_progress = False

    def shadow_state(self) -> tuple[int, int]:
        return self.shadow_lineage, self.shadow_version

    def on_train_step(self) -> int:
        self.shadow_version = self._next_version
        self._next_version += 1
        return self.shadow_version

    def check_promotion(self, after: ProbeSnapshot, reference: ProbeSnapshot, scale: dict[str, float],
                        weights: dict[str, float], cfg: PromotionConfig, now_ns: int) -> PromotionCheck:
        if (after.lineage, after.version) != self.shadow_state():
            return PromotionCheck("defer", "stale_probe", 0.0, None, 0.0)
        if now_ns < self.promotion_cooldown_until_ns:
            return PromotionCheck("defer", "cooldown", 0.0, None, 0.0)
        worst, worst_c, gain = -math.inf, None, 0.0
        for c, s in scale.items():
            a, r = after.losses.get(c), reference.losses.get(c)
            if a is None or r is None or not (math.isfinite(a) and math.isfinite(r)):
                return PromotionCheck("reject", f"non_finite_probe:{c}", math.nan, c, math.nan)
            reg = (a - r) / s
            if reg > worst:
                worst, worst_c = reg, c
            gain += weights.get(c, 0.0) * (r - a) / s
        if worst > cfg.max_allowed_old_task_normalized_loss_regression:
            return PromotionCheck("reject", f"regression:{worst_c}", worst, worst_c, gain)
        if gain < cfg.min_promotion_gain:
            return PromotionCheck("defer", "insufficient_gain", worst, worst_c, gain)
        return PromotionCheck("promote", "ok", worst, worst_c, gain)

    def promote(self) -> tuple[int, int]:
        if self.inference_in_progress:
            raise UnsafePromotion("cannot swap weights while an inference forward is in flight")
        old = self.active_version
        self.active_version, self.active_lineage = self.shadow_version, self.shadow_lineage
        self.promotions += 1
        return old, self.active_version

    def rollback(self, now_ns: int, cooldown_ns: int) -> int:
        """Restore the shadow to the active weights under a fresh lineage."""
        self.shadow_version = self.active_version
        self.shadow_lineage = self._next_lineage
        self._next_lineage += 1
        self.rejections += 1
        self.promotion_cooldown_until_ns = now_ns + cooldown_ns
        return self.shadow_lineage

    def outcome_attributable(self, job_lineage: int, version_before: int, completed_steps: int,
                             before: ProbeSnapshot | None, after: ProbeSnapshot | None) -> tuple[bool, str]:
        if before is None or after is None:
            return False, "missing_probe"
        if not (before.lineage == after.lineage == job_lineage == self.shadow_lineage):
            return False, "lineage_mismatch"
        if before.version != version_before:
            return False, "before_version_mismatch"
        if after.version != self.shadow_version:
            return False, "after_version_mismatch"
        if completed_steps <= 0:
            return False, "no_steps"
        return True, "ok"
