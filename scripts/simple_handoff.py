#!/usr/bin/env python3
"""Simple, low-complexity adaptive Student <-> PEAR Handoff policy.

Designed to be easy to integrate by both the evaluation owner and the compute
scheduler owner (~130 lines, no heavy state-machine boilerplate).

Triggers teacher takeover on three simple, observable signals:
  1. Predictive uncertainty (arm std / gripper entropy from head.diagnostics())
  2. Feature unfamiliarity (min L2 distance to training features in normalized space)
  3. Empty-grasp / stall cue (gripper closed to ~0 width after CLOSE, or too many macros)
  + Optional periodic audit cadence (e.g., every N student steps in primary mode).

Exposes exact per-step telemetry needed by eval & scheduler teammates:
  owner, reason, uncertainty, ood_distance, latency_ms, teacher_queries.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class SimpleHandoffConfig:
    mode: str = "adaptive"  # "student_only" | "teacher_only" | "adaptive" | "periodic"
    uncertainty_threshold: float = 0.25  # normalized arm std / entropy trigger
    ood_distance_threshold: float = 1.5  # relative to training nearest-neighbor distance
    audit_every: int = 0  # if > 0, query teacher every N steps (e.g. 10)
    max_teacher_calls_per_episode: int = 6  # hard budget cap per episode
    empty_close_width_cm: float = 1.0  # gripper width below this after CLOSE = empty grasp
    enable_empty_close_trigger: bool = True

    def __post_init__(self):
        if self.mode not in ("student_only", "teacher_only", "adaptive", "periodic"):
            raise ValueError("Unknown handoff mode")
        if self.max_teacher_calls_per_episode < 0 or self.audit_every < 0:
            raise ValueError("Handoff budgets must be nonnegative")


@dataclass
class StepTelemetry:
    turn: int
    native_steps_before: int
    owner: str  # "student" or "teacher"
    reason: str
    uncertainty: float
    ood_ratio: float
    student_latency_ms: float
    teacher_latency_ms: float
    total_latency_ms: float
    teacher_queries_so_far: int


class SimpleAdaptiveHandoff:
    """Minimal, self-contained decision rule for student <-> PEAR handoff."""

    def __init__(
        self,
        head,
        train_features: torch.Tensor,
        config: SimpleHandoffConfig | None = None,
    ):
        self.head = head
        self.config = config or SimpleHandoffConfig()
        with torch.no_grad():
            z = self.head.input_normalizer(train_features.float())
            self._train_z = z.detach().cpu()
            # Baseline nearest-neighbor distance within training set (excluding self)
            if len(z) >= 2:
                dists = torch.cdist(self._train_z, self._train_z)
                dists.fill_diagonal_(float("inf"))
                self._ref_dist = float(dists.min(dim=1).values.median().clamp_min(1e-3))
            else:
                self._ref_dist = 1.0
        self.reset_episode()

    def reset_episode(self) -> None:
        self.turn = 0
        self.teacher_calls = 0
        self.last_was_close = False
        self.recovering_empty_grasp = False
        self.history: list[StepTelemetry] = []

    @torch.no_grad()
    def score_student(self, features: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        """Return (action[7], uncertainty_scalar, ood_ratio) for a single [D] feature vector."""
        x = features.float().unsqueeze(0)
        action = self.head.deterministic_action_tensor(x)[0]
        diag = self.head.diagnostics(x)

        # Combine XYZ predictive std (normalized units) and normalized gripper entropy
        xyz_std = float(diag["arm_variance"][0, :3].clamp_min(0).sqrt().mean())
        grip_ent = float(diag["gripper_entropy"][0]) / math.log(3.0)
        uncertainty = max(xyz_std, grip_ent)

        z = self.head.input_normalizer(x).cpu()
        min_dist = float(torch.cdist(z, self._train_z).min())
        ood_ratio = min_dist / self._ref_dist
        return action, uncertainty, ood_ratio

    def choose_actor(
        self,
        features: torch.Tensor,
        obs_context: dict[str, Any],
        *,
        respect_query_budget: bool = True,
    ) -> tuple[str, str, torch.Tensor, float, float, float]:
        """Decide 'student' or 'teacher' and return student proposal + metrics."""
        t0 = time.perf_counter()
        student_action, uncertainty, ood_ratio = self.score_student(features)
        student_ms = (time.perf_counter() - t0) * 1000.0
        cfg = self.config

        if cfg.mode == "student_only":
            return "student", "student_only", student_action, uncertainty, ood_ratio, student_ms
        budget_ok = self.teacher_calls < cfg.max_teacher_calls_per_episode
        if respect_query_budget and not budget_ok:
            return ("student", "teacher_budget_exhausted", student_action,
                    uncertainty, ood_ratio, student_ms)

        if cfg.mode == "teacher_only":
            return "teacher", "teacher_only", student_action, uncertainty, ood_ratio, student_ms

        # Cue 1: Empty-grasp detection after a CLOSE command
        width_cm = float(obs_context["state"]["gripper"]["width"])
        # Keep a multi-step rescue together instead of returning after one lift
        # with an empty gripper. A nonempty CLOSE is only a release cue, not proof
        # of grasp or success; the ordinary uncertainty/OOD checks still apply.
        if self.recovering_empty_grasp:
            if self.last_was_close and width_cm >= cfg.empty_close_width_cm:
                self.recovering_empty_grasp = False
            else:
                return ("teacher", "continuing_empty_grasp_recovery", student_action,
                        uncertainty, ood_ratio, student_ms)
        if (cfg.enable_empty_close_trigger and self.last_was_close
                and width_cm < cfg.empty_close_width_cm):
            self.recovering_empty_grasp = True
            return ("teacher", "empty_grasp_detected", student_action,
                    uncertainty, ood_ratio, student_ms)

        # Cue 2: Periodic audit cadence
        if cfg.audit_every > 0 and self.turn > 0 and (self.turn % cfg.audit_every == 0):
            return "teacher", "periodic_audit", student_action, uncertainty, ood_ratio, student_ms

        if cfg.mode == "periodic":
            return "student", "periodic_student", student_action, uncertainty, ood_ratio, student_ms

        # Cue 3: Predictive uncertainty or out-of-distribution feature distance
        if uncertainty > cfg.uncertainty_threshold:
            return "teacher", "high_uncertainty", student_action, uncertainty, ood_ratio, student_ms
        if ood_ratio > cfg.ood_distance_threshold:
            return "teacher", "ood_observation", student_action, uncertainty, ood_ratio, student_ms

        return "student", "student_confident", student_action, uncertainty, ood_ratio, student_ms

    def record_step(
        self,
        *,
        native_steps_before: int,
        owner: str,
        reason: str,
        uncertainty: float,
        ood_ratio: float,
        student_ms: float,
        teacher_ms: float,
        executed_gripper_sign: float,
    ) -> StepTelemetry:
        if owner == "teacher":
            self.teacher_calls += 1
        self.last_was_close = executed_gripper_sign < 0
        rec = StepTelemetry(
            turn=self.turn,
            native_steps_before=native_steps_before,
            owner=owner,
            reason=reason,
            uncertainty=round(uncertainty, 4),
            ood_ratio=round(ood_ratio, 4),
            student_latency_ms=round(student_ms, 2),
            teacher_latency_ms=round(teacher_ms, 2),
            total_latency_ms=round(student_ms + teacher_ms, 2),
            teacher_queries_so_far=self.teacher_calls,
        )
        self.history.append(rec)
        self.turn += 1
        return rec

    def episode_summary(self, success: bool, native_steps: int) -> dict[str, Any]:
        n = len(self.history)
        t_steps = sum(1 for r in self.history if r.owner == "teacher")
        latencies = [r.total_latency_ms for r in self.history]
        return {
            "mode": self.config.mode,
            "success": bool(success),
            "native_steps": int(native_steps),
            "total_macros": n,
            "student_macros": n - t_steps,
            "teacher_macros": t_steps,
            "teacher_fraction": round(t_steps / n, 4) if n else 0.0,
            "mean_latency_ms": round(sum(latencies) / n, 2) if n else 0.0,
            "max_latency_ms": round(max(latencies), 2) if n else 0.0,
            "steps": [asdict(r) for r in self.history],
        }


if __name__ == "__main__":
    # Quick local sanity test on cached 500M features + published checkpoint (zero GPU)
    import json
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "src"))
    from ssr_opd.vlm_comparison import ConditionalMacroHead

    ckpt = torch.load(
        ROOT / "docs/assets/base-vlm-opd500-demo/checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    data = torch.load(
        ROOT / "docs/assets/base-vlm-opd500-demo/training-features.pt",
        map_location="cpu",
        weights_only=True,
    )
    head = ConditionalMacroHead(**ckpt["spec"])
    head.load_state_dict(ckpt["model"], strict=True)
    head.eval()

    handoff = SimpleAdaptiveHandoff(head, data["features"][:8], SimpleHandoffConfig())
    probe_paths = sorted(
        (ROOT / "runs/base-vlm-comparison-20261201/handoff-evidence-local-v1").rglob("features.pt")
    )[:10]
    decisions = []
    for p in probe_paths:
        feat = torch.load(p, map_location="cpu", weights_only=True)
        owner, reason, act, unc, ood, ms = handoff.choose_actor(
            feat, {"state": {"gripper": {"width": 7.9}}})
        handoff.record_step(
            native_steps_before=handoff.turn * 15,
            owner=owner,
            reason=reason,
            uncertainty=unc,
            ood_ratio=ood,
            student_ms=ms,
            teacher_ms=0.0,
            executed_gripper_sign=float(act[6]),
        )
        decisions.append(dict(file=p.parent.name, owner=owner, reason=reason,
                              unc=round(unc, 3), ood=round(ood, 3), ms=round(ms, 2)))
    print(json.dumps(dict(ref_dist=round(handoff._ref_dist, 3),
                          sample_decisions=decisions), indent=2))
