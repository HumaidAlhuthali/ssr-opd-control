"""Policy authority and action arbitration, independent of training and transport.

``choose`` is a compatibility intent API; use ``decide`` for action dispatch.
All clocks are caller-supplied local monotonic seconds. No robot safety guarantee.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from uuid import uuid4


class Phase(StrEnum):
    STARTUP = "teacher_startup"
    TRIAL = "student_trial"
    PRIMARY = "student_primary"
    RECOVERY = "teacher_recovery"


@dataclass(frozen=True)
class HandoffConfig:
    startup_validations: int = 1
    min_validation_episodes: int = 20
    promote_success: float = 0.8
    teacher_margin: float = 0.15
    demote_success: float = 0.6
    promotion_patience: int = 2
    recovery_patience: int = 2
    trial_every: int = 10
    audit_every: int = 12
    uncertainty_threshold: float = 0.75
    uncertainty_return_threshold: float = 0.5
    return_patience: int = 3
    failure_limit: int = 3
    teacher_timeout_seconds: float = 5.0
    max_action_age_seconds: float = 1.0
    event_history_limit: int = 1000

    def __post_init__(self):
        for key in (
            "startup_validations",
            "min_validation_episodes",
            "promotion_patience",
            "recovery_patience",
            "trial_every",
            "audit_every",
            "return_patience",
            "failure_limit",
            "event_history_limit",
        ):
            _integer(getattr(self, key), key, minimum=1)
        for key in (
            "promote_success",
            "teacher_margin",
            "demote_success",
            "uncertainty_threshold",
            "uncertainty_return_threshold",
        ):
            if not _unit(getattr(self, key)):
                raise ValueError(f"{key} must be finite and in [0, 1]")
        if self.demote_success >= self.promote_success:
            raise ValueError("Demotion threshold must be below promotion (hysteresis)")
        if self.uncertainty_return_threshold >= self.uncertainty_threshold:
            raise ValueError("Uncertainty return threshold must be below takeover threshold")
        for key in ("teacher_timeout_seconds", "max_action_age_seconds"):
            value = getattr(self, key)
            if not _finite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _unit(value):
    return _finite(value) and 0 <= value <= 1


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def wilson_lower(successes: int, count: int, z: float = 1.96) -> float:
    _integer(count, "count", 1)
    _integer(successes, "successes")
    if successes > count or not _finite(z) or z <= 0:
        raise ValueError("Invalid validation counts or confidence parameter")
    p = successes / count
    return (
        p + z * z / (2 * count) - z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count))
    ) / (1 + z * z / count)


@dataclass(frozen=True)
class ValidationResult:
    """Completed held-out runs for one immutable checkpoint, with explicit provenance.

    Episode IDs identify starts/conditions, not just a newly minted run UUID.
    Re-running a deterministic start cannot manufacture independent evidence.
    """

    policy_version: int
    batch_id: str
    episode_ids: tuple[str, ...]
    successes: int
    student_only: bool
    teacher_steps: int
    hold_steps: int
    split: str = "validation"
    completed: bool = True


@dataclass(frozen=True)
class ActionCandidate:
    owner: str
    episode_id: str
    observation_id: int
    policy_version: int
    generated_at: float
    action: int | tuple[float, ...]
    # Adapter must check environment-specific dimensions, bounds and command semantics.
    accepted: bool = False


@dataclass(frozen=True)
class TeacherRequest:
    request_id: str
    episode_id: str
    observation_id: int
    policy_version: int
    requested_at: float
    deadline: float


@dataclass(frozen=True)
class TeacherResponse:
    request_id: str
    candidate: ActionCandidate | None = None
    error: str | None = None


@dataclass(frozen=True)
class HoldRequest:
    # "pause" means the adapter guarantees no simulation advance; never a zero action.
    # Otherwise "stop" means abort/terminate this rollout through the environment adapter.
    kind: str
    reason: str


@dataclass(frozen=True)
class ControlInput:
    episode_id: str
    observation_id: int
    policy_version: int
    now: float
    uncertainty: float
    unfamiliar: bool
    teacher_available: bool
    supports_pause: bool
    student_action: ActionCandidate | None = None


@dataclass(frozen=True)
class Decision:
    owner: str  # exactly one of student, teacher, hold
    reason: str
    phase: str
    policy_version: int
    action: int | tuple[float, ...] | None = None
    hold: HoldRequest | None = None
    teacher_request: TeacherRequest | None = None
    teacher_latency_seconds: float | None = None


class HandoffController:
    """Single-threaded authority; serialize all calls on the environment control loop.

    No transport, model inference, replay access, training or environment stepping.
    The adapter executes only this controller's returned action and acknowledges holds.
    """

    SCHEMA_VERSION = 2

    def __init__(self, config: HandoffConfig, teacher_success: float):
        if not _unit(teacher_success):
            raise ValueError("Invalid teacher baseline")
        self.config = config
        self.teacher_success = teacher_success
        self.phase = Phase.STARTUP
        self.validations = self.good = self.bad = self.calls = self.failures = 0
        self.last_version = -1
        self.transitions: list[dict] = []
        self.events: list[dict] = []
        self.event_sequence = 0
        self.validation_batches: list[str] = []
        self.validation_episodes: list[str] = []
        self.closed_episode_ids: list[str] = []
        self.risk_latched = False
        self.low_risk_calls = 0
        self.metrics = dict(
            decisions=0,
            student_actions=0,
            teacher_actions=0,
            holds=0,
            control_switches=0,
            teacher_requests=0,
            teacher_failures=0,
            stale_responses=0,
            episodes=0,
            assisted_episodes=0,
            assisted_successes=0,
            recovery_episodes=0,
            recovery_successes=0,
            teacher_executed_episodes=0,
            intervention_episodes=0,
            intervention_successes=0,
            intervention_returns=0,
        )
        self._reset_runtime()

    def _reset_runtime(self):
        # Requests and monotonic clock origins cannot survive process restart.
        self.owner = "hold"
        self._last_actor = None
        self._pending = None
        self._frame = None
        self._resolved = False
        self._desired = None
        self._now = None
        self._episode = None
        self._episode_assisted = False
        self._episode_held = False
        self._episode_recovery = False
        self._resume_requires_reset = False
        self._episode_teacher_actions = 0
        self._episode_interventions = 0
        self._intervention_active = False

    def _event(self, kind, **fields):
        self.event_sequence += 1
        event = dict(
            sequence=self.event_sequence,
            kind=kind,
            policy_version=self.last_version,
            phase=self.phase.value,
            **fields,
        )
        self.events.append(event)
        del self.events[: -self.config.event_history_limit]
        return event

    def _transition(self, phase: Phase, reason: str):
        if phase != self.phase:
            self.transitions.append(
                dict(
                    previous=self.phase.value,
                    phase=phase.value,
                    reason=reason,
                    validation=self.validations,
                    policy_version=self.last_version,
                )
            )
            self.phase = phase
            self.good = self.bad = self.failures = self.calls = 0
            self._event("transition", **{"reason": reason})

    def activate_policy(self, policy_version: int):
        """Call on immutable checkpoint installation; versions must increase, never roll back."""
        _integer(policy_version, "policy_version")
        if policy_version < self.last_version:
            raise ValueError("Stale policy version; assign a new version even for a rollback")
        if policy_version == self.last_version:
            return
        self.last_version = policy_version
        self.validations = self.good = self.bad = self.calls = self.failures = 0
        self.validation_batches = []
        self.validation_episodes = []
        self.risk_latched = False
        self.low_risk_calls = 0
        self._pending = None
        self._frame = None
        self.owner = "hold"
        if self._episode is not None:
            self._episode_held = True  # Mixed-version episodes are never independent evidence.
        self._transition(Phase.STARTUP, "policy_version_changed")
        self._event("policy_activated")

    def observe_validation_result(self, result: ValidationResult):
        """Reject assisted, overlapping, stale or insufficient evidence before changing state."""
        _integer(result.policy_version, "policy_version")
        _integer(result.teacher_steps, "teacher_steps")
        _integer(result.hold_steps, "hold_steps")
        if (
            result.student_only is not True
            or result.teacher_steps
            or result.hold_steps
            or result.split != "validation"
            or result.completed is not True
        ):
            raise ValueError("Only completed student-only held-out validation qualifies")
        if not isinstance(result.batch_id, str) or not result.batch_id:
            raise ValueError("Validation batch_id is required")
        ids = result.episode_ids
        if (
            not ids
            or any(not isinstance(x, str) or not x for x in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Unique nonempty validation episode IDs are required")
        count = len(ids)
        lower = wilson_lower(result.successes, count)
        if count < self.config.min_validation_episodes:
            raise ValueError("Insufficient unassisted validation episodes")
        if self.last_version != -1 and result.policy_version != self.last_version:
            raise ValueError("Validation must match the active policy version")
        if result.batch_id in self.validation_batches or set(ids).intersection(
            self.validation_episodes
        ):
            raise ValueError("Repeated batch or overlapping validation episodes")
        if self.last_version == -1:
            self.activate_policy(result.policy_version)
        self.validation_batches.append(result.batch_id)
        self.validation_episodes.extend(ids)
        self.validations += 1
        threshold = max(
            self.config.promote_success, self.teacher_success - self.config.teacher_margin
        )
        self.good = self.good + 1 if lower >= threshold else 0
        self.bad = self.bad + 1 if result.successes / count < self.config.demote_success else 0
        self._event(
            "validation",
            batch_id=result.batch_id,
            successes=result.successes,
            count=count,
            lower_bound=lower,
            promotion_threshold=threshold,
        )
        if (
            self.phase == Phase.STARTUP
            and self.validations >= self.config.startup_validations
            and lower >= self.config.demote_success
        ):
            self._transition(Phase.TRIAL, "startup_unassisted_evidence_passed")
        elif self.phase in (Phase.TRIAL, Phase.RECOVERY):
            if self.bad and self.phase == Phase.TRIAL:
                self._transition(Phase.RECOVERY, "unassisted_reliability_dropped")
            else:
                patience = (
                    self.config.recovery_patience
                    if self.phase == Phase.RECOVERY
                    else self.config.promotion_patience
                )
                if self.good >= patience:
                    self._transition(Phase.PRIMARY, "unassisted_success_lower_bound_passed")
        elif self.phase == Phase.PRIMARY and self.bad:
            self._transition(Phase.RECOVERY, "unassisted_reliability_dropped")

    def observe_validation(self, successes: int, count: int, policy_version: int):
        """Legacy aggregate adapter: caller asserts unassisted held-out provenance.

        One batch per version, as before. A new version now resets evidence and cannot
        inherit promotion. Use explicit ValidationResult batches for deployment gating.
        """
        _integer(policy_version, "policy_version")
        wilson_lower(successes, count)
        if count < self.config.min_validation_episodes:
            raise ValueError("Insufficient unassisted validation episodes")
        if policy_version <= self.last_version:
            raise ValueError("Legacy validation requires a new policy version")
        self.activate_policy(policy_version)
        self.observe_validation_result(
            ValidationResult(
                policy_version,
                f"legacy-{policy_version}",
                tuple(f"legacy-{policy_version}-{i}" for i in range(count)),
                successes,
                True,
                0,
                0,
            )
        )

    def choose(self, uncertainty: float, unfamiliar: bool = False) -> tuple[str, str]:
        """Legacy intent only: assumes teacher availability, no freshness enforcement.

        Call once per NEW observation, never once per transport poll. A teacher intent
        conservatively marks the episode assisted, even if dispatch later fails.
        """
        self.calls += 1
        if not _unit(uncertainty) or unfamiliar:
            self.risk_latched, self.low_risk_calls = True, 0
            result = ("teacher", "unfamiliar_or_invalid")
        elif uncertainty > self.config.uncertainty_threshold:
            self.risk_latched, self.low_risk_calls = True, 0
            result = ("teacher", "uncertainty")
        else:
            if self.risk_latched:
                self.low_risk_calls = (
                    self.low_risk_calls + 1
                    if uncertainty <= self.config.uncertainty_return_threshold
                    else 0
                )
                if self.low_risk_calls >= self.config.return_patience:
                    self.risk_latched = False
            if self.phase in (Phase.STARTUP, Phase.RECOVERY):
                result = ("teacher", self.phase.value)
            elif self.risk_latched:
                result = ("teacher", "uncertainty_hysteresis")
            elif self.phase == Phase.TRIAL and self.calls % self.config.trial_every:
                result = ("teacher", "trial_cadence")
            elif self.phase == Phase.PRIMARY and self.calls % self.config.audit_every == 0:
                result = ("teacher", "periodic_audit")
            else:
                result = ("student", self.phase.value)
        self._episode_assisted |= result[0] == "teacher"
        self._episode_recovery |= self.phase == Phase.RECOVERY
        return result

    def _candidate_error(self, candidate, owner, signal):
        if (
            not isinstance(candidate, ActionCandidate)
            or candidate.accepted is not True
            or candidate.owner != owner
        ):
            return "unacceptable_action"
        if type(candidate.observation_id) is not int or type(candidate.policy_version) is not int:
            return "invalid_action_context"
        if (
            candidate.episode_id != signal.episode_id
            or candidate.observation_id != signal.observation_id
            or candidate.policy_version != signal.policy_version
        ):
            return "stale_action_context"
        if (
            not _finite(candidate.generated_at)
            or candidate.generated_at > signal.now
            or signal.now - candidate.generated_at > self.config.max_action_age_seconds
        ):
            return "stale_action_time"
        action = candidate.action
        if type(action) is int:
            return None if action >= 0 else "invalid_action"
        if not isinstance(action, tuple) or not action or any(not _finite(x) for x in action):
            return "invalid_action"
        return None

    def _decision(self, signal, owner, reason, candidate=None, request=None, latency=None):
        self.owner = owner
        self.metrics["decisions"] += 1
        if owner == "hold":
            self.metrics["holds"] += 1
            self._episode_held = True
        else:
            self.metrics[owner + "_actions"] += 1
            if owner == "teacher":
                self._episode_teacher_actions += 1
                if self._last_actor == "student":
                    self._episode_interventions += 1
                    self._intervention_active = True
                    self._event(
                        "intervention_started",
                        episode_id=signal.episode_id,
                        observation_id=signal.observation_id,
                        reason=reason,
                    )
            elif self._intervention_active:
                self._intervention_active = False
                self.metrics["intervention_returns"] += 1
                self._event(
                    "intervention_returned",
                    episode_id=signal.episode_id,
                    observation_id=signal.observation_id,
                    reason=reason,
                )
            if self._last_actor is not None and self._last_actor != owner:
                self.metrics["control_switches"] += 1
            self._last_actor = owner
        result = Decision(
            owner,
            reason,
            self.phase.value,
            signal.policy_version,
            candidate.action if candidate else None,
            HoldRequest("pause" if signal.supports_pause else "stop", reason)
            if owner == "hold"
            else None,
            request,
            latency,
        )
        self._event(
            "decision",
            episode_id=signal.episode_id,
            observation_id=signal.observation_id,
            owner=owner,
            reason=reason,
            desired_owner=self._desired[0],
            uncertainty=signal.uncertainty if _unit(signal.uncertainty) else None,
            invalid_uncertainty=not _unit(signal.uncertainty),
            unfamiliar=signal.unfamiliar,
            teacher_available=signal.teacher_available,
            now=signal.now,
            request_id=request.request_id if request else None,
            teacher_latency_seconds=latency,
            hold=result.hold.kind if result.hold else None,
        )
        return result

    def decide(self, signal: ControlInput, response: TeacherResponse | None = None) -> Decision:
        """Return one action or an explicit hold/stop; never blocks on the teacher.

        Re-poll the same observation with advancing ``now`` while paused. Dispatch each
        returned request once; report transport exceptions using TeacherResponse.error.
        Advance observation_id after every executed action. Do not reuse episode IDs.
        """
        _integer(signal.observation_id, "observation_id")
        _integer(signal.policy_version, "policy_version")
        if not isinstance(signal.episode_id, str) or not signal.episode_id:
            raise ValueError("episode_id is required")
        if (
            not _finite(signal.now)
            or signal.now < 0
            or (self._now is not None and signal.now < self._now)
        ):
            raise ValueError("now must be a nondecreasing local monotonic clock")
        if any(
            type(x) is not bool
            for x in (signal.unfamiliar, signal.teacher_available, signal.supports_pause)
        ):
            raise ValueError("Availability, unfamiliarity and pause support must be booleans")
        if self._episode is not None and self._episode != signal.episode_id:
            raise ValueError("Report the preceding episode outcome before starting another")
        if signal.episode_id in self.closed_episode_ids:
            raise ValueError("Episode IDs cannot be reused after an outcome")
        if signal.policy_version < self.last_version:
            raise ValueError("Stale policy version")
        if self._frame is not None and signal.observation_id < self._frame[1]:
            raise ValueError("Observation IDs must increase within an episode")
        self.activate_policy(signal.policy_version)
        self._now = signal.now
        self._episode = signal.episode_id
        if self._resume_requires_reset:
            self._desired = ("hold", "restore_requires_episode_reset")
            return self._decision(signal, "hold", "restore_requires_episode_reset")
        frame = (signal.episode_id, signal.observation_id, signal.policy_version)
        if frame != self._frame:
            self._pending = None
            self._resolved = False
            self._frame = frame
            self._desired = self.choose(signal.uncertainty, signal.unfamiliar)
        else:
            # A worsening signal can revoke a pending student intent; polling cannot
            # accumulate low-risk observations or advance trial/audit cadence.
            if (
                not _unit(signal.uncertainty)
                or signal.unfamiliar
                or signal.uncertainty > self.config.uncertainty_threshold
            ):
                self.risk_latched, self.low_risk_calls = True, 0
                self._desired = (
                    "teacher",
                    "unfamiliar_or_invalid"
                    if signal.unfamiliar or not _unit(signal.uncertainty)
                    else "uncertainty",
                )
                self._episode_assisted = True
        if self._resolved:
            if response:
                self.metrics["stale_responses"] += 1
            return self._decision(signal, "hold", "observation_already_resolved")
        desired, reason = self._desired
        if desired == "student":
            if response:
                self.metrics["stale_responses"] += 1
                self._event(
                    "response_rejected",
                    reason="unsolicited_response",
                    request_id=response.request_id,
                )
            error = self._candidate_error(signal.student_action, "student", signal)
            if error is None:
                self._resolved = True
                return self._decision(signal, "student", reason, signal.student_action)
            desired, reason = "teacher", "student_" + error
            self._desired = (desired, reason)
            self._episode_assisted = True
        if not signal.teacher_available:
            self._pending = None
            self._resolved = True
            return self._decision(signal, "hold", "teacher_unavailable")
        if not signal.supports_pause:
            self._pending = None
            self._resolved = True
            return self._decision(signal, "hold", "teacher_wait_requires_pause")
        pending = self._pending
        if pending is not None:
            latency = signal.now - pending.requested_at
            if signal.now >= pending.deadline:
                self._pending = None
                self._resolved = True
                self.metrics["teacher_failures"] += 1
                return self._decision(signal, "hold", "teacher_timeout", latency=latency)
            if response is not None:
                if response.request_id != pending.request_id:
                    self.metrics["stale_responses"] += 1
                    return self._decision(signal, "hold", "stale_teacher_response", latency=latency)
                self._pending = None
                self._resolved = True
                error = (
                    "teacher_failed"
                    if response.error is not None
                    else self._candidate_error(response.candidate, "teacher", signal)
                )
                if error is None and response.candidate.generated_at < pending.requested_at:
                    error = "stale_action_time"
                if error:
                    self.metrics["teacher_failures"] += 1
                    if error.startswith("stale"):
                        self.metrics["stale_responses"] += 1
                    return self._decision(signal, "hold", error, latency=latency)
                return self._decision(
                    signal, "teacher", reason, response.candidate, latency=latency
                )
            return self._decision(signal, "hold", "teacher_pending", latency=latency)
        if response is not None:
            self.metrics["stale_responses"] += 1
            self._event(
                "response_rejected", reason="unsolicited_response", request_id=response.request_id
            )
        request = TeacherRequest(
            uuid4().hex, *frame, signal.now, signal.now + self.config.teacher_timeout_seconds
        )
        self._pending = request
        self.metrics["teacher_requests"] += 1
        return self._decision(signal, "hold", "teacher_requested", request=request)

    def observe_episode(
        self,
        success: bool,
        *,
        policy_version: int | None = None,
        episode_id: str | None = None,
        teacher_assisted: bool | None = None,
        completed: bool = True,
    ):
        """Deployment outcomes can demote, never promote or replace held-out validation.

        Assisted success never clears student failures. Pass completed=False for an
        aborted/budget-cutoff episode; it is recorded but not counted as a failure.
        """
        if type(success) is not bool or type(completed) is not bool:
            raise ValueError("Episode success and completion must be booleans")
        if teacher_assisted is not None and type(teacher_assisted) is not bool:
            raise ValueError("teacher_assisted must be a boolean")
        if policy_version is not None and policy_version != self.last_version:
            raise ValueError("Episode outcome must match the active policy")
        if episode_id is not None and episode_id != self._episode:
            raise ValueError("Episode outcome must match the active episode")
        if self._resume_requires_reset and completed:
            raise ValueError("Restored episode must be aborted before resetting the environment")
        assisted = self._episode_assisted or self._episode_held or bool(teacher_assisted)
        self.metrics["episodes"] += 1
        self.metrics["assisted_episodes"] += int(assisted)
        self.metrics["assisted_successes"] += int(assisted and success and completed)
        self.metrics["recovery_episodes"] += int(self._episode_recovery)
        self.metrics["recovery_successes"] += int(self._episode_recovery and success and completed)
        self.metrics["teacher_executed_episodes"] += int(self._episode_teacher_actions > 0)
        self.metrics["intervention_episodes"] += int(self._episode_interventions > 0)
        self.metrics["intervention_successes"] += int(
            self._episode_interventions > 0 and success and completed
        )
        self._event(
            "episode",
            episode_id=self._episode,
            success=success,
            completed=completed,
            assisted=assisted,
            recovery=self._episode_recovery,
            teacher_actions=self._episode_teacher_actions,
            interventions=self._episode_interventions,
            intervention_unreturned=self._intervention_active,
        )
        if completed:
            if not success:
                self.failures += 1
            elif not assisted:
                self.failures = 0
            if self.failures >= self.config.failure_limit:
                self._transition(Phase.RECOVERY, "consecutive_deployed_failures")
        # Preserve monotonic clock checks across episodes, but discard all pending work.
        if self._episode is not None:
            self.closed_episode_ids.append(self._episode)
        now = self._now
        self._reset_runtime()
        self._now = now

    def state_dict(self):
        """JSON data only. Pending actions/requests and transport clocks are NOT saved."""
        return deepcopy(
            dict(
                schema_version=self.SCHEMA_VERSION,
                config=asdict(self.config),
                teacher_success=self.teacher_success,
                phase=self.phase.value,
                validations=self.validations,
                good=self.good,
                bad=self.bad,
                calls=self.calls,
                failures=self.failures,
                last_version=self.last_version,
                transitions=self.transitions,
                events=self.events,
                event_sequence=self.event_sequence,
                validation_batches=self.validation_batches,
                validation_episodes=self.validation_episodes,
                closed_episode_ids=self.closed_episode_ids,
                risk_latched=self.risk_latched,
                low_risk_calls=self.low_risk_calls,
                metrics=self.metrics,
                active_episode=self._episode,
                episode_assisted=self._episode_assisted,
                episode_held=self._episode_held,
                episode_recovery=self._episode_recovery,
                episode_teacher_actions=self._episode_teacher_actions,
                episode_interventions=self._episode_interventions,
                intervention_active=self._intervention_active,
            )
        )

    @classmethod
    def from_state_dict(cls, state):
        state = deepcopy(state)
        obj = cls(HandoffConfig(**state.pop("config")), state.pop("teacher_success"))
        schema = state.pop("schema_version", 1)
        if schema == 1:
            # Old checkpoints lack enforceable provenance and version-specific evidence.
            version = state.get("last_version", -1)
            _integer(version, "last_version", -1)
            obj.last_version = version
            obj._event("legacy_state_migrated", reason="fresh_validation_required")
            return obj
        if schema != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported handoff state schema")
        expected = set(obj.state_dict()) - {"config", "teacher_success", "schema_version"}
        if set(state) != expected:
            raise ValueError("Unexpected or missing handoff state fields")
        state["phase"] = Phase(state["phase"])
        for name in (
            "validations",
            "good",
            "bad",
            "calls",
            "failures",
            "event_sequence",
            "low_risk_calls",
            "last_version",
        ):
            _integer(state[name], name, -1 if name == "last_version" else 0)
        if type(state["risk_latched"]) is not bool:
            raise ValueError("Invalid risk latch")
        for name in ("validation_batches", "validation_episodes", "closed_episode_ids"):
            values = state[name]
            if (
                not isinstance(values, list)
                or any(not isinstance(x, str) or not x for x in values)
                or len(values) != len(set(values))
            ):
                raise ValueError("Invalid validation identities")
        if state["validations"] != len(state["validation_batches"]):
            raise ValueError("Inconsistent validation count")
        if state["phase"] in (Phase.TRIAL, Phase.PRIMARY) and not state["validations"]:
            raise ValueError("Student phase requires validation evidence")
        if set(state["metrics"]) != set(obj.metrics):
            raise ValueError("Invalid metrics")
        for name, value in state["metrics"].items():
            _integer(value, name)
        for name in ("events", "transitions"):
            if not isinstance(state[name], list) or any(
                not isinstance(x, dict) for x in state[name]
            ):
                raise ValueError("Invalid event history")
        json.dumps(state, allow_nan=False)
        episode = state.pop("active_episode")
        if episode is not None and (not isinstance(episode, str) or not episode):
            raise ValueError("Invalid active episode")
        obj._episode = episode
        obj._resume_requires_reset = episode is not None
        for name in ("episode_assisted", "episode_held", "episode_recovery", "intervention_active"):
            value = state.pop(name)
            if type(value) is not bool:
                raise ValueError("Invalid episode provenance")
            setattr(obj, "_" + name, value)
        for name in ("episode_teacher_actions", "episode_interventions"):
            value = state.pop(name)
            _integer(value, name)
            setattr(obj, "_" + name, value)
        for name, value in state.items():
            setattr(obj, name, value)
        return obj

    def save(self, path: str | Path):
        """Atomically persist controller state only, without optimizer or replay state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
        try:
            with os.fdopen(handle, "w") as stream:
                json.dump(self.state_dict(), stream, allow_nan=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path: str | Path):
        return cls.from_state_dict(json.loads(Path(path).read_text()))
