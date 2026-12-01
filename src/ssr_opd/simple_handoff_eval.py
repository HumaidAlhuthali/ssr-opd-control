"""Bounded, preregistered evaluation for a separate simple LIBERO experiment.

This module does not authorize the PEAR long run. Qualification uses one frozen
student and disjoint validation starts; deployment outcomes can only demote.
The caller supplies the native task adapter and the already-trained student.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import torch

from .execution_history import execute_action
from .handoff import HandoffConfig, HandoffController, Phase, ValidationResult
from .handoff_runtime import resolve_robot_handoff
from .pear import encode_action
from .types import Observation


def _pilot_handoff():
    return HandoffConfig(
        min_validation_episodes=10, promote_success=.70, teacher_margin=.30,
        demote_success=.50, promotion_patience=2, recovery_patience=2,
        teacher_timeout_seconds=20,
    )


@dataclass(frozen=True)
class SimpleHandoffEvalConfig:
    """Settings chosen before results, not the stronger general deployment gate."""

    train_trials: tuple[int, ...] = tuple(range(10))
    validation_trials: tuple[int, ...] = tuple(range(10, 40))
    test_trials: tuple[int, ...] = tuple(range(40, 50))
    validation_batch_size: int = 10
    startup_trials: tuple[int, ...] = (0,)
    max_macros: int = 220
    seed: int = 7
    evaluate_tests_when_unqualified: bool = False
    handoff: HandoffConfig = field(default_factory=_pilot_handoff)

    def __post_init__(self):
        for name in ("train_trials", "validation_trials", "test_trials", "startup_trials"):
            trials = tuple(getattr(self, name))
            if (not trials or len(set(trials)) != len(trials)
                    or any(type(trial) is not int or not 0 <= trial < 50 for trial in trials)):
                raise ValueError(f"{name} needs unique native LIBERO trial IDs in [0, 50)")
            object.__setattr__(self, name, trials)
        splits = (set(self.train_trials), set(self.validation_trials), set(self.test_trials))
        if any(splits[i] & splits[j] for i in range(3) for j in range(i)):
            raise ValueError("Training, qualification and test starts must be disjoint")
        if not set(self.startup_trials) <= splits[0]:
            raise ValueError("Startup demonstrations must use training starts")
        for name in ("validation_batch_size", "max_macros"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.evaluate_tests_when_unqualified) is not bool:
            raise ValueError("evaluate_tests_when_unqualified must be a boolean")
        if (self.validation_batch_size < self.handoff.min_validation_episodes
                or len(self.validation_trials) % self.validation_batch_size):
            raise ValueError("Qualification must partition into complete, sufficient batches")
        batches = len(self.validation_trials) // self.validation_batch_size
        if batches < self.handoff.startup_validations + self.handoff.promotion_patience:
            raise ValueError("Insufficient disjoint batches for startup and promotion")


def _student_sha256(student):
    digest = hashlib.sha256()
    digest.update(json.dumps(getattr(student, "spec", {}), sort_keys=True).encode())
    for name, value in sorted(student.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _unchanged(student, expected):
    if _student_sha256(student) != expected:
        raise ValueError("Student changed during evaluation; qualification is invalid")


def _counts(observation, task_id, feature_dim):
    if not isinstance(observation, Observation):
        raise ValueError("Environment must return an Observation")
    features = np.asarray(observation.features)
    if features.shape != (feature_dim,) or not np.isfinite(features).all():
        raise ValueError("Invalid observation feature vector")
    context = observation.context
    if context.get("task_id") != task_id:
        raise ValueError("Observation task identity changed")
    native, limit = context.get("native_steps"), context.get("native_step_limit")
    if (type(native) is not int or type(limit) is not int
            or not 0 <= native <= limit or limit < 1):
        raise ValueError("Invalid native step counters")
    return native, limit


def _stage(factory, student, teacher, trials, config, task_id, actor, stage_id,
           student_digest, controller=None, unfamiliar=None):
    """Each listed start is attempted once; no automatic retries or dropped failures."""
    _unchanged(student, student_digest)
    env = factory()
    records, steps = [], []
    backend = getattr(env, "backend", None)
    before_metrics = dict(controller.metrics) if controller else None
    try:
        if backend not in ("native_libero", "unit_test") or env.action_dim != 7:
            raise ValueError("Simple evaluator needs an explicit backend and seven-axis actions")
        for trial in trials:
            episode_id = f"{stage_id}:task-{task_id}:trial-{trial}"
            started = time.monotonic()
            native = limit = None
            success = completed = aborted = truncated = False
            queries = holds = executed = 0
            error = None
            reason = "macro_step_limit"
            try:
                observation = env.reset(trial)
                native, limit = _counts(observation, task_id, env.feature_dim)
                if native != 0:
                    raise ValueError("Reset must begin a new native-step counter")
                rng = np.random.default_rng(config.seed + trial)
                for macro in range(config.max_macros):
                    row = dict(episode_id=episode_id, trial_id=trial, macro=macro,
                               actor=actor, executed=False, native_steps_before=native,
                               native_steps_after=None, success_after=False)
                    steps.append(row)
                    # Teacher and student see their own immutable view of this same state.
                    source = deepcopy(observation)
                    if actor == "teacher":
                        queries += 1
                        action = teacher.act(source)
                        chosen, decision_reason = "teacher", "teacher_only"
                    else:
                        action, uncertainty = student.act(source.features, deterministic=True)
                        chosen, decision_reason = "student", "student_only"
                        if actor == "handoff":
                            decision, count, held = resolve_robot_handoff(
                                controller, teacher, source, action, uncertainty,
                                unfamiliar(source.features) if unfamiliar else False, rng,
                                episode_id=episode_id, observation_id=macro, policy_version=1,
                            )
                            queries += count
                            holds += held
                            action, chosen = decision.action, decision.owner
                            decision_reason = decision.reason
                            row.update(phase=decision.phase, hold_decisions=held,
                                       teacher_latency_seconds=decision.teacher_latency_seconds)
                    row.update(actor=chosen, reason=decision_reason)
                    if chosen == "hold":
                        aborted, reason = True, "handoff_hold"
                        break
                    values = np.asarray(action, dtype=np.float64)
                    encode_action(values)  # shared finite/dimension/normalization contract
                    dispatched = np.clip(values, -1, 1)
                    row.update(action=dispatched.tolist(), executed=None)
                    # Until a valid result returns, dispatch is not proof of execution.
                    result, done, step_success = execute_action(env, dispatched.copy(), chosen)
                    next_native, next_limit = _counts(result, task_id, env.feature_dim)
                    if (type(done) is not bool or type(step_success) is not bool
                            or next_limit != limit or next_native <= native
                            or (step_success and not done)
                            or (not done and next_native == limit)
                            or (done and not step_success and next_native < limit)):
                        raise ValueError("Inconsistent native termination or progress counters")
                    row.update(executed=True, native_steps_after=next_native,
                               success_after=step_success)
                    observation, native, success = result, next_native, step_success
                    executed += 1
                    if done:
                        completed = True
                        reason = "success" if success else "native_horizon"
                        break
                if not completed and not aborted:
                    truncated = True
            except Exception as exc:
                aborted, reason = True, "error"
                error = f"{type(exc).__name__}: {exc}"
            if controller is not None:
                active = controller.state_dict()["active_episode"]
                if active is not None:
                    controller.observe_episode(
                        success, completed=completed, episode_id=active, policy_version=1,
                    )
            records.append(dict(
                episode_id=episode_id, trial_id=trial, success=bool(success and completed),
                completed=completed, aborted=aborted, truncated=truncated,
                termination_reason=reason, error=error, executed_moves=executed,
                native_steps=native, native_step_limit=limit, teacher_queries=queries,
                hold_decisions=holds, seconds=time.monotonic() - started,
            ))
    finally:
        env.close()
    _unchanged(student, student_digest)
    successes = sum(row["success"] for row in records)
    return dict(
        actor=actor, stage_id=stage_id, backend=backend, attempts=len(records),
        successes=successes, success_rate=successes / len(records),
        completed_episodes=sum(row["completed"] for row in records),
        aborted_episodes=sum(row["aborted"] for row in records),
        truncated_episodes=sum(row["truncated"] for row in records),
        teacher_queries=sum(row["teacher_queries"] for row in records),
        hold_decisions=sum(row["hold_decisions"] for row in records),
        teacher_executed_moves=sum(row["executed"] is True and row["actor"] == "teacher"
                                   for row in steps),
        student_executed_moves=sum(row["executed"] is True and row["actor"] == "student"
                                   for row in steps),
        unverified_dispatches=sum(row["executed"] is None for row in steps),
        episode_records=records, step_records=steps,
        controller_dispatch_metrics=(
            {key: value - before_metrics[key] for key, value in controller.metrics.items()}
            if controller else None
        ),
        final_controller_state=controller.state_dict() if controller else None,
    )


def evaluate_simple_handoff(
    env_factory: Callable, student, teacher, *, checkpoint_sha256: str, task_id: str,
    config: SimpleHandoffEvalConfig | None = None, unfamiliar: Callable | None = None,
    challenge_factory: Callable | None = None, challenge_description: str | None = None,
) -> dict:
    """Evaluate one task; no training, labels, weight updates, or implicit qualification.

    ``env.backend`` must explicitly be ``native_libero`` or ``unit_test``. A challenge
    factory must deterministically implement its declared harder condition for the
    same reset IDs across all three actors. Challenge results never enter validation.
    The checkpoint digest is supplied by its owner; the evaluator additionally hashes
    the actual in-memory student and rejects any mutation during the evaluation.
    """
    config = config or SimpleHandoffEvalConfig()
    if (not isinstance(checkpoint_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256)):
        raise ValueError("An exact checkpoint SHA256 is required")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must be a nonempty stable task/subtask identifier")
    if bool(challenge_factory) != bool(challenge_description):
        raise ValueError("A challenge requires its predeclared factory and description")
    student_digest = _student_sha256(student)
    was_training = student.training
    student.eval()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        def run(actor, trials, stage_id, controller=None, factory=env_factory):
            return _stage(factory, student, teacher, trials, config, task_id, actor, stage_id,
                          student_digest, controller, unfamiliar)

        teacher_validation = run("teacher", config.validation_trials, "teacher-validation")
        teacher_ready = (
            teacher_validation["completed_episodes"] == len(config.validation_trials)
            and teacher_validation["success_rate"] >= config.handoff.promote_success
        )
        controller = HandoffController(config.handoff, teacher_validation["success_rate"])
        controller.activate_policy(1)
        # Startup is demonstrated on training starts and cannot supply qualification evidence.
        startup = run("handoff", config.startup_trials, "startup-demonstration", controller)
        validation = run("student", config.validation_trials, "student-validation")
        qualification_batches = []
        for index in range(0, len(config.validation_trials), config.validation_batch_size):
            rows = validation["episode_records"][index:index + config.validation_batch_size]
            batch_id = f"task-{task_id}:validation-batch-{index // config.validation_batch_size}"
            submitted = teacher_ready and all(
                row["completed"] and not row["aborted"] and not row["truncated"] for row in rows
            )
            if submitted:
                controller.observe_validation_result(ValidationResult(
                    policy_version=1, batch_id=batch_id,
                    episode_ids=tuple(f"task-{task_id}:trial-{row['trial_id']}" for row in rows),
                    successes=sum(row["success"] for row in rows), student_only=True,
                    teacher_steps=0, hold_steps=0,
                ))
            qualification_batches.append(dict(
                batch_id=batch_id, trial_ids=[row["trial_id"] for row in rows], submitted=submitted,
                reason=(None if submitted else "teacher_baseline_not_ready" if not teacher_ready
                        else "incomplete_or_aborted_student_validation"),
                phase_after=controller.phase.value,
            ))
        qualified_state = controller.state_dict()
        qualified = controller.phase == Phase.PRIMARY
        evaluate_tests = qualified or config.evaluate_tests_when_unqualified
        nominal = challenge = None
        if evaluate_tests:
            nominal = {actor: run(
                actor, config.test_trials, f"nominal-{actor}",
                HandoffController.from_state_dict(qualified_state) if actor == "handoff" else None,
            ) for actor in ("teacher", "student", "handoff")}
        if evaluate_tests and challenge_factory is not None:
            challenge = {actor: run(
                actor, config.test_trials, f"challenge-{actor}",
                HandoffController.from_state_dict(qualified_state) if actor == "handoff" else None,
                factory=challenge_factory,
            ) for actor in ("teacher", "student", "handoff")}
        stages = [teacher_validation, startup, validation]
        if nominal:
            stages.extend(nominal.values())
        if challenge:
            stages.extend(challenge.values())
        backends = {stage["backend"] for stage in stages}
        if len(backends) != 1:
            raise ValueError("Evaluation mixes native and test backends")
        return dict(
            schema_version=1, kind="simple-libero-handoff-evaluation-v1", task_id=task_id,
            backend=teacher_validation["backend"],
            native_robotics_evidence=backends == {"native_libero"},
            checkpoint_sha256=checkpoint_sha256, evaluated_student_sha256=student_digest,
            policy_version=1, config=asdict(config), teacher_validation=teacher_validation,
            startup_demonstration=startup, student_validation=validation,
            qualification=dict(
                student_primary=qualified,
                teacher_baseline_ready=teacher_ready,
                teacher_min_success_rate=config.handoff.promote_success,
                teacher_baseline_complete=(teacher_validation["completed_episodes"]
                                           == len(config.validation_trials)),
                batches=qualification_batches, controller_state=qualified_state,
                criterion="Preregistered simple-task pilot, not PEAR long-run qualification",
            ),
            test_evaluation_performed=evaluate_tests,
            test_evaluation_reason=(
                "qualified_checkpoint" if qualified else "explicit_unqualified_opt_in"
                if evaluate_tests else "qualification_failed_test_starts_preserved"
            ),
            nominal=nominal, challenge=challenge, challenge_description=challenge_description,
            recovery_claim="Intervention outcomes are descriptive, not causal recovery estimates",
        )
    finally:
        student.train(was_training)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
