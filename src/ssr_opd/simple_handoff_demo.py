"""Separate TRAIN-0 risk-signal drill using an already-qualified frozen policy.

The injected unfamiliar flag is disclosed; no observations, actions, outcomes,
thresholds, or qualification evidence are changed to manufacture a recovery.

For the one-component simple policy with fixed arm scales (.01, .01, .01,
.002, .002, .002), sqrt(mean marginal variance) cannot exceed about .378:
the gripper on {-1, 0, 1} has variance at most 1. Thus the inherited .75
uncertainty threshold cannot trigger takeover in this baseline. Qualification,
audits, explicit unfamiliarity and failures remain real controller mechanisms;
this injected-flag drill does not demonstrate learned OOD detection or calibrated
uncertainty recovery. Risk calibration is a separate future experiment.
"""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import torch

from .execution_history import execute_action
from .handoff import HandoffConfig, HandoffController, Phase, ValidationResult
from .handoff_runtime import resolve_robot_handoff
from .pear import encode_action
from .simple_handoff_eval import _counts, _student_sha256, _unchanged


def qualified_controller(qualification, student, *, checkpoint_sha256, task_id):
    """Bind the exact student, recheck the recorded batches, and clone authority."""
    if (qualification.get("kind") != "simple-libero-handoff-evaluation-v1"
            or qualification.get("task_id") != task_id
            or qualification.get("checkpoint_sha256") != checkpoint_sha256
            or qualification.get("evaluated_student_sha256") != _student_sha256(student)
            or qualification.get("policy_version") != 1):
        raise ValueError("Qualification must bind this exact checkpoint, student and task")
    evidence = qualification.get("qualification", {})
    if (evidence.get("student_primary") is not True
            or evidence.get("teacher_baseline_ready") is not True
            or evidence.get("teacher_baseline_complete") is not True):
        raise ValueError("Actual completed teacher/student qualification is required")
    config = qualification["config"]
    trials = config["validation_trials"]
    if (list(config["train_trials"]) != list(range(10))
            or list(trials) != list(range(10, 40))
            or list(config["test_trials"]) != list(range(40, 50))):
        raise ValueError("Qualification uses a different training/validation/test plan")
    stages = {}
    for actor, key in (("teacher", "teacher_validation"), ("student", "student_validation")):
        stage = qualification[key]
        rows = stage["episode_records"]
        if (stage.get("actor") != actor or stage.get("backend") != qualification.get("backend")
                or stage.get("attempts") != len(trials)
                or [row.get("trial_id") for row in rows] != list(trials)
                or any(row.get("completed") is not True or row.get("aborted") is not False
                       or row.get("truncated") is not False or type(row.get("success")) is not bool
                       for row in rows)
                or stage.get("completed_episodes") != len(trials)
                or stage.get("aborted_episodes") != 0 or stage.get("truncated_episodes") != 0
                or stage.get("unverified_dispatches") != 0
                or stage.get("successes") != sum(row["success"] for row in rows)
                or stage.get("success_rate") != sum(row["success"] for row in rows) / len(rows)
                or not stage.get("step_records")
                or any(row.get("actor") != actor or row.get("executed") is not True
                       for row in stage["step_records"])):
            raise ValueError("Qualification contains incomplete, assisted or inconsistent episodes")
        if actor == "student" and (stage.get("teacher_queries") != 0
                                   or stage.get("teacher_executed_moves") != 0
                                   or stage.get("hold_decisions") != 0):
            raise ValueError("Qualification student episodes were assisted")
        stages[actor] = rows
    settings = HandoffConfig(**config["handoff"])
    teacher_success = qualification["teacher_validation"]["success_rate"]
    if teacher_success < settings.promote_success:
        raise ValueError("Recorded teacher baseline did not meet the qualification threshold")
    rebuilt = HandoffController(settings, teacher_success)
    rebuilt.activate_policy(1)
    size = config["validation_batch_size"]
    batches = evidence["batches"]
    if type(size) is not int or size < settings.min_validation_episodes or len(trials) % size:
        raise ValueError("Invalid recorded qualification batch size")
    if len(batches) != len(trials) // size:
        raise ValueError("Missing qualification batches")
    for index, batch in enumerate(batches):
        rows = stages["student"][index * size:(index + 1) * size]
        if batch.get("submitted") is not True or batch.get("trial_ids") != [
            row["trial_id"] for row in rows
        ]:
            raise ValueError("Qualification batches must be disjoint completed validation starts")
        rebuilt.observe_validation_result(ValidationResult(
            1, batch["batch_id"],
            tuple(f"task-{task_id}:trial-{row['trial_id']}" for row in rows),
            sum(row["success"] for row in rows), True, 0, 0,
        ))
    controller = HandoffController.from_state_dict(evidence["controller_state"])
    if (rebuilt.phase != Phase.PRIMARY or controller.phase != Phase.PRIMARY
            or controller.last_version != 1 or controller.config != settings
            or controller.teacher_success != teacher_success
            or controller.validation_batches != rebuilt.validation_batches
            or controller.validation_episodes != rebuilt.validation_episodes
            or controller.state_dict()["active_episode"] is not None):
        raise ValueError("Stored primary authority disagrees with the recorded qualification")
    return controller


def run_injected_risk_demo(
    env_factory, student, teacher, qualification, *, checkpoint_sha256, task_id,
    max_macros=300, unfamiliar=None,
):
    """Attempt TRAIN trial 0 once; inject unfamiliar=True only at macro index 2.

    The task may finish before injection or before student return. Neither permits
    additional actions or changed success criteria. The unchanged controller owns
    every action, including return hysteresis and periodic audits.
    """
    if type(max_macros) is not int or not 1 <= max_macros <= 300:
        raise ValueError("max_macros must be an integer in [1, 300]")
    controller = qualified_controller(qualification, student, checkpoint_sha256=checkpoint_sha256,
                                      task_id=task_id)
    model_digest = _student_sha256(student)
    before_state = controller.state_dict()
    before_metrics = dict(controller.metrics)
    was_training = student.training
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    student.eval()
    env = None
    records = []
    native = limit = None
    done = success = aborted = truncated = False
    injection_reached = injection_takeover = student_return = intervention_active = False
    teacher_recovery_actions = teacher_queries = holds = 0
    last_actor = None
    error = None
    reason = "macro_step_limit"
    episode_id = f"injected-risk:{task_id}:{checkpoint_sha256}:training-trial-0"
    try:
        env = env_factory()
        if (getattr(env, "backend", None) != qualification["backend"]
                or env.backend not in ("native_libero", "unit_test") or env.action_dim != 7):
            raise ValueError("Demo backend/action contract differs from qualification")
        try:
            observation = env.reset(0)
            native, limit = _counts(observation, task_id, env.feature_dim)
            if native != 0:
                raise ValueError("Demo reset must begin a fresh native-step count")
            rng = np.random.default_rng(qualification["config"]["seed"])
            for macro in range(max_macros):
                source = deepcopy(observation)
                action, uncertainty = student.act(source.features, deterministic=True)
                measured_unfamiliar = unfamiliar(source.features) if unfamiliar else False
                if isinstance(measured_unfamiliar, np.generic):
                    measured_unfamiliar = measured_unfamiliar.item()
                if type(measured_unfamiliar) is not bool:
                    raise ValueError("Measured unfamiliarity must be a boolean")
                if isinstance(uncertainty, np.generic):
                    uncertainty = uncertainty.item()
                injected = macro == 2
                injection_reached |= injected
                valid_uncertainty = (type(uncertainty) in (int, float)
                                     and math.isfinite(uncertainty) and 0 <= uncertainty <= 1)
                row = dict(macro=macro, injected_risk=injected,
                           measured_unfamiliar=measured_unfamiliar,
                           effective_unfamiliar=measured_unfamiliar or injected,
                           measured_uncertainty=uncertainty if valid_uncertainty else None,
                           invalid_uncertainty=not valid_uncertainty,
                           native_steps_before=native, native_steps_after=None, executed=False)
                records.append(row)
                decision, queries, held = resolve_robot_handoff(
                    controller, teacher, source, action, uncertainty,
                    measured_unfamiliar or injected, rng, episode_id=episode_id,
                    observation_id=macro, policy_version=1,
                )
                teacher_queries += queries
                holds += held
                row.update(actor=decision.owner, reason=decision.reason, phase=decision.phase,
                           hold_decisions=held,
                           teacher_latency_seconds=decision.teacher_latency_seconds)
                if decision.owner == "hold":
                    aborted, reason = True, "handoff_hold"
                    break
                action = np.asarray(decision.action, dtype=np.float64)
                command = encode_action(action)
                dispatched = np.clip(action, -1, 1)
                row.update(action=dispatched.tolist(), executed=None)
                observation, next_done, next_success = execute_action(
                    env, dispatched, decision.owner,
                )
                next_native, next_limit = _counts(observation, task_id, env.feature_dim)
                if (type(next_done) is not bool or type(next_success) is not bool
                        or next_limit != limit or next_native <= native
                        or (next_success and not next_done)
                        or (not next_done and next_native == limit)
                        or (next_done and not next_success and next_native < limit)
                        or observation.context.get("executed_actor") != decision.owner
                        or observation.context.get("executed_command") != command):
                    raise ValueError("Demo native execution/termination acknowledgment is invalid")
                row.update(executed=True, native_steps_after=next_native,
                           success_after=next_success)
                if injected and last_actor == "student" and decision.owner == "teacher":
                    injection_takeover = intervention_active = True
                if intervention_active and decision.owner == "teacher":
                    teacher_recovery_actions += 1
                elif intervention_active and decision.owner == "student":
                    student_return, intervention_active = True, False
                    row["verified_student_return_after_injected_intervention"] = True
                last_actor = decision.owner
                native, done, success = next_native, next_done, next_success
                if done:
                    reason = "success" if success else "native_horizon"
                    break
            if not done and not aborted:
                truncated = True
        except Exception as exc:
            aborted, reason, error = True, "error", f"{type(exc).__name__}: {exc}"
        active = controller.state_dict()["active_episode"]
        if active is not None:
            controller.observe_episode(bool(success and done), completed=done and not aborted,
                                       episode_id=active, policy_version=1)
        _unchanged(student, model_digest)
        status = ("takeover_and_return_observed" if injection_takeover and student_return
                  else "intervention_without_student_return" if injection_takeover
                  else "not_exercised")
        return dict(
            schema_version=1, kind="separate-injected-risk-handoff-demo-v1", task_id=task_id,
            backend=env.backend, native_robotics_evidence=env.backend == "native_libero",
            checkpoint_sha256=checkpoint_sha256, evaluated_student_sha256=model_digest,
            policy_version=1, trial_id=0, split="train", injected_risk_macro=2,
            max_macros=max_macros, thresholds_changed=False, injection_reached=injection_reached,
            injection_triggered_takeover=injection_takeover, resumed_student=student_return,
            exercise_status=status,
            not_exercised_reason=("episode_ended_before_injected_macro"
                                  if done and not injection_reached
                                  else "injection_did_not_produce_verified_takeover"
                                  if not injection_takeover else None),
            completed=done and not aborted, success=bool(success and done and not aborted),
            aborted=aborted, truncated=truncated, error=error, termination_reason=reason,
            native_steps=native, native_step_limit=limit, teacher_queries=teacher_queries,
            hold_decisions=holds,
            teacher_actions_during_injected_intervention=teacher_recovery_actions,
            teacher_executed_moves=sum(r["executed"] is True and r.get("actor") == "teacher"
                                       for r in records),
            student_executed_moves=sum(r["executed"] is True and r.get("actor") == "student"
                                       for r in records),
            unverified_dispatches=sum(r["executed"] is None for r in records),
            initial_controller_state=before_state, final_controller_state=controller.state_dict(),
            controller_dispatch_metrics={key: value - before_metrics[key]
                                         for key, value in controller.metrics.items()},
            step_records=records,
            interpretation=("Injected risk-signal control drill; not a measured physical failure, "
                            "natural uncertainty calibration, or causal recovery estimate"),
        )
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            student.train(was_training)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
