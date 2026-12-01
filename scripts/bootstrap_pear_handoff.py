"""Bounded, frozen TRAIN0 PEAR handoff diagnostic; never training or qualification.

Without checkpoint-bound held-out evidence the controller remains in STARTUP.
No phase is seeded or bypassed. Optional unfamiliarity injection is a disclosed
risk-signal fixture, usable only after a real controller-selected student action.
Opt-in natural inputs combine verified TRAIN feature ranges with a confirmed
empty-close proprioceptive cue. They do not confer admission or qualification.
Teacher control draws n=1, executes the parsed upstream macro, and saves the HTTP
exchange. Use the CLI watchdog to bound the whole process group.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ssr_opd.execution_history import execute_action, validate_execution_history
from ssr_opd.handoff import HandoffConfig, HandoffController, ValidationResult
from ssr_opd.handoff_runtime import resolve_robot_handoff
from ssr_opd.pear import (
    PEAR_ACTION_PARSING_VERSION,
    PearTeacher,
    decode_action,
    decode_macro_action,
    encode_action,
    extract_choice_action_text,
)
from ssr_opd.teacher_protocol import context_kwargs, sampling_kwargs
from ssr_opd.trainer import SupportMonitor
from ssr_opd.transition_history import validate_transition_context

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "_handoff_opd_helpers", ROOT / "scripts/bootstrap_pear_opd.py",
)
opd = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(opd)
bootstrap = opd.bootstrap
KIND = "bounded-frozen-pear-handoff-diagnostic-v1"
VALIDATION_KIND = "pear-vision-unassisted-validation-v1"
CUDA_VALIDATION_KIND = "pear-vision-unassisted-cuda-validation-v1"
INFERENCE_RUNTIME_KIND = "pear-dense-cuda-inference-runtime-v1"
# Three low-risk observations may be required before returning to the student.
# Leave room for the initial teacher actions and a subsequent teacher takeover.
MAX_ACTIONS = 12
MAX_TEACHER_QUERIES = 6
NATURAL_RISK_VERSION = "pear-support-confirmed-empty-close-v1"
EMPTY_CLOSE_GAP_CM = 0.5


def confirmed_empty_close(context):
    """Immediate previous close + measured near-zero gap; never an object oracle.

    Require both confirmed-history representations to agree with this exact
    observation. Invalid or stale context aborts before teacher/action dispatch.
    """
    prior = validate_transition_context(context, allow_unbounded_actions=True)
    history = context.get("executed_history")
    validate_execution_history(history, allow_unbounded_actions=True)
    turns = history["turns"]
    gap = context["state"]["gripper"]["width"]
    if gap < 0:
        raise ValueError("Measured gripper gap must be nonnegative centimeters")
    if prior is None:
        if turns or history["omitted_earlier_turns"]:
            raise ValueError("Reset cannot retain confirmed execution history")
        return False
    if prior["actor"] not in ("student", "teacher") or not turns:
        raise ValueError("Empty-close cue requires confirmed action ownership")
    last = turns[-1]
    expected = dict(actor=prior["actor"], state_before=prior["before"]["state"],
                    state_after=context["state"], executed_action=prior["executed_action"],
                    native_steps_before=prior["before"]["native_steps"],
                    native_steps_after=context["native_steps"])
    if any(last[key] != value for key, value in expected.items()):
        raise ValueError("Confirmed execution history does not match the current transition")
    return bool(prior["executed_action"]["gripper"]["width"] < 0
                and context["gripper_command"] == -1 and gap <= EMPTY_CLOSE_GAP_CM)


class NaturalRiskInputs:
    """Existing raw-feature support range plus one immediate proprioceptive cue."""

    def __init__(self, features, receipt):
        features = np.asarray(features, dtype=np.float32)
        if (features.ndim != 2 or not len(features) or not features.shape[1]
                or not np.isfinite(features).all()):
            raise ValueError("Support requires finite verified TRAIN features")
        self.support = SupportMonitor()
        self.support.fit(SimpleNamespace(items=[SimpleNamespace(features=row)
                                               for row in features]))
        self.manifest = dict(
            version=NATURAL_RISK_VERSION, **receipt, unique_training_states=len(features),
            feature_dim=features.shape[1], features_sha256=hashlib.sha256(
                features.tobytes()).hexdigest(),
            range_sha256=hashlib.sha256(self.support.low.tobytes()
                                       + self.support.high.tobytes()).hexdigest(),
            support_rule=("existing SupportMonitor: min/max plus max(range,.1)*.2; "
                          "outside fraction > .05"),
            empty_close_rule=("previous confirmed raw width < 0, current native command == -1, "
                              "current gap <= .5 cm"),
            empty_close_gap_cm=EMPTY_CLOSE_GAP_CM, threshold_fitted=False,
            persistent_empty_close_latch=False, calibration_refitted=False,
            qualification_evidence=False,
        )

    @classmethod
    def from_sidecar(cls, directory, candidate_directory):
        """Restore verified portable bounds; never fit or alter the candidate head."""
        spec = importlib.util.spec_from_file_location(
            "_handoff_portable_candidate", Path(__file__).with_name("package_pear_candidate.py"))
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        low, high, metadata = helper.load_support_sidecar(directory, candidate_directory)
        if (metadata["version"] != NATURAL_RISK_VERSION
                or metadata["empty_close_rule"]["gap_max_cm"] != EMPTY_CLOSE_GAP_CM):
            raise ValueError("Portable support differs from the current natural-risk adapter")
        result = cls.__new__(cls)
        result.support = SupportMonitor()
        result.support.low, result.support.high = low.copy(), high.copy()
        result.manifest = metadata
        return result

    def observe(self, observation, fixture=False):
        feature = np.asarray(observation.features, dtype=np.float32)
        if feature.shape != self.support.low.shape:
            raise ValueError("Live support feature dimension differs from checkpoint TRAIN data")
        empty = confirmed_empty_close(observation.context)
        finite = bool(np.isfinite(feature).all())
        margin = np.maximum(self.support.high - self.support.low, .1) * .2
        outside = ((feature < self.support.low - margin)
                   | (feature > self.support.high + margin))
        support = self.support.unfamiliar(feature)
        return dict(version=NATURAL_RISK_VERSION, support_unfamiliar=support,
                    support_features_finite=finite,
                    support_outside_fraction=float(outside.mean()) if finite else None,
                    confirmed_empty_close=empty, injected_fixture=bool(fixture),
                    combined_unfamiliar=bool(support or empty or fixture))


def natural_risk_from_training(config, state, digest, *, parent_data=None,
                               parent_receipt=None, opd_run=None, checkpoint=None):
    """Called only after the existing frozen loader verifies the selected checkpoint."""
    if parent_data is not None:
        demos, rows = parent_data, []
        data_sha = parent_receipt["parent_binding"]["files"]["training-data.pt"]
    else:
        directory = Path(opd_run) / checkpoint
        binding = opd.verify_binding(directory)
        if binding["files"].get("checkpoint.pt") != digest:
            raise ValueError("Risk TRAIN data checkpoint binding differs")
        replay = torch.load(directory / "data.pt", map_location="cpu", weights_only=True)
        if opd.verify_binding(directory) != binding:
            raise ValueError("Risk TRAIN data changed during loading")
        demos, rows = replay["demonstrations"], replay["corrections"]
        data_sha = binding["files"]["data.pt"]
    bootstrap.validate_feature_tensors(demos)
    provenance = demos["demonstration_provenance"]
    if provenance["split"] != "train" or provenance["selected_trial_ids"] != [0]:
        raise ValueError("Support demonstration features must be verified TRAIN0 records")
    trials = [0] + [row["metadata"]["trial_id"] for row in rows]
    if (any(type(t) is not int for t in trials) or not set(trials) <= set(config.train_trials)
            or set(trials).intersection(config.validation_trials)
            or set(trials).intersection(config.test_trials)):
        raise ValueError("Support features must be exclusively TRAIN observations")
    uids = [row["uid"] for row in demos["records"]] + [row["uid"] for row in rows]
    features = [row.numpy() for row in demos["features"]]
    features.extend(row["features"].numpy() for row in rows)
    if len(set(uids)) != len(uids) or len(features) != state["total_labels"]:
        raise ValueError("Support must count each verified TRAIN state once, independent of K")
    return NaturalRiskInputs(np.stack(features), dict(
        checkpoint_sha256=digest, data_sha256=data_sha, training_trial_ids=sorted(set(trials)),
        demonstration_states=len(demos["features"]), correction_states=len(rows),
        training_data_verified_by_frozen_loader=True, validation_or_test_features_used=False,
    ))


def source_hashes():
    return {**opd.source_hashes(), "scripts/bootstrap_pear_handoff.py": bootstrap.sha256(__file__)}


def validate_inference_runtime(runtime):
    """One explicit dense CUDA profile; this does not assert CPU/GPU equivalence."""
    fixed = dict(kind=INFERENCE_RUNTIME_KIND, encoder_device="cuda:0", head_device="cpu",
                 dtype="float32", tf32=False, sdpa_backend="math", action_selection="deterministic")
    hashes = {"runtime_proof_sha256", "encoder_contract_sha256", "source_snapshot_sha256"}
    if (not isinstance(runtime, dict) or set(runtime) != set(fixed) | hashes
            or any(type(runtime.get(k)) is not type(v) or runtime[k] != v
                   for k, v in fixed.items())
            or any(not isinstance(runtime[k], str) or len(runtime[k]) != 64
                   or any(c not in "0123456789abcdef" for c in runtime[k]) for k in hashes)):
        raise ValueError("Unsupported or incomplete inference runtime contract")


def inference_runtime_sha256(runtime):
    validate_inference_runtime(runtime)
    return hashlib.sha256(json.dumps(runtime, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _check_validation_runtime(manifest, binding, expected_runtime):
    """Require a caller-owned runtime contract before CUDA evidence can be consumed.

    The existing CPU handoff does not pass expected_runtime, so it cannot borrow
    CUDA results. A future CUDA executor must first verify its own runtime and
    pass that contract; deriving the expectation from the evidence is not admission.
    """
    runtime_fields = ("runtime_override", "runtime_contract", "runtime_contract_sha256")
    if expected_runtime is None:
        if (binding.get("kind") != VALIDATION_KIND or manifest.get("kind") != VALIDATION_KIND
                or any(name in manifest for name in runtime_fields)
                or manifest.get("config", {}).get("device", "cpu") != "cpu"):
            raise ValueError("Legacy CPU handoff cannot consume a different inference runtime")
        return VALIDATION_KIND
    validate_inference_runtime(expected_runtime)
    runtime = manifest.get("runtime_contract")
    validate_inference_runtime(runtime)
    override = manifest.get("runtime_override", {})
    encoder = manifest.get("encoder_contract")
    if (binding.get("kind") != CUDA_VALIDATION_KIND
            or manifest.get("kind") != CUDA_VALIDATION_KIND or runtime != expected_runtime
            or manifest.get("runtime_contract_sha256") != inference_runtime_sha256(runtime)
            or manifest.get("source_snapshot_sha256") != runtime["source_snapshot_sha256"]
            or not isinstance(encoder, dict)
            or hashlib.sha256(json.dumps(encoder, sort_keys=True, separators=(",", ":"),
                                        allow_nan=False).encode()).hexdigest()
            != runtime["encoder_contract_sha256"]
            or any(type(override.get(k)) is not type(runtime[k]) or override[k] != runtime[k]
                   for k in ("encoder_device", "head_device", "dtype", "tf32", "sdpa_backend",
                             "runtime_proof_sha256"))
            or manifest.get("action_selection") != runtime["action_selection"]):
        raise ValueError("Validation inference runtime differs from the caller's bound executor")
    return CUDA_VALIDATION_KIND


def validation_results(path, checkpoint_sha256, config, *, expected_runtime=None):
    """Read bound native evaluator logs, never an unsupported aggregate assertion.

Bundle manifest.json declares kind, checkpoint_sha256, backend, split, suite,
task_id, weights_unchanged, source_unchanged, optimizer_updates, teacher_queries,
    hold_decisions, planned_trial_ids, and batches=[{batch_id, trial_ids}].
    integrity.json binds manifest
and every evaluation-deterministic-trial-N/result.json and turn-NNN.json.
Only the existing student-only evaluate_student log format is accepted.
"""
    directory = Path(path).resolve()
    binding = json.loads((directory / "integrity.json").read_text())
    expected_kind = VALIDATION_KIND if expected_runtime is None else CUDA_VALIDATION_KIND
    if binding.get("kind") != expected_kind or not isinstance(binding.get("files"), dict):
        raise ValueError("Missing bound PEAR held-out validation evidence")
    present = {str(p.relative_to(directory)) for p in directory.rglob("*")
               if p.is_file() and p != directory / "integrity.json"}
    if set(binding["files"]) != present:
        raise ValueError("Validation artifact inventory is incomplete")
    for name, digest in binding["files"].items():
        artifact = directory / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or artifact.is_symlink()
                or bootstrap.sha256(artifact) != digest):
            raise ValueError("Held-out validation artifact checksum mismatch")
    if "manifest.json" not in binding["files"]:
        raise ValueError("Validation manifest is not bound")
    manifest = json.loads((directory / "manifest.json").read_text())
    expected_kind = _check_validation_runtime(manifest, binding, expected_runtime)
    expected = dict(kind=expected_kind, checkpoint_sha256=checkpoint_sha256,
                    backend="native_libero", split="validation", suite=config.suite,
                    task_id=config.task_id, weights_unchanged=True, source_unchanged=True,
                    optimizer_updates=0, teacher_queries=0, hold_decisions=0, complete=True)
    if any(type(manifest.get(k)) is not type(v) or manifest[k] != v
           for k, v in expected.items()):
        raise ValueError("Validation provenance/checkpoint/split differs")
    batches = manifest.get("batches")
    if not isinstance(batches, list) or not batches:
        raise ValueError("Validation requires explicit disjoint batches")
    planned = manifest.get("planned_trial_ids")
    if (not isinstance(planned, list) or not planned
            or planned != [trial for batch in batches for trial in batch["trial_ids"]]
            or manifest.get("attempted_trial_ids") != planned):
        raise ValueError("Validation batches differ from the complete declared plan")
    seen, results = set(), []
    helper = bootstrap.online_helpers()
    for batch in batches:
        trials = batch["trial_ids"]
        if (not trials or any(type(t) is not int for t in trials)
                or len(set(trials)) != len(trials) or seen.intersection(trials)
                or not set(trials) <= set(config.validation_trials)
                or set(trials).intersection(config.train_trials)
                or set(trials).intersection(config.test_trials)):
            raise ValueError("Validation starts must be distinct, held-out and disjoint")
        seen.update(trials)
        successes = 0
        for trial in trials:
            prefix = f"evaluation-deterministic-trial-{trial}"

            def read_bound(name):
                relative = f"{prefix}/{name}"
                if relative not in binding["files"]:
                    raise ValueError("Incomplete bound validation episode")
                return json.loads((directory / relative).read_text())

            record = read_bound("result.json")
            if (record.get("trial_id") != trial or record.get("actor") != "student"
                    or record.get("action_selection") != "deterministic"
                    or record.get("completed") is not True or record.get("aborted") is not False
                    or record.get("truncated") is not False
                    or record.get("execution_uncertain") is not False
                    or record.get("teacher_queries") != 0
                    or type(record.get("success")) is not bool
                    or type(record.get("executed_actions")) is not int
                    or not 1 <= record["executed_actions"] <= 220
                    or record.get("native_step_limit") != 280):
                raise ValueError("Validation episode is incomplete, assisted or incompatible")
            native, previous_after = 0, None
            for index in range(record["executed_actions"]):
                row = read_bound(f"turn-{index:03d}.json")
                before, after = row["before"], row["after"]
                if (row.get("actor") != "student"
                        or row.get("action_selection") != "deterministic"
                        or row.get("execution_status") != "confirmed"
                        or before.get("native_steps") != native
                        or before.get("native_step_limit") != 280
                        or type(row.get("done")) is not bool
                        or type(row.get("success")) is not bool
                        or row["done"] != (index == record["executed_actions"] - 1)
                        or (previous_after is not None and before != previous_after)):
                    raise ValueError("Validation action ownership/continuity differs")
                from ssr_opd.types import Observation

                helper.native_transition(
                    Observation(np.empty(0), before), Observation(np.empty(0), after),
                    row["done"], row["success"],
                )
                encode_action(np.asarray(row["executed_action"]), clip=False)
                if row.get("requested_action") != row["executed_action"]:
                    raise ValueError("Validation student action was altered before execution")
                native, previous_after = after["native_steps"], after
            if native != record.get("native_steps") or row["success"] != record["success"]:
                raise ValueError("Validation final native outcome differs")
            successes += record["success"]
            expected_turns = {f"{prefix}/turn-{i:03d}.json"
                              for i in range(record["executed_actions"])}
            present_turns = {name for name in binding["files"]
                             if name.startswith(prefix + "/turn-") and name.endswith(".json")}
            if expected_turns != present_turns:
                raise ValueError("Validation contains missing or uncounted action records")
        results.append(ValidationResult(
            1, batch["batch_id"], tuple(f"{config.suite}:task-{config.task_id}:trial-{t}"
                                      for t in trials), successes, True, 0, 0,
        ))
    expected_results = {f"evaluation-deterministic-trial-{t}/result.json" for t in planned}
    present_results = {name for name in binding["files"] if name.endswith("/result.json")}
    if expected_results != present_results:
        raise ValueError("Validation contains omitted or unplanned episodes")
    return results, dict(directory=str(directory), integrity_sha256=bootstrap.sha256(
        directory / "integrity.json"), manifest=manifest)


def make_controller(config, evidence=()):
    # Conservative reference value, not a measured teacher baseline or qualification.
    settings = HandoffConfig(**asdict(config.handoff))
    settings = replace(settings, trial_every=1, min_validation_episodes=max(
        20, settings.min_validation_episodes),
        teacher_timeout_seconds=config.teacher_timeout_seconds)
    controller = HandoffController(settings, teacher_success=1.)
    controller.activate_policy(1)
    for result in evidence:
        controller.observe_validation_result(result)
    return controller


class ArchivedControlTeacher:
    """n=1 control adapter with exact request/response bytes; no label API."""

    def __init__(self, teacher, output, deadline, max_queries):
        self.teacher, self.output, self.deadline = teacher, Path(output), deadline
        self.max_queries, self.queries = max_queries, 0
        self.last_action = self.last_macro = None

    def act(self, observation):
        self.last_action = self.last_macro = None
        if self.queries >= self.max_queries:
            raise RuntimeError("Teacher control request budget exhausted")
        remaining = self.deadline.remaining()
        payload = self.teacher.build_payload(observation, 1)
        if payload.get("n") != 1:
            raise ValueError("Handoff control must request exactly one PEAR action")
        directory = bootstrap.fresh_directory(self.output / f"teacher-{self.queries:03d}")
        control = bootstrap.online_helpers().control
        bootstrap.write_json(directory / "request.json",
                             control.audit_request(payload, self.output))
        self.teacher.client.timeout = min(self.teacher.timeout_seconds, remaining)
        request = self.teacher.client.build_request("POST", "chat/completions", json=payload)
        (directory / "request-body.json").write_bytes(request.content)
        self.deadline.remaining()
        self.queries += 1
        started = time.monotonic()
        try:
            response = self.teacher.client.send(request)
        except Exception as exc:
            bootstrap.write_json(directory / "transport-error.json", dict(
                type=type(exc).__name__, message=str(exc),
                elapsed_seconds=time.monotonic() - started,
            ))
            raise
        (directory / "response.txt").write_bytes(response.content)
        bootstrap.write_json(directory / "response-metadata.json", dict(
            status_code=response.status_code, elapsed_seconds=time.monotonic() - started,
            request_sha256=hashlib.sha256(request.content).hexdigest(),
            response_sha256=hashlib.sha256(response.content).hexdigest(), samples=1,
        ))
        response.raise_for_status()
        body = response.json()
        choices = body.get("choices")
        if (body.get("model") != self.teacher.model or not isinstance(choices, list)
                or len(choices) != 1 or choices[0].get("finish_reason") != "stop"
                or choices[0].get("index") != 0):
            raise ValueError("Teacher response model/count/finish differs from control request")
        content, source = extract_choice_action_text(choices[0])
        self.last_action, self.last_macro = decode_action(content), decode_macro_action(content)
        encode_action(self.last_action, clip=False)
        self.deadline.remaining()  # Never return an actionable result after the work deadline.
        bootstrap.write_json(directory / "parsed-action.json", dict(
            normalized=self.last_action.tolist(), raw_macro=self.last_macro,
            action_parsing=dict(version=PEAR_ACTION_PARSING_VERSION, source=source),
        ))
        return self.last_action.copy()


def make_teacher(config):
    teacher = PearTeacher(
        # PearTeacher's label capacity is >=2; every control payload below is n=1.
        config.teacher_url, config.teacher_model, config.pear_root, samples=2,
        temperature=config.teacher_temperature, timeout=config.teacher_timeout_seconds,
        max_tokens=config.teacher_max_tokens, history_turns=config.teacher_history_turns,
        reasoning_effort=config.teacher_reasoning_effort,
        control_contract=config.teacher_control_contract,
        **sampling_kwargs(config), **context_kwargs(config),
    )
    teacher.timeout_seconds = config.teacher_timeout_seconds
    return teacher


def dispatch(env, decision, teacher):
    """Only the arbiter owns the command. Teacher macros retain upstream precision."""
    values = np.asarray(decision.action, dtype=np.float64)
    encode_action(values, clip=False)
    if decision.owner == "teacher":
        if teacher.last_action is None or not np.array_equal(
            values.astype(np.float32), teacher.last_action,
        ):
            raise ValueError("Controller action differs from the archived PEAR response")
        observation, done, success = env.env.step_macro_with_actor(
            copy.deepcopy(teacher.last_macro), actor="teacher",
        )
        return env._encode(observation, terminal=done), done, success
    if decision.owner != "student":
        raise ValueError("A hold decision cannot advance the simulator")
    return execute_action(env, values, "student")


def episode(env, student, teacher, controller, output, deadline, *, max_actions=MAX_ACTIONS,
            inject_unfamiliar_after_student=False, natural_risk=None):
    helper, output = bootstrap.online_helpers(), Path(output)
    control, rng = helper.control, np.random.default_rng(0)
    identity = f"pear-handoff:TRAIN0:{uuid.uuid4().hex}"
    result = dict(trial_id=0, completed=False, success=False, truncated=False, aborted=False,
                  executed_actions=0, student_actions=0, teacher_actions=0, hold_decisions=0,
                  native_steps=0, execution_uncertain=False, risk_fixture_injected=False)
    trace, injected = [], False
    try:
        deadline.remaining()
        observation = helper.fresh_observation(env, 0)
        if observation.context["native_step_limit"] != 280:
            raise ValueError("Handoff diagnostic requires the unchanged 280-native-step horizon")
        result["native_step_limit"] = 280
        for index in range(max_actions):
            deadline.remaining()
            before = copy.deepcopy(observation)
            action, uncertainty = student.act(before.features, deterministic=True)
            injected_now = bool(inject_unfamiliar_after_student and not injected
                                and result["student_actions"] > 0)
            injected |= injected_now
            risk = natural_risk.observe(before, injected_now) if natural_risk is not None else None
            unfamiliar = risk["combined_unfamiliar"] if risk is not None else injected_now
            row = dict(index=index, observation=control.audit_observation(before, output),
                       student_action=action.tolist(), uncertainty=float(uncertainty),
                       unfamiliar=unfamiliar, injected_risk_fixture=injected_now,
                       native_steps_before=before.context["native_steps"], executed=False)
            if risk is not None:
                row["risk_inputs"] = risk
            trace.append(row)
            control.write_json(output / "trace.json", trace)
            queries_before, decision_started = teacher.queries, time.monotonic()
            decision, attempts, holds = resolve_robot_handoff(
                controller, teacher, before, action, uncertainty, unfamiliar, rng,
                episode_id=identity, observation_id=index, policy_version=1,
            )
            row.update(decision=asdict(decision), teacher_queries=teacher.queries - queries_before,
                       teacher_request_attempts=attempts, hold_decisions=holds,
                       decision_elapsed_ms=(time.monotonic() - decision_started) * 1000)
            result["hold_decisions"] += holds
            result["risk_fixture_injected"] |= injected_now
            if decision.owner == "hold":
                result.update(aborted=True, termination_reason="controller_hold")
                control.write_json(output / "trace.json", trace)
                break
            deadline.remaining()  # Includes elapsed teacher/encoding time, before every action.
            row.update(executed=None, raw_macro=(copy.deepcopy(teacher.last_macro)
                       if decision.owner == "teacher" else encode_action(
                           np.asarray(decision.action), clip=False)))
            result["execution_uncertain"] = True
            control.write_json(output / "trace.json", trace)
            observation, done, success = dispatch(env, decision, teacher)
            helper.native_transition(before, observation, done, success)
            result["execution_uncertain"] = False
            result["executed_actions"] += 1
            result[decision.owner + "_actions"] += 1
            result["native_steps"] = observation.context["native_steps"]
            row.update(executed=True, native_steps_after=result["native_steps"], done=bool(done),
                       success=bool(success), after=control.audit_observation(observation, output))
            control.write_json(output / "trace.json", trace)
            if done:
                result.update(completed=True, success=bool(success),
                              termination_reason="success" if success else "native_horizon")
                break
        else:
            result.update(truncated=True, termination_reason="diagnostic_macro_limit")
    except BaseException as exc:
        result.update(aborted=True, termination_reason="error", error=dict(
            type=type(exc).__name__, message=str(exc)))
        raise
    finally:
        active = controller.state_dict()["active_episode"]
        if active is not None:
            controller.observe_episode(result["success"], completed=result["completed"],
                                       episode_id=active, policy_version=1)
        owners = [row["decision"]["owner"] for row in trace if row.get("executed") is True]
        result["teacher_student_teacher_sequence_observed"] = any(
            owners[i] == "teacher" and "student" in owners[i + 1:j]
            for i in range(len(owners)) for j in range(i + 2, len(owners))
            if owners[j] == "teacher"
        )
        if natural_risk is not None:
            result["natural_risk_inputs"] = dict(
                version=NATURAL_RISK_VERSION,
                support_flags=sum(row["risk_inputs"]["support_unfamiliar"] for row in trace),
                confirmed_empty_close_flags=sum(row["risk_inputs"]["confirmed_empty_close"]
                                                for row in trace),
                fixture_flags=sum(row["injected_risk_fixture"] for row in trace),
                qualification_evidence=False,
            )
        control.write_json(output / "result.json", result)
        control.write_json(output / "controller-final.json", controller.state_dict())
    return result


def run(output, *, parent=None, parent_source_root=None, opd_run=None, checkpoint=None,
        overrides=None, validation=None, max_actions=MAX_ACTIONS,
        max_teacher_queries=MAX_TEACHER_QUERIES,
        wall_seconds=480, inject_unfamiliar_after_student=False, natural_risk_inputs=False):
    if (type(max_actions) is not int or not 1 <= max_actions <= MAX_ACTIONS
            or type(max_teacher_queries) is not int
            or not 1 <= max_teacher_queries <= MAX_TEACHER_QUERIES
            or type(wall_seconds) is not int or not 30 <= wall_seconds <= 600
            or type(inject_unfamiliar_after_student) is not bool
            or type(natural_risk_inputs) is not bool
            or bool(parent) == bool(opd_run)
            or (parent and (not parent_source_root or checkpoint))
            or (opd_run and (not checkpoint or parent_source_root))):
        raise ValueError("Select one frozen source and bounded 12-action/6-query/600-second budget")
    if Path(output).exists():
        raise FileExistsError("Use a fresh handoff diagnostic directory")
    deadline = opd.Deadline(wall_seconds)
    parent_data = None
    if parent:
        student, config, state, parent_data, receipt = opd.load_parent(
            parent, parent_source_root, min(120, deadline.remaining()),
        )
        digest = receipt["parent_binding"]["files"]["checkpoint.pt"]
    else:
        student, config, state, digest = opd.load_batch(opd_run, checkpoint, deadline)
        receipt = dict(opd_run=str(Path(opd_run).resolve()), checkpoint=checkpoint)
    natural_risk = (natural_risk_from_training(
        config, state, digest, parent_data=parent_data, parent_receipt=receipt,
        opd_run=opd_run, checkpoint=checkpoint,
    ) if natural_risk_inputs else None)
    config = opd.live_config(config, overrides or {})
    evidence, validation_receipt = (
        validation_results(validation, digest, config) if validation else ((), None))
    controller = make_controller(config, evidence)
    sources = source_hashes()
    output = bootstrap.fresh_directory(output)
    bootstrap.write_json(output / "manifest.json", dict(
        kind=KIND, checkpoint_sha256=digest, checkpoint_receipt=receipt,
        config=config.to_dict(), source_sha256=sources, validation=validation_receipt,
        controller_config=asdict(controller.config), initial_phase=controller.phase.value,
        teacher_baseline_reference=1., teacher_baseline_measured=False,
        max_actions=max_actions, max_teacher_queries=max_teacher_queries, wall_seconds=wall_seconds,
        risk_fixture_requested=inject_unfamiliar_after_student, manual_phase_injection=False,
        new_labels=0, optimizer_updates=0, trial_id=0, split="train", qualification_evidence=False,
        deployment_qualified=False, long_run_authorized=False,
        **({"natural_risk_inputs": natural_risk.manifest} if natural_risk is not None else {}),
    ))
    before = {key: value.clone() for key, value in student.state_dict().items()}
    env = raw_teacher = teacher = None
    error, cleanup_errors, result = None, [], None
    try:
        deadline.remaining()
        encoder = bootstrap.make_encoder(config)
        if encoder.manifest != state["encoder_manifest"]:
            raise ValueError("Live handoff encoder differs from the frozen checkpoint")
        raw_teacher = make_teacher(config)
        raw_teacher.client.timeout = min(config.teacher_timeout_seconds, deadline.remaining())
        raw_teacher.healthcheck()
        bootstrap.write_json(output / "teacher-protocol.json", dict(
            protocol=raw_teacher.request_manifest, server=raw_teacher.manifest, samples=1,
        ))
        teacher = ArchivedControlTeacher(raw_teacher, output, deadline, max_teacher_queries)
        env = opd.make_environment(config, encoder, output)
        result = episode(env, student, teacher, controller, output, deadline,
                         max_actions=max_actions,
                         inject_unfamiliar_after_student=inject_unfamiliar_after_student,
                         natural_risk=natural_risk)
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        for resource in (env, raw_teacher):
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    cleanup_errors.append(dict(type=type(exc).__name__, message=str(exc)))
        unchanged = all(torch.equal(value, student.state_dict()[key])
                        for key, value in before.items())
        sources_unchanged = sources == source_hashes()
        bootstrap.write_json(output / "summary.json", dict(
            kind=KIND, result=result, error=error, cleanup_errors=cleanup_errors,
            teacher_queries=teacher.queries if teacher else 0, new_labels=0, optimizer_updates=0,
            weights_unchanged=unchanged, source_unchanged=sources_unchanged,
            video_recordings=env.recordings if env else [],
            qualification_evidence=False, deployment_qualified=False, long_run_authorized=False,
        ))
        files = {str(path.relative_to(output)): bootstrap.sha256(path)
                 for path in sorted(output.rglob("*")) if path.is_file()}
        bootstrap.write_json(output / "integrity.json", dict(kind=KIND, files=files))
        if not unchanged or not sources_unchanged or cleanup_errors:
            raise RuntimeError("Frozen handoff integrity/cleanup failure")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parent")
    source.add_argument("--opd-run")
    parser.add_argument("--parent-source-root")
    parser.add_argument("--checkpoint")
    parser.add_argument("--teacher-overrides")
    parser.add_argument("--validation", help="Bound held-out evidence; absent means STARTUP")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-actions", type=int, default=MAX_ACTIONS)
    parser.add_argument("--max-teacher-queries", type=int, default=MAX_TEACHER_QUERIES)
    parser.add_argument("--wall-seconds", type=int, choices=range(30, 601), default=480)
    parser.add_argument("--inject-unfamiliar-after-student", action="store_true")
    parser.add_argument("--natural-risk-inputs", action="store_true",
                        help="Opt-in verified TRAIN support range and confirmed empty-close cue")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.worker:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                    *sys.argv[1:], "--worker"], start_new_session=True)
        try:
            raise SystemExit(process.wait(timeout=args.wall_seconds))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            if Path(args.output).is_dir():
                bootstrap.write_json(Path(args.output) / "watchdog-timeout.json", dict(
                    kind=KIND, completed=False, process_group_killed=True,
                    qualification_evidence=False, deployment_qualified=False,
                ))
            raise SystemExit("Hard wall limit stopped the handoff diagnostic process group")
    overrides = (json.loads(Path(args.teacher_overrides).read_text())
                 if args.teacher_overrides else {})
    run(args.output, parent=args.parent, parent_source_root=args.parent_source_root,
        opd_run=args.opd_run, checkpoint=args.checkpoint, overrides=overrides,
        validation=args.validation, max_actions=args.max_actions,
        max_teacher_queries=args.max_teacher_queries, wall_seconds=args.wall_seconds,
        inject_unfamiliar_after_student=args.inject_unfamiliar_after_student,
        natural_risk_inputs=args.natural_risk_inputs)


if __name__ == "__main__":
    main()
