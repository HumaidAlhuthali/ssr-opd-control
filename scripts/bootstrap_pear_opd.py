"""Bounded TRAIN-only PEAR corrections from an immutable demonstration warmstart.

Each invocation collects at most sixteen K=2 states under its deterministic student.
Explicit continuation preserves Adam, Torch RNG, all K2 replay and the original
eight K1 demos, with at most twelve invocations / 64 total states / 1600 OPD updates.
Offline --replay-only fits 1–100 saved-state updates without any encoder, teacher,
or environment construction; its new-label/query/action counts remain zero.
An optional fixed student prefix remains in one episode; early termination reports
the query shortfall. Replay-only updates count toward the same 400-update round cap.
The historical parent did not record Python/NumPy RNG; neither is used for action
selection or full-batch updates. Native episodes always reset between invocations.
This runner never executes a teacher sample,
recalibrates the encoder, launches cloud resources, or qualifies a handoff.
Use the CLI watchdog for a hard process-group wall limit; evaluation is separate.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ssr_opd.config import Config
from ssr_opd.diagnostic_continuation import stable_discovery, validate_optimizer
from ssr_opd.execution_history import execute_action
from ssr_opd.observation_archive import (
    load_labeled_observation,
    make_teacher_evidence,
    save_labeled_observation,
)
from ssr_opd.pear import PearTeacher, decode_action, encode_action, extract_choice_action_text
from ssr_opd.policy import Student
from ssr_opd.teacher_protocol import context_kwargs, protocol_sha256, sampling_kwargs
from ssr_opd.transition_history import raw_observation, validate_transition_context
from ssr_opd.types import TeacherTarget

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "_opd_bootstrap_helpers", ROOT / "scripts/bootstrap_pear_student.py",
)
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)
KIND = "bounded-demonstration-initialized-pear-opd-v1"
COUNTERS = ("new_labels", "teacher_queries", "student_executed_actions", "updates")
RUNNER = "scripts/bootstrap_pear_opd.py"
MAX_ROUNDS = 12
PARENT_FILES = ("manifest.json", "training-data.pt", "initial-checkpoint.pt", "checkpoint.pt",
                "update-diagnostics.json", "summary.json")
# These are the reviewed request/archive clarification and bootstrap-loader changes.
# Every other imported kernel must remain identical to the frozen parent's code.
MIGRATION_FILES = {
    "scripts/bootstrap_pear_student.py", "scripts/diagnose_teacher_control.py",
    "src/ssr_opd/pear.py", "src/ssr_opd/teacher_protocol.py",
    "src/ssr_opd/teacher_control_contract.py", "src/ssr_opd/observation_archive.py",
}
# Exact, jointly reviewed provider-response repair from frozen bootstrap-opd-code-v3.
# No model, encoder, action units, optimizer or request protocol migration is allowed.
# Every parser-related change must match this complete three-file repair.
REVIEWED_PARSER_SOURCE_MIGRATION = {
    "src/ssr_opd/pear.py": dict(
        before="89aa9324b9f84ff8f215912be63b0292b05125d86e4355717b616a730429948e",
        after="24dc560420542af31fd495445dbf2183eef6070d232650c7abf5d3f0116c2314"),
    "src/ssr_opd/observation_archive.py": dict(
        before="7df6b6d8ed72e7b67c9cb470c0efa9803bbdea10d7fd2832dae9477e1ee1f2b6",
        after="025905007ee1bf6ee75cb96fd2ee58470c7d1af6ccde7030f895a0a04e73727e"),
    "scripts/diagnose_teacher_control.py": dict(
        before="b435a39b023e711f3be135195b44706179bc95dd56af3e488f287a00af2d5643",
        after="d84af320fe6a5bb1e80ff05cb4cceea9dffc76c0246ed2dbbf350d43f3e55b1d"),
}
# This helper adds an explicit gain only for newly initialized warmstarts. A
# continuation loads its old actor/calibration under the parent's frozen loader;
# it never calls fit_student or applies the new transform to an existing actor.
# The default-gain control reproduced every historical model tensor after 400 steps.
REVIEWED_BOOTSTRAP_SOURCE_MIGRATION = {
    "scripts/bootstrap_pear_student.py": dict(
        before="434d5829a05ddf3654fc781f11d105fb28b22aa29589be3b2a1da4272a89f078",
        after="f6135e18438ffaef31789b88fcd18dfa10fe888d1d434dff215a1eaea70b45b3"),
}
# This is a sampler change, not a parser-only repair. It needs a separately pinned
# receipt and the completed, immutable one-POST diagnostic; generic overrides stay closed.
REVIEWED_THINKING_SOURCE_MIGRATION = {
    "src/ssr_opd/config.py": dict(
        before="2f74f0a7456700f7491b1de74974cc8d3d211db55b6a994f998390a66e8f7f2e",
        after="5d986b22ba1fcc55f00d2146dfef662a8aa61b7a3c007d1b3a215b4e25cd63ce"),
    "src/ssr_opd/pear.py": dict(
        before="24dc560420542af31fd495445dbf2183eef6070d232650c7abf5d3f0116c2314",
        after="53a40610a73ab8b34c73be8e21775853ae6f0f8fa917ef00fb375c6183baf935"),
    "src/ssr_opd/teacher_protocol.py": dict(
        before="542feeeac20bb48e9443f11d49fac7fd19635353a87f16f2e5ee6c57aea2f975",
        after="fa3ccb8f4ebe6942ad7734aa5d591369de0f23ff7d39f4c3cc52dd9d642c7d02"),
}
THINKING_DIAGNOSTIC_SHA256 = "f2ea22ea5e80e18645a19cd09fcf4e264958f120e68ed0ff5cae7e29298d8045"
THINKING_TRANSITION_KIND = "reviewed-pear-thinking-budget-none-to-6000-v1"
OVERRIDES = {
    "teacher_url", "teacher_model", "teacher_tokenizer_snapshot", "teacher_tokenizer_python",
    "teacher_timeout_seconds", "teacher_max_tokens", "teacher_temperature", "teacher_top_p",
    "teacher_top_k", "teacher_repetition_penalty", "teacher_enable_thinking",
    "teacher_preserve_thinking", "teacher_reasoning_effort", "teacher_control_contract",
    "teacher_context_limit",
}


def source_hashes():
    paths = set(bootstrap.SOURCE_FILES) | MIGRATION_FILES | {
        str(path.relative_to(ROOT)) for path in (ROOT / "src/ssr_opd").glob("*.py")
    } | {"scripts/bootstrap_pear_opd.py"}
    return {name: bootstrap.sha256(ROOT / name) for name in sorted(paths)}


def verify_source_migration(frozen_root):
    frozen_root = Path(frozen_root).resolve()
    snapshot = json.loads((frozen_root / "snapshot-manifest.json").read_text())
    old = snapshot["files"]
    for name, digest in old.items():
        path = frozen_root / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink()
                or bootstrap.sha256(path) != digest):
            raise ValueError(f"Frozen parent source checksum mismatch: {name}")
    current = source_hashes()
    changed = {}
    for name, digest in current.items():
        if name == "scripts/bootstrap_pear_opd.py":
            continue
        if name not in old:
            raise ValueError(f"Runtime source missing from parent snapshot: {name}")
        if old[name] != digest:
            if name not in MIGRATION_FILES:
                raise ValueError(f"Unreviewed runtime/kernel source migration: {name}")
            changed[name] = dict(parent_sha256=old[name], current_sha256=digest)
    return dict(parent_source_root=str(frozen_root),
                parent_snapshot_sha256=bootstrap.sha256(frozen_root / "snapshot-manifest.json"),
                changed_files=changed, source_sha256=current)


def frozen_parent_validation(parent, frozen_root, timeout):
    """Run the parent's own complete validator with only its frozen Python sources."""
    program = """
import importlib.util,json,sys
from pathlib import Path
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'src'))
spec=importlib.util.spec_from_file_location('_frozen_parent',root/'scripts/bootstrap_pear_student.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
student,config,state,digest=m.load_run(sys.argv[2])
from ssr_opd.teacher_protocol import configured_manifest
print(json.dumps(dict(checkpoint_sha256=digest,source_sha256=state['source_sha256'],
 input_calibration=state['input_calibration'],model_spec=state['model_spec'],
 parent_configured_teacher_protocol=configured_manifest(config,require_explicit=True))))
"""
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", program, str(frozen_root), str(parent)],
        capture_output=True, text=True, check=True, timeout=timeout, env=environment,
    )
    return json.loads(result.stdout)


def load_parent(parent, frozen_root, timeout=120):
    migration = verify_source_migration(frozen_root)
    parent, binding = bootstrap.verify_directory(parent, PARENT_FILES)
    frozen = frozen_parent_validation(parent, Path(frozen_root).resolve(), timeout)
    state = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=True)
    data = torch.load(parent / "training-data.pt", map_location="cpu", weights_only=True)
    if (frozen["checkpoint_sha256"] != binding["files"]["checkpoint.pt"]
            or frozen["source_sha256"] != state["source_sha256"]
            or frozen["input_calibration"] != state["input_calibration"]
            or frozen["model_spec"] != state["model_spec"]):
        raise ValueError("Frozen parent validation receipt disagrees with bound checkpoint")
    for name, digest in state["source_sha256"].items():
        if bootstrap.sha256(Path(frozen_root) / name) != digest:
            raise ValueError("Parent checkpoint differs from its frozen source snapshot")
    config = Config(**state["config"])
    bootstrap.validate_config(config)
    bootstrap.validate_encoder(state["encoder_manifest"])
    bootstrap.validate_feature_tensors(data)
    student = Student(**state["model_spec"]).cpu()
    student.load_state_dict(state["model"], strict=True)
    student.input_normalizer.calibration_metadata = copy.deepcopy(state["input_calibration"])
    if (state["input_calibration"].get("training_trial_ids") != [0]
            or state["input_calibration"].get("production_calibration_eligible") is not False
            or state.get("qualification_evidence") is not False
            or state.get("long_run_authorized") is not False):
        raise ValueError("Single-demo parent must remain ineligible for production")
    student.eval()
    # Recheck immutable files after the subprocess, before accepting the model.
    bootstrap.verify_directory(parent, PARENT_FILES)
    return student, config, state, data, dict(
        parent=str(parent), parent_binding=binding, **migration,
        parent_validation=frozen,
        parent_configured_teacher_protocol=frozen["parent_configured_teacher_protocol"],
    )


def live_config(parent, overrides):
    if set(overrides) - OVERRIDES:
        raise ValueError("Only reviewed teacher endpoint/sampling/context overrides are allowed")
    values = parent.to_dict()
    values.update(overrides, teacher_samples=2)
    config = Config(**values)
    bootstrap.validate_config(config)
    if config.teacher_history_turns != 0 or config.teacher_context_mode != "one_transition":
        raise ValueError("Corrections require one confirmed visual transition, without reasoning")
    return config


def _pinned_json(path, digest):
    path = Path(path)
    if (path.is_symlink() or not isinstance(digest, str) or len(digest) != 64
            or bootstrap.sha256(path) != digest):
        raise ValueError("Thinking-budget evidence checksum mismatch")
    return json.loads(path.read_text())


def _pinned_inventory(root, name, digest):
    root = Path(root)
    binding = _pinned_json(root / name, digest)
    for relative, expected in binding["files"].items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("Thinking-budget evidence path escapes its root")
        path = root / relative
        if path.is_symlink() or bootstrap.sha256(path) != expected:
            raise ValueError("Thinking-budget evidence inventory changed")
    return binding


def read_thinking_transition(reference):
    """Validate an explicit receipt; no discovery, inference, or training here.

    The receipt pins full source maps, the parent binding, config hashes and both
    request contracts. Diagnostic paths name immutable run/preparation/audit roots.
    The diagnostic response is never turned into a replay label.
    """
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise ValueError("Thinking-budget transition needs its receipt path and SHA256")
    receipt = _pinned_json(reference["path"], reference["sha256"])
    if set(receipt) != {
        "kind", "parent", "source_before", "source_after", "config_before_sha256",
        "config_after_sha256", "protocol_before", "protocol_after", "diagnostic",
    } or receipt["kind"] != THINKING_TRANSITION_KIND:
        raise ValueError("Unknown thinking-budget transition receipt")
    diagnostic = receipt["diagnostic"]
    if set(diagnostic) != {"audit_root", "run_root", "preparation_root"}:
        raise ValueError("Thinking-budget diagnostic needs all three immutable roots")
    audit, run, prep = (Path(diagnostic[key]) for key in (
        "audit_root", "run_root", "preparation_root"))
    proof = _pinned_json(audit / "transition-evidence.json", THINKING_DIAGNOSTIC_SHA256)
    _pinned_inventory(run, "integrity.json", proof["diagnostic_integrity_sha256"])
    _pinned_inventory(prep, "preparation-integrity.json", proof["preparation_integrity_sha256"])
    summary = _pinned_json(run / "summary.json", proof["summary_sha256"])
    request = _pinned_json(run / "request-body.json", proof["request_sha256"])
    response = _pinned_json(run / "response.bin", proof["response_sha256"])
    baseline = _pinned_json(prep / "baseline-request.json", proof["baseline_request_sha256"])
    _pinned_json(prep / "request-binding.json", proof["request_binding_sha256"])
    _pinned_json(prep / "server-binding/server-manifest.json", proof["server_manifest_sha256"])
    before, after = receipt["protocol_before"], receipt["protocol_after"]
    if ("thinking_token_budget" in before or after != dict(before, thinking_token_budget=6000)
            or "thinking_token_budget" in baseline
            or request != dict(baseline, thinking_token_budget=6000)
            or baseline.get("n") != 2 or baseline.get("max_tokens") != 7000
            or baseline.get("chat_template_kwargs", {}).get("enable_thinking") is not True
            or any(before.get(key) != value for key, value in baseline.items()
                   if key not in ("n", "messages"))):
        raise ValueError("Thinking-budget transition changes more than absent-to-6000")
    if (not summary.get("completed") or not summary.get("whole_k2_parse_valid")
            or summary.get("started_http_posts") != 1 or summary.get("http", {}).get(
                "status_code") != 200 or not summary.get("source_unchanged")
            or any(summary.get(key) != 0 for key in (
                "native_actions", "optimizer_updates", "imported_training_labels"))
            or response.get("model") != before["model"]
            or receipt["parent"]["integrity_sha256"]
            != proof["source_recorded_state"]["run_integrity_sha256"]
            or receipt["parent"]["snapshot_sha256"] != proof["source_snapshot_sha256"]):
        raise ValueError("Thinking-budget diagnostic or parent evidence differs")
    choices = response.get("choices", [])
    if (len(choices) != 2 or any(type(choice.get("index")) is not int for choice in choices)
            or sorted(choice["index"] for choice in choices) != [0, 1]):
        raise ValueError("Thinking-budget diagnostic requires the entire indexed K2 response")
    for choice in choices:
        text, source = extract_choice_action_text(choice)
        decode_action(text)
        if source != "content":
            raise ValueError("Reviewed thinking-budget diagnostic requires completed content")
    return receipt


def thinking_parent_binding(prior):
    return {key: prior[key] for key in (
        "checkpoint_sha256", "integrity_sha256", "batch_integrity_sha256", "counters",
        "lineage_counters", "round_index",
    )} | {"snapshot_sha256": prior["source_migration"]["snapshot_sha256"]}


def thinking_transition_config(parent, prior, receipt):
    if (parent.teacher_thinking_token_budget is not None
            or prior["teacher_protocol"] != receipt["protocol_before"]
            or thinking_parent_binding(prior) != receipt["parent"]
            or protocol_sha256(parent.to_dict()) != receipt["config_before_sha256"]):
        raise ValueError("Thinking-budget transition is repeated or has the wrong parent")
    config = Config(**dict(parent.to_dict(), teacher_thinking_token_budget=6000))
    if protocol_sha256(config.to_dict()) != receipt["config_after_sha256"]:
        raise ValueError("Thinking-budget transition changes another configuration field")
    bootstrap.validate_config(config)
    return config


def validate_trial_ids(config, trial_ids):
    if (not isinstance(trial_ids, (tuple, list)) or not 1 <= len(trial_ids) <= 3
            or any(type(trial) is not int for trial in trial_ids)
            or len(set(trial_ids)) != len(trial_ids)
            or not set(trial_ids) <= set(config.train_trials)
            or set(trial_ids).intersection(config.validation_trials)
            or set(trial_ids).intersection(config.test_trials)):
        raise ValueError("Select 1–3 distinct TRAIN starts, disjoint from validation and test")
    return list(trial_ids)


def state_mean_nll(student, data, rows):
    """Uniform over unique states; average K inside each new state's loss."""
    total = -student.distribution(data["features"]).log_prob(data["actions"]).sum()
    if rows:
        features = torch.stack([row["features"] for row in rows])
        samples = torch.stack([row["samples"] for row in rows])
        # HybridActionMixture uses leading sample dimensions: [K, states, action].
        per_state = -student.distribution(features).log_prob(samples.transpose(0, 1)).mean(0)
        if per_state.shape != (len(rows),):
            raise ValueError("Unexpected sample likelihood shape")
        total = total + per_state.sum()
    loss = total / (8 + len(rows))
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite replay objective")
    return loss


class Deadline:
    def __init__(self, seconds):
        if type(seconds) not in (int, float) or not 30 <= seconds <= 1200:
            raise ValueError("Wall limit must be between 30 and 1200 seconds")
        self.ends = time.monotonic() + seconds - 15  # leave bounded finalization time

    def remaining(self):
        remaining = self.ends - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Bounded OPD work deadline reached")
        return remaining


def make_teacher(config):
    return PearTeacher(
        config.teacher_url, config.teacher_model, config.pear_root, samples=2,
        temperature=config.teacher_temperature, timeout=config.teacher_timeout_seconds,
        max_tokens=config.teacher_max_tokens, history_turns=config.teacher_history_turns,
        reasoning_effort=config.teacher_reasoning_effort,
        control_contract=config.teacher_control_contract,
        **sampling_kwargs(config), **context_kwargs(config),
    )


def make_environment(config, encoder, output):
    helper = bootstrap.online_helpers()
    raw = helper.PearLibero(
        config.pear_root, config.simulator_python, config.suite, config.task_id,
        record_dir=str(output / "videos"), teacher_context_mode="one_transition",
        action_contract="upstream",
    )
    return helper.DiagnosticEnvironment(raw, encoder, output / "videos")


def bind_files(directory):
    files = {str(path.relative_to(directory)): bootstrap.sha256(path)
             for path in sorted(directory.rglob("*")) if path.is_file()
             and path != directory / "integrity.json"}
    bootstrap.write_json(directory / "integrity.json", dict(kind=KIND, files=files))


def save_batch(output, name, student, optimizer, parent_state, data, rows, counters, provenance):
    directory = bootstrap.fresh_directory(output / name)
    state = dict(
        kind=KIND, model=student.state_dict(), optimizer=optimizer.state_dict(),
        model_spec=parent_state["model_spec"], config=provenance["config"],
        encoder_manifest=parent_state["encoder_manifest"],
        input_calibration=copy.deepcopy(student.input_normalizer.calibration_metadata),
        parent_offline_updates=parent_state["offline_updates"], **counters,
        semantic_gain=parent_state.get("semantic_gain", 1.0),
        total_labels=8 + counters["new_labels"], unique_demonstration_actions=8,
        teacher_samples_per_new_state=2, demonstration_samples_per_state=1,
        rng_state=torch.get_rng_state(), provenance=provenance,
        qualification_evidence=False, long_run_authorized=False,
    )
    if "continuation_parent" in provenance:
        prior = provenance["continuation_parent"]
        delta = {key: counters[key] - prior["counters"][key] for key in COUNTERS}
        state.update(continuation_version=2, continuation=dict(
            round_index=prior["round_index"] + 1, round_counters=delta,
            lineage_counters={key: prior["lineage_counters"][key] + delta[key]
                              for key in COUNTERS},
            physical_reset=not provenance.get("replay_only", False),
            prefix_actions=provenance.get("executed_prefix_actions", 0),
            replay_updates=provenance.get("replay_updates_completed", 0),
            rng_scope="Torch CPU retained; historical Python/NumPy RNG was not recorded; "
                      "deterministic actions and full-batch updates use neither stream",
        ))
    bootstrap.save_torch(directory / "checkpoint.pt", state)
    bootstrap.save_torch(directory / "data.pt", dict(demonstrations=data, corrections=rows))
    bootstrap.write_json(directory / "manifest.json", dict(
        kind=KIND, **counters, unique_training_states=8 + len(rows),
        checkpoint_complete=True, qualification_evidence=False, long_run_authorized=False,
    ))
    bind_files(directory)
    return directory


def update_steps(student, optimizer, data, rows, count, counters, deadline, diagnostics,
                 provenance, *, replay_only=False):
    student.train()
    for _ in range(count):
        deadline.remaining()
        optimizer.zero_grad(set_to_none=True)
        loss = state_mean_nll(student, data, rows)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        counters["updates"] += 1
        if replay_only:
            provenance["replay_updates_completed"] += 1
        diagnostics.append(dict(update=counters["updates"], loss=float(loss.detach()),
                                gradient_norm=float(norm), replay_only=replay_only))


def execute_prefix(env, student, output, count, trial, run_id, counters, provenance, deadline):
    """One declared, student-only unlabelled prefix; never retry a terminated episode."""
    helper = bootstrap.online_helpers()
    control, trace = helper.control, []
    observation = helper.fresh_observation(env, trial)
    for step in range(count):
        deadline.remaining()
        before = copy.deepcopy(observation)
        directory = bootstrap.fresh_directory(output / f"prefix-{step:03d}")
        requested, _ = student.act(before.features, deterministic=True)
        encode_action(requested, clip=False)
        bootstrap.write_json(directory / "observation-before.json",
                             control.audit_observation(before, output))
        record = dict(uid=f"{run_id}:episode-0:step-{step}", trial_id=trial, actor="student",
                      policy_version=counters["updates"], action_selection="deterministic",
                      executed_action=requested.tolist(), teacher_executed=False,
                      teacher_query_started=False, label_validated=False,
                      execution_status="submitted_awaiting_confirmation")
        trace.append(record)
        control.write_json(output / "prefix-trace.json", trace)
        deadline.remaining()
        observation, done, success = execute_action(env, requested, "student")
        counters["student_executed_actions"] += 1
        provenance["executed_prefix_actions"] += 1
        record.update(execution_status="confirmed", done=bool(done), success=bool(success))
        control.write_json(output / "prefix-trace.json", trace)
        bootstrap.write_json(directory / "observation-after.json",
                             control.audit_observation(observation, output))
        helper.native_transition(before, observation, done, success)
        if done:
            raise ValueError("Fixed student prefix reached native termination; no label requested")
    return observation


def run(parent, frozen_root, output, overrides=None, labels=16, updates_per_batch=100,
        wall_seconds=1200, parent_checkpoint_sha256=None, trial_ids=(0,), *,
        continue_run=None, continue_checkpoint=None, continue_source_root=None,
        continue_checkpoint_sha256=None, replay_updates=0, label_start_action=0,
        replay_only=False, thinking_transition=None):
    transition = read_thinking_transition(thinking_transition) if thinking_transition else None
    if transition and (continue_run is None or replay_only or replay_updates or overrides):
        raise ValueError("Thinking-budget migration requires fresh continuation without prefit "
                         "or generic overrides")
    if (type(replay_only) is not bool or (replay_only and (continue_run is None
            or labels != 0 or label_start_action != 0
            or type(replay_updates) is not int or not 1 <= replay_updates <= 100))):
        raise ValueError("Offline replay requires pinned continuation, zero labels/prefix, "
                         "and 1–100 replay updates")
    if (type(labels) is not int or not (0 if replay_only else 1) <= labels <= 16
            or type(updates_per_batch) is not int or not 1 <= updates_per_batch <= 100
            or type(replay_updates) is not int or not 0 <= replay_updates <= 100
            or type(label_start_action) is not int or not 0 <= label_start_action <= 8
            or math.ceil(labels / 4) * updates_per_batch + replay_updates > 400):
        raise ValueError("At most 16 new states / 100 updates per four-state batch are allowed")
    if Path(output).exists():
        raise FileExistsError("Use a fresh OPD probe directory")
    deadline = Deadline(wall_seconds)
    continuing = continue_run is not None
    if continuing:
        if parent or frozen_root or parent_checkpoint_sha256:
            raise ValueError("Choose either warmstart or pinned OPD continuation")
        student, parent_config, state, replay, receipt = load_opd_parent(
            continue_run, continue_checkpoint, continue_source_root,
            continue_checkpoint_sha256, deadline,
            **({"thinking_transition": thinking_transition} if transition else {}),
        )
        data, rows = replay["demonstrations"], replay["corrections"]
        counters = {key: state[key] for key in COUNTERS}
        prior = receipt["continuation_parent"]
        if (prior["round_index"] >= MAX_ROUNDS
                or 8 + prior["lineage_counters"]["new_labels"] + labels > 64
                or prior["lineage_counters"]["updates"]
                + math.ceil(labels / 4) * updates_per_batch + replay_updates > 1600):
            raise ValueError("Continuation exceeds twelve invocations / 64 total states / "
                             "1600 updates")
        optimizer = validate_optimizer(
            student, state["optimizer"], state["updates"], parent_config.learning_rate,
        ).optimizer
        torch.Generator().set_state(state["rng_state"])
        state = dict(state, offline_updates=state["parent_offline_updates"],
                     demonstration_provenance=state["provenance"]["demonstration_provenance"])
    else:
        if replay_updates or label_start_action:
            raise ValueError("Replay fitting and fixed unlabelled prefixes require continuation")
        if any(value is not None for value in (
            continue_checkpoint, continue_source_root, continue_checkpoint_sha256,
        )):
            raise ValueError("Continuation needs all explicit parent pins")
        student, parent_config, state, data, receipt = load_parent(
            parent, frozen_root, timeout=min(120, deadline.remaining()),
        )
        torch.manual_seed(parent_config.seed)
        optimizer = torch.optim.Adam(student.parameters(), lr=parent_config.learning_rate)
        rows, counters = [], dict.fromkeys(COUNTERS, 0)
    if (parent_checkpoint_sha256 is not None
            and receipt["parent_binding"]["files"]["checkpoint.pt"] != parent_checkpoint_sha256):
        raise ValueError("Parent checkpoint differs from explicitly pinned warmstart SHA256")
    config = live_config(parent_config, overrides or {})
    if transition:
        config = thinking_transition_config(parent_config, prior, transition)
    elif continuing and config.to_dict() != parent_config.to_dict():
        raise ValueError("Continuation cannot change the teacher protocol or model configuration")
    trial_ids = validate_trial_ids(config, trial_ids)
    if replay_only:
        trial_ids = []  # No new training start is visited in this offline invocation.
    torch.set_num_threads(1)
    if continuing:
        torch.set_rng_state(state["rng_state"])
    output = bootstrap.fresh_directory(output)
    if transition:
        copied = output / "thinking-budget-transition.json"
        shutil.copyfile(thinking_transition["path"], copied)
        thinking_transition = dict(path=str(copied.resolve()), sha256=thinking_transition["sha256"])
        if read_thinking_transition(thinking_transition) != transition:
            raise ValueError("Thinking-budget receipt changed during initialization")
    if continuing:
        # Copy bytes, never rewrite records or alias mutable parent files with hardlinks.
        shutil.copytree(Path(continue_run) / "archive", output / "archive")
    trace = []
    initial_counters = counters.copy()
    provenance = dict(
        kind=KIND, **receipt, config=config.to_dict(), overrides=overrides or {},
        explicitly_pinned_parent_checkpoint_sha256=parent_checkpoint_sha256,
        parent_config=parent_config.to_dict(), planned_labels=labels, samples_per_new_state=2,
        label_batch=4, updates_per_batch=updates_per_batch,
        planned_updates=math.ceil(labels / 4) * updates_per_batch + replay_updates,
        wall_seconds=wall_seconds,
        action_selection="deterministic", training_trial_ids=trial_ids,
        planned_trial_ids=trial_ids, calibration_training_trial_ids=[0],
        optimizer_initialization=("retained exact Adam moments and cumulative steps" if continuing
                                  else "fresh Adam; parent warmstart optimizer is not inherited"),
        replay_objective=("mean over unique states of within-state mean sample "
                          "negative log likelihood"),
        calibration="inherited unchanged from eight TRAIN0 demonstration observations",
        demonstration_provenance=state["demonstration_provenance"],
        qualification_evidence=False, long_run_authorized=False,
    )
    if continuing:
        provenance.update(new_teacher_protocol=prior["teacher_protocol"],
                          teacher_server_manifest=prior["teacher_server"],
                          teacher_server_identity=stable_discovery(prior["teacher_server"]),
                          replay_updates=replay_updates, replay_updates_completed=0,
                          label_start_action=label_start_action, executed_prefix_actions=0)
    if transition:
        provenance.update(thinking_budget_transition=thinking_transition,
                          new_teacher_protocol=transition["protocol_after"],
                          teacher_server_check="pending_live_check",
                          sampler_lineage="inherited rows retain original request contracts; "
                                          "new rows use explicit thinking_token_budget=6000",
                          diagnostic_labels_imported=0)
    if replay_only:
        provenance.update(replay_only=True, teacher_server_check="inherited_no_live_check",
                          teacher_weight_lineage=copy.deepcopy(
                              state["provenance"].get("teacher_weight_lineage")))
    bootstrap.write_json(output / "initialization.json", provenance)
    save_batch(output, "initial", student, optimizer, state, data, rows, counters, provenance)
    teacher, env, error, cleanup_errors = None, None, None, []
    last_checkpoint, diagnostics, episodes = "initial", [], []
    targeted_episode_ended = False
    try:
        deadline.remaining()
        if replay_updates:
            update_steps(student, optimizer, data, rows, replay_updates, counters, deadline,
                         diagnostics, provenance, replay_only=True)
            last_checkpoint = "replay-000"
            save_batch(output, last_checkpoint, student, optimizer, state, data, rows,
                       counters, provenance)
        if replay_only:
            bootstrap.write_json(output / "manifest.json", provenance)
        else:
            helper = bootstrap.online_helpers()
            control = helper.control
            encoder = bootstrap.make_encoder(config)
            if encoder.manifest != state["encoder_manifest"]:
                raise ValueError("Live encoder differs from immutable parent")
            teacher = make_teacher(config)
            teacher.client.timeout = min(config.teacher_timeout_seconds, deadline.remaining())
            teacher.healthcheck()
            if continuing and (teacher.request_manifest != provenance["new_teacher_protocol"]
                               or stable_discovery(teacher.manifest)
                               != stable_discovery(prior["teacher_server"])):
                raise ValueError("Continuation teacher protocol/server "
                                 "differs from the pinned parent")
            if transition:
                provenance["teacher_server_check"] = "live_checked"
            correction_model = teacher.request_manifest["prompt_budget"]["model_id"]
            correction_precision = {
                "mit-han-lab/Qwen3.8-27B-PEAR": "BF16",
                "mit-han-lab/Qwen3.8-27B-PEAR-NVFP4": "NVFP4",
            }.get(correction_model, "unknown")
            provenance.update(
                new_teacher_protocol=teacher.request_manifest,
                teacher_server_manifest=teacher.manifest,
                teacher_weight_lineage=dict(
                    demonstration=dict(model=state["demonstration_provenance"]["source_model_id"],
                                       revision=state["demonstration_provenance"]["source_revision"],
                                       precision=state["demonstration_provenance"]["source_precision"]),
                    corrections=dict(model=correction_model, precision=correction_precision,
                                     revision=teacher.request_manifest["prompt_budget"]["revision"],
                                     server=teacher.manifest),
                    serving_weight_attestation=("server model metadata and pinned tokenizer; "
                                               "not weight checksums"),
                ),
            )
            if continuing:
                provenance["teacher_server_identity"] = stable_discovery(teacher.manifest)
            bootstrap.write_json(output / "manifest.json", provenance)
            env = make_environment(config, encoder, output)
            if continuing:
                torch.set_rng_state(state["rng_state"])
            observation, episode, episode_step = None, -1, 0
            run_id = uuid.uuid4().hex
            if label_start_action:
                student.eval()
                trial, episode, episode_step = trial_ids[0], 0, label_start_action
                observation = execute_prefix(
                    env, student, output, label_start_action, trial, run_id,
                    counters, provenance, deadline)
                episodes.append(dict(episode=0, trial_id=trial, completed=False, success=False,
                                     executed_actions=label_start_action))
            settings = control.Settings()
            for batch in range(math.ceil(labels / 4)):
                student.eval()
                for _ in range(min(4, labels - (counters["new_labels"]
                                                - initial_counters["new_labels"]))):
                    deadline.remaining()
                    if observation is None:
                        episode += 1
                        episode_step = 0
                        trial = trial_ids[episode % len(trial_ids)]
                        observation = helper.fresh_observation(env, trial)
                        episodes.append(dict(episode=episode, trial_id=trial, completed=False,
                                             success=False, executed_actions=0))
                    before = copy.deepcopy(observation)
                    directory = bootstrap.fresh_directory(output / f"label-{len(rows):03d}")
                    payload = teacher.build_payload(before, 2)
                    bootstrap.write_json(directory / "request.json",
                                         control.audit_request(payload, output))
                    bootstrap.write_json(directory / "observation-before.json",
                                         control.audit_observation(before, output))
                    bootstrap.save_torch(directory / "features.pt",
                                         torch.from_numpy(before.features.copy()))
                    requested, _ = student.act(before.features, deterministic=True)
                    encode_action(requested, clip=False)  # validate finite upstream macro
                    uid = f"{run_id}:episode-{episode}:step-{episode_step}"
                    record = dict(uid=uid, actor="student", trial_id=trial, batch=batch,
                                  policy_version=counters["updates"],
                                  action_selection="deterministic",
                                  executed_action=requested.tolist(), teacher_executed=False,
                                  execution_status="submitted_awaiting_confirmation")
                    trace.append(record)
                    control.write_json(output / "trace.json", trace)
                    deadline.remaining()
                    observation, done, success = execute_action(env, requested, "student")
                    counters["student_executed_actions"] += 1
                    episodes[-1]["executed_actions"] += 1
                    record.update(execution_status="confirmed", done=bool(done),
                                  success=bool(success))
                    control.write_json(output / "trace.json", trace)
                    bootstrap.write_json(directory / "observation-after.json",
                                         control.audit_observation(observation, output))
                    helper.native_transition(before, observation, done, success)
                    teacher.client.timeout = min(
                        config.teacher_timeout_seconds, deadline.remaining())
                    counters["teacher_queries"] += 1
                    record["teacher_query_started"] = True
                    control.write_json(output / "trace.json", trace)
                    actions, body = control.request_actions(teacher, payload, directory)
                    if actions.shape != (2, 7) or not np.isfinite(actions).all():
                        raise ValueError("Every new state must retain "
                                         "exactly two finite PEAR samples")
                    metadata = dict(
                        behavior="student", policy_version=counters["updates"], iteration=batch,
                        episode_id=f"{run_id}:episode-{episode}", trial_id=trial, step=episode_step,
                        suite=config.suite, task_id=config.task_id,
                        teacher_model=config.teacher_model,
                        teacher_samples=2, teacher_temperature=config.teacher_temperature,
                        teacher_context_mode="one_transition",
                        teacher_context_sha256=protocol_sha256(teacher.request_manifest),
                        robot_action_contract="upstream", executed_action=requested.tolist(),
                        action_selection="deterministic", success_after=bool(success),
                        native_steps_after=observation.context["native_steps"],
                        teacher_request_id=body.get("id"),
                    )
                    target = TeacherTarget("samples", actions)
                    archived = save_labeled_observation(
                        output / "archive", uid, before, target, metadata,
                        teacher_evidence=make_teacher_evidence(
                            uid, before, payload, (directory / "response.txt").read_bytes(),
                            json.loads((directory / "response-metadata.json").read_text()),
                            teacher.request_manifest,
                            dict(system=teacher.template, environment=teacher.environment),
                            asdict(settings),
                        ),
                    )
                    rows.append(dict(uid=uid, features=torch.from_numpy(before.features.copy()),
                                     samples=torch.from_numpy(actions.copy()), metadata=metadata,
                                     archive_record=str(archived["record"].relative_to(output)),
                                     record_sha256=archived["record_sha256"]))
                    counters["new_labels"] += 1
                    record.update(label_validated=True, record_sha256=archived["record_sha256"])
                    control.write_json(output / "trace.json", trace)
                    print(json.dumps(dict(event="bounded_pear_correction", **counters)), flush=True)
                    episode_step += 1
                    if done:
                        episodes[-1].update(completed=True, success=bool(success))
                        observation = None
                        if (label_start_action
                                and counters["new_labels"]
                                - initial_counters["new_labels"] < labels):
                            targeted_episode_ended = True
                            break  # Fit the valid shorter batch, but never reset to fill the quota.
                update_steps(student, optimizer, data, rows, updates_per_batch, counters, deadline,
                             diagnostics, provenance)
                if source_hashes() != receipt["source_sha256"]:
                    raise ValueError("Runtime source changed during bounded OPD")
                last_checkpoint = f"batch-{batch + 1:03d}"
                save_batch(output, last_checkpoint, student, optimizer, state, data, rows,
                           counters, provenance)
                print(json.dumps(dict(event="bounded_pear_batch_saved", batch=batch + 1,
                                      **counters)), flush=True)
                if targeted_episode_ended:
                    break
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        if error is not None:
            last_checkpoint = "interrupted"
            save_batch(output, last_checkpoint, student, optimizer, state, data, rows,
                       counters, provenance)
        for resource in (env, teacher):
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    cleanup_errors.append(dict(type=type(exc).__name__, message=str(exc)))
        bootstrap.write_json(output / "update-diagnostics.json", diagnostics)
        sources_unchanged = source_hashes() == receipt["source_sha256"]
        bootstrap.write_json(output / "summary.json", dict(
            kind=KIND, **counters, inherited_unique_labels=8 + initial_counters["new_labels"],
            total_unique_labels=8 + len(rows),
            planned_trial_ids=trial_ids,
            observed_trial_ids=sorted({row["metadata"]["trial_id"] for row in rows}),
            validated_teacher_sample_actions=2 * len(rows),
            requested_teacher_sample_actions=2 * counters["teacher_queries"],
            teacher_executed_actions=0,
            completed=error is None and not cleanup_errors and sources_unchanged
            and counters["new_labels"] - initial_counters["new_labels"] == labels,
            error=error, cleanup_errors=cleanup_errors,
            last_checkpoint=last_checkpoint, episodes=episodes,
            source_unchanged=sources_unchanged,
            task_success_measured=False, qualification_evidence=False, long_run_authorized=False,
            label_budget_shortfall=labels - (counters["new_labels"]
                                            - initial_counters["new_labels"]),
            targeted_episode_ended=targeted_episode_ended,
            **(dict(replay_only=True, teacher_server_check="inherited_no_live_check")
               if replay_only else {}),
            **(dict(continuation_version=2, round_index=prior["round_index"] + 1,
                    round_counters={key: counters[key] - initial_counters[key]
                                    for key in COUNTERS},
                    lineage_counters={key: prior["lineage_counters"][key] + counters[key]
                                      - initial_counters[key] for key in COUNTERS})
               if continuing else {}),
        ))
        bind_files(output)
    if cleanup_errors or not sources_unchanged:
        raise RuntimeError("Bounded OPD cleanup/source integrity failed")
    return output


def verify_binding(directory):
    directory = Path(directory).resolve()
    binding = json.loads((directory / "integrity.json").read_text())
    if binding.get("kind") != KIND or not isinstance(binding.get("files"), dict):
        raise ValueError("Missing bounded OPD artifact binding")
    for name, digest in binding["files"].items():
        path = directory / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink()
                or bootstrap.sha256(path) != digest):
            raise ValueError(f"OPD artifact checksum mismatch: {name}")
    return binding


def _same(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return (isinstance(right, dict) and left.keys() == right.keys()
                and all(_same(value, right[key]) for key, value in left.items()))
    if isinstance(left, (list, tuple)):
        return (type(left) is type(right) and len(left) == len(right)
                and all(_same(a, b) for a, b in zip(left, right, strict=True)))
    return left == right


def _closed_binding(directory):
    binding = verify_binding(directory)
    present = {str(path.relative_to(directory)) for path in directory.rglob("*")
               if path.is_file() and path != directory / "integrity.json"}
    if present != set(binding["files"]) or not {"summary.json", "initialization.json"} <= (
        present
    ):
        raise ValueError("Continuation requires a closed, completely bound parent run")
    return binding


def verify_continuation_source(frozen_root, saved_sources, thinking_transition=None):
    root = Path(frozen_root).resolve()
    snapshot = json.loads((root / "snapshot-manifest.json").read_text())
    for name, digest in snapshot["files"].items():
        path = root / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink()
                or bootstrap.sha256(path) != digest):
            raise ValueError("Continuation frozen source checksum mismatch")
    current = source_hashes()
    if set(saved_sources) != set(current) or any(
        snapshot["files"].get(name) != digest for name, digest in saved_sources.items()
    ):
        raise ValueError("Continuation source inventory differs from its pinned checkpoint")
    changed = {name: dict(before=saved_sources[name], after=current[name])
               for name in current if saved_sources[name] != current[name]}
    if thinking_transition is not None:
        receipt = read_thinking_transition(thinking_transition)
        feature_changes = {name: value for name, value in changed.items() if name != RUNNER}
        if (feature_changes != REVIEWED_THINKING_SOURCE_MIGRATION
                or receipt["source_before"] != saved_sources
                or receipt["source_after"] != current):
            raise ValueError("Thinking-budget source change differs from exact reviewed release")
        return dict(source_before=saved_sources, source_after=current,
                    reviewed_thinking_budget_change=feature_changes,
                    reviewed_runner_change={name: value for name, value in changed.items()
                                            if name == RUNNER},
                    snapshot_sha256=bootstrap.sha256(root / "snapshot-manifest.json"))
    bootstrap_changes = {name: value for name, value in changed.items()
                         if name in REVIEWED_BOOTSTRAP_SOURCE_MIGRATION}
    if bootstrap_changes and bootstrap_changes != REVIEWED_BOOTSTRAP_SOURCE_MIGRATION:
        raise ValueError(
            "Continuation bootstrap change differs from exact reviewed fresh-only gain")
    parser_changes = {name: value for name, value in changed.items()
                      if name != RUNNER and name not in bootstrap_changes}
    if parser_changes and parser_changes != REVIEWED_PARSER_SOURCE_MIGRATION:
        raise ValueError("Continuation source changes differ from the exact reviewed parser repair")
    return dict(source_before=saved_sources, source_after=current,
                reviewed_runner_change={name: value for name, value in changed.items()
                                        if name == RUNNER},
                **(dict(reviewed_parser_change=parser_changes) if parser_changes else {}),
                **(dict(reviewed_bootstrap_change=bootstrap_changes) if bootstrap_changes else {}),
                snapshot_sha256=bootstrap.sha256(root / "snapshot-manifest.json"))


def frozen_opd_validation(run_dir, checkpoint, frozen_root, timeout):
    """Validate prior artifacts under their own code, including legacy source checks."""
    program = """
import importlib.util,json,sys
from pathlib import Path
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'src'))
spec=importlib.util.spec_from_file_location('_frozen_opd',root/'scripts/bootstrap_pear_opd.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
_,config,state,digest=m.load_batch(sys.argv[2],sys.argv[3],m.Deadline(120))
print(json.dumps(dict(checkpoint_sha256=digest,config=config.to_dict(),
 source_sha256=state['provenance']['source_sha256'],model_spec=state['model_spec'],
 encoder_manifest=state['encoder_manifest'],input_calibration=state['input_calibration'])))
"""
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", program, str(frozen_root), str(run_dir), checkpoint],
        capture_output=True, text=True, check=True, timeout=timeout, env=environment,
    )
    return json.loads(result.stdout)


def load_opd_parent(run_dir, checkpoint, frozen_root, expected_sha256, deadline, *,
                    thinking_transition=None):
    if (not isinstance(checkpoint, str) or (checkpoint not in ("interrupted", "replay-000")
            and not (checkpoint.startswith("batch-") and checkpoint[6:].isdecimal()))
            or Path(checkpoint).name != checkpoint
            or not frozen_root or not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64):
        raise ValueError("Continuation requires explicit saved batch/source/checkpoint pins")
    run_dir, frozen_root = Path(run_dir).resolve(), Path(frozen_root).resolve()
    top = _closed_binding(run_dir)
    binding = verify_binding(run_dir / checkpoint)
    if (set(binding["files"]) != {"checkpoint.pt", "data.pt", "manifest.json"}
            or binding["files"]["checkpoint.pt"] != expected_sha256):
        raise ValueError("Continuation parent checkpoint SHA256 differs from explicit pin")
    state = torch.load(run_dir / checkpoint / "checkpoint.pt", weights_only=True,
                       map_location="cpu")
    replay = torch.load(run_dir / checkpoint / "data.pt", weights_only=True, map_location="cpu")
    provenance = state["provenance"]
    migration = verify_continuation_source(frozen_root, provenance["source_sha256"],
                                          thinking_transition)
    frozen = frozen_opd_validation(run_dir, checkpoint, frozen_root,
                                   min(120, deadline.remaining()))
    expected = dict(checkpoint_sha256=expected_sha256, config=state["config"],
                    source_sha256=provenance["source_sha256"], model_spec=state["model_spec"],
                    encoder_manifest=state["encoder_manifest"],
                    input_calibration=state["input_calibration"])
    if frozen != expected:
        raise ValueError("Frozen prior validator disagrees with pinned continuation state")
    summary = json.loads((run_dir / "summary.json").read_text())
    counts = {key: state[key] for key in COUNTERS}
    lineage = summary.get("lineage_counters", {key: summary[key] for key in COUNTERS})
    round_index = state.get("continuation", {}).get("round_index", 1)
    if (summary.get("source_unchanged") is not True or summary.get("cleanup_errors")
            or any(type(counts[key]) is not int or counts[key] < 0
                   or type(lineage[key]) is not int or lineage[key] < counts[key]
                   or summary[key] < counts[key] for key in COUNTERS)
            or type(round_index) is not int or not 1 <= round_index <= MAX_ROUNDS):
        raise ValueError("Invalid closed-parent counters or cleanup/source evidence")
    student = Student(**state["model_spec"]).cpu()
    student.load_state_dict(state["model"], strict=True)
    student.input_normalizer.calibration_metadata = copy.deepcopy(state["input_calibration"])
    config = Config(**state["config"])
    validate_optimizer(student, state["optimizer"], state["updates"], config.learning_rate)
    torch.Generator().set_state(state["rng_state"])
    # Both roots remain immutable and are required for subsequent validation of the chain.
    if _closed_binding(run_dir) != top or verify_continuation_source(
        frozen_root, provenance["source_sha256"], thinking_transition,
    ) != migration:
        raise ValueError("Continuation source/artifacts changed during validation")
    original = {key: provenance[key] for key in (
        "parent", "parent_binding", "parent_source_root", "parent_snapshot_sha256",
        "parent_configured_teacher_protocol",
    )}
    receipt = dict(**original, source_sha256=source_hashes(), continuation_parent=dict(
        run=str(run_dir), checkpoint=checkpoint, source_root=str(frozen_root),
        checkpoint_sha256=expected_sha256,
        integrity_sha256=bootstrap.sha256(run_dir / "integrity.json"),
        batch_integrity_sha256=bootstrap.sha256(run_dir / checkpoint / "integrity.json"),
        source_migration=migration, frozen_validation=frozen, counters=counts,
        lineage_counters=lineage, round_index=round_index,
        discarded_tail={key: summary[key] - counts[key] for key in COUNTERS},
        teacher_protocol=provenance["new_teacher_protocol"],
        teacher_server=provenance["teacher_server_manifest"],
    ))
    return student.eval(), config, state, replay, receipt


def _read_audited_context(path, root):
    context = json.loads(path.read_text())
    frames = [context]
    if context.get("previous_transition") is not None:
        frames.append(context["previous_transition"]["before"])
    for frame in frames:
        images = []
        for descriptor in frame["images"]:
            name = f"images/{descriptor['sha256']}.png"
            if descriptor["path"] != name or (root / name).is_symlink():
                raise ValueError("Invalid prefix/label image artifact path")
            raw = (root / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != descriptor["sha256"]:
                raise ValueError("Prefix/label image checksum mismatch")
            images.append(base64.b64encode(raw).decode())
        frame["images"] = images
    validate_transition_context(context, allow_unbounded_actions=True)
    return context


def _checked_student_transition(before, after, owner):
    prior = validate_transition_context(after, allow_unbounded_actions=True)
    if (owner["actor"] != "student" or owner["execution_status"] != "confirmed"
            or owner["teacher_executed"] is not False
            or prior is None or prior["actor"] != "student"
            or prior["before"] != raw_observation(before)
            or prior["executed_action"] != encode_action(
                np.asarray(owner["executed_action"], dtype=np.float32), clip=False)
            or bool(owner["done"]) != bool(owner["success"]
                or after["native_steps"] >= after["native_step_limit"])):
        raise ValueError("Archived prefix/label is not an exact confirmed student transition")


def _validate_prefix(run_dir, state, trials, base_updates):
    count = state["continuation"]["prefix_actions"]
    trace = json.loads((run_dir / "prefix-trace.json").read_text()) if count else []
    previous = None
    for step, owner in enumerate(trace[:count]):
        directory = run_dir / f"prefix-{step:03d}"
        before = _read_audited_context(directory / "observation-before.json", run_dir)
        after = _read_audited_context(directory / "observation-after.json", run_dir)
        _checked_student_transition(before, after, owner)
        run_id, sep, number = owner["uid"].rpartition(":episode-0:step-")
        if (not sep or not run_id or number != str(step) or owner["trial_id"] != trials[0]
                or owner["teacher_query_started"] is not False
                or owner["label_validated"] is not False
                or owner["action_selection"] != "deterministic"
                or owner["policy_version"] != base_updates
                or (previous is None and before["native_steps"] != 0)
                or (previous is not None and (previous["done"]
                    or raw_observation(before) != previous["after"]
                    or run_id != previous["run_id"]))):
            raise ValueError("Fixed prefix UID/reset/ownership continuity differs")
        previous = dict(run_id=run_id, episode=0, step=step, after=raw_observation(after),
                        native_after=after["native_steps"], done=owner["done"])
    if len(trace) < count:
        raise ValueError("Fixed prefix trace is incomplete")
    return previous


def _validate_round_rows(run_dir, rows, state, offset, base_updates):
    config, provenance = Config(**state["config"]), state["provenance"]
    if provenance.get("replay_only", False):
        if (rows or provenance["planned_trial_ids"] != []
                or provenance["training_trial_ids"] != []
                or (run_dir / "trace.json").exists() or (run_dir / "prefix-trace.json").exists()
                or any(run_dir.glob("label-*")) or any(run_dir.glob("prefix-*"))):
            raise ValueError("Offline replay cannot contain collection trials or native traces")
        return
    trials = validate_trial_ids(config, provenance["planned_trial_ids"])
    if trials != provenance["training_trial_ids"]:
        raise ValueError("Continuation training-start plan differs")
    trace = json.loads((run_dir / "trace.json").read_text()) if rows else []
    base_updates += state["continuation"]["replay_updates"]
    previous = _validate_prefix(run_dir, state, trials, base_updates)
    for index, row in enumerate(rows):
        uid = row["uid"]
        path = Path("archive/observations") / (hashlib.sha256(uid.encode()).hexdigest() + ".json")
        observation, target, metadata = load_labeled_observation(
            run_dir / "archive", uid, require_teacher_evidence=True,
        )
        owner = trace[index]
        if (row["archive_record"] != str(path)
                or json.loads((run_dir / path).read_text())["record_sha256"] != row["record_sha256"]
                or metadata != row["metadata"] or target.values.shape != (2, 7)
                or not np.array_equal(row["features"].numpy(), observation.features)
                or not np.array_equal(row["samples"].numpy(), target.values)
                or metadata["behavior"] != "student"
                or metadata["action_selection"] != "deterministic"
                or metadata["teacher_context_sha256"] != protocol_sha256(
                    provenance["new_teacher_protocol"])
                or metadata["policy_version"] != base_updates
                + (index // 4) * provenance["updates_per_batch"]
                or owner["uid"] != uid or owner["actor"] != "student"
                or owner["execution_status"] != "confirmed" or not owner.get("label_validated")
                or owner["teacher_executed"] is not False
                or owner["executed_action"] != metadata["executed_action"]):
            raise ValueError("Continuation replay differs from student-owned archived evidence")
        directory = run_dir / f"label-{offset + index:03d}"
        before = _read_audited_context(directory / "observation-before.json", run_dir)
        after = _read_audited_context(directory / "observation-after.json", run_dir)
        _checked_student_transition(before, after, owner)
        if (raw_observation(before) != raw_observation(observation.context)
                or after["native_steps"] != metadata["native_steps_after"]):
            raise ValueError("Continuation native execution trace differs")
        run_id, separator, number = metadata["episode_id"].rpartition(":episode-")
        if not separator or not run_id or not number.isdecimal():
            raise ValueError("Invalid continuation episode UID")
        episode, step = int(number), metadata["step"]
        if (uid != f"{metadata['episode_id']}:step-{step}"
                or metadata["trial_id"] != trials[episode % len(trials)]
                or observation.context["native_steps"] >= metadata["native_steps_after"]):
            raise ValueError("Continuation trial/native-step accounting differs")
        native = observation.context["native_steps"]
        if previous is None:
            valid = episode == step == native == 0
        elif episode == previous["episode"]:
            valid = not previous["done"] and step == previous["step"] + 1 and (
                native == previous["native_after"]) and raw_observation(before) == previous["after"]
        else:
            valid = previous["done"] and episode == previous["episode"] + 1 and step == native == 0
        if not valid or (previous is not None and run_id != previous["run_id"]):
            raise ValueError("Continuation episode/reset continuity differs")
        previous = dict(run_id=run_id, episode=episode, step=step,
                        native_after=metadata["native_steps_after"], done=owner["done"],
                        after=raw_observation(after))


def load_batch(run_dir, checkpoint, deadline):
    if not isinstance(checkpoint, str) or Path(checkpoint).name != checkpoint:
        raise ValueError("Checkpoint must be an immediate batch directory")
    run_dir = Path(run_dir).resolve()
    binding = verify_binding(run_dir / checkpoint)
    state = torch.load(run_dir / checkpoint / "checkpoint.pt", weights_only=True,
                       map_location="cpu")
    if "continuation_version" not in state:
        return load_batch_v1(run_dir, checkpoint, deadline)
    if state["continuation_version"] != 2 or set(binding["files"]) != {
        "checkpoint.pt", "data.pt", "manifest.json",
    }:
        raise ValueError("Invalid continuation schema/batch inventory")
    _closed_binding(run_dir)
    provenance, continuation = state["provenance"], state["continuation"]
    prior = provenance["continuation_parent"]
    transition_ref = provenance.get("thinking_budget_transition")
    transition = read_thinking_transition(transition_ref) if transition_ref else None
    student, config, parent_state, inherited, receipt = load_opd_parent(
        prior["run"], prior["checkpoint"], prior["source_root"],
        prior["checkpoint_sha256"], deadline,
        **({"thinking_transition": transition_ref} if transition else {}),
    )
    expected_protocol = prior["teacher_protocol"]
    if transition:
        config = thinking_transition_config(config, prior, transition)
        expected_protocol = transition["protocol_after"]
    if (receipt["continuation_parent"] != prior or provenance["source_sha256"] != source_hashes()
            or state["config"] != config.to_dict() or provenance["config"] != state["config"]
            or provenance["new_teacher_protocol"] != expected_protocol
            or stable_discovery(provenance["teacher_server_manifest"])
            != stable_discovery(prior["teacher_server"])
            or provenance["teacher_server_identity"]
            != stable_discovery(provenance["teacher_server_manifest"])
            or state["model_spec"] != parent_state["model_spec"]
            or state["encoder_manifest"] != parent_state["encoder_manifest"]
            or state["input_calibration"] != parent_state["input_calibration"]
            or state.get("qualification_evidence") is not False
            or state.get("long_run_authorized") is not False):
        raise ValueError("Continuation model/source/teacher provenance differs from pinned parent")
    delta = {key: state[key] - prior["counters"][key] for key in COUNTERS}
    if transition and (
        provenance.get("replay_only", False) or provenance["replay_updates"] != 0
        or provenance["overrides"] or provenance.get("diagnostic_labels_imported") != 0
        or provenance.get("teacher_server_check") not in ("pending_live_check", "live_checked")
        or (provenance["teacher_server_check"] == "pending_live_check" and any(delta.values()))
    ):
        raise ValueError("Thinking-budget transition has invalid collection or live-check evidence")
    lifetime = {key: prior["lineage_counters"][key] + delta[key] for key in COUNTERS}
    planned, prefix, replay_steps = (provenance["planned_labels"],
                                    provenance["label_start_action"], provenance["replay_updates"])
    prefix_done, replay_done = continuation["prefix_actions"], continuation["replay_updates"]
    replay_only = provenance.get("replay_only", False)
    if type(replay_only) is not bool or (replay_only and (
            planned != 0 or prefix != 0 or not 1 <= replay_steps <= 100
            or provenance.get("teacher_server_check") != "inherited_no_live_check"
            or provenance["teacher_server_manifest"] != prior["teacher_server"]
            or provenance.get("teacher_weight_lineage")
            != parent_state["provenance"].get("teacher_weight_lineage")
            or any(delta[key] != 0 for key in COUNTERS if key != "updates")
            or delta["updates"] != replay_done)):
        raise ValueError("Invalid offline replay provenance or zero-collection counters")
    if (any(type(state[key]) is not int or not 0 <= delta[key] <= (
        400 if key == "updates" else 24 if key == "student_executed_actions" else 16)
        for key in COUNTERS)
            or type(planned) is not int or not (0 if replay_only else 1) <= planned <= 16
            or type(prefix) is not int or not 0 <= prefix <= 8
            or type(replay_steps) is not int or not 0 <= replay_steps <= 100
            or type(prefix_done) is not int or not 0 <= prefix_done <= prefix
            or type(replay_done) is not int or not 0 <= replay_done <= replay_steps
            or prefix_done != provenance["executed_prefix_actions"]
            or replay_done != provenance["replay_updates_completed"]
            or type(provenance["updates_per_batch"]) is not int
            or not 1 <= provenance["updates_per_batch"] <= 100
            or provenance["planned_updates"] != replay_steps
            + math.ceil(planned / 4) * provenance["updates_per_batch"]
            or not 0 <= delta["updates"] <= provenance["planned_updates"] <= 400
            or type(provenance["wall_seconds"]) is not int
            or not 30 <= provenance["wall_seconds"] <= 1200
            or delta["teacher_queries"] > planned
            or not prefix_done + delta["teacher_queries"] <= delta["student_executed_actions"]
            <= prefix_done + delta["teacher_queries"] + 1
            or (delta["new_labels"] and (prefix_done != prefix or replay_done != replay_steps))
            or not delta["new_labels"] <= delta["teacher_queries"]
            or not delta["teacher_queries"] <= delta["student_executed_actions"]
            or continuation["round_counters"] != delta
            or continuation["lineage_counters"] != lifetime
            or continuation["round_index"] != prior["round_index"] + 1
            or not 2 <= continuation["round_index"] <= MAX_ROUNDS
            or 8 + lifetime["new_labels"] > 64 or lifetime["updates"] > 1600
            or continuation["physical_reset"] is not (not replay_only)):
        raise ValueError("Invalid per-round or cumulative continuation counters")
    replay = torch.load(run_dir / checkpoint / "data.pt", weights_only=True, map_location="cpu")
    rows, old = replay["corrections"], inherited["corrections"]
    if (not _same(replay["demonstrations"], inherited["demonstrations"])
            or not _same(rows[:len(old)], old) or len(rows) != state["new_labels"]
            or state["total_labels"] != 8 + len(rows)
            or len({row["uid"] for row in rows}) != len(rows)):
        raise ValueError("Continuation changed inherited replay/demonstrations or duplicated UIDs")
    for row in old:
        original = load_labeled_observation(Path(prior["run"]) / "archive", row["uid"],
                                            require_teacher_evidence=True)
        copied = load_labeled_observation(run_dir / "archive", row["uid"],
                                          require_teacher_evidence=True)
        if (not np.array_equal(original[0].features, copied[0].features)
                or not np.array_equal(original[1].values, copied[1].values)
                or original[2] != copied[2]
                or (run_dir / row["archive_record"]).read_bytes()
                != (Path(prior["run"]) / row["archive_record"]).read_bytes()):
            raise ValueError("Inherited archive bytes changed")
    _validate_round_rows(run_dir, rows[len(old):], state, len(old), prior["counters"]["updates"])
    for key in ("input_normalizer.mean", "input_normalizer.scale", "input_normalizer.fitted",
                "fixed_action_std"):
        if not torch.equal(state["model"][key], parent_state["model"][key]):
            raise ValueError("Continuation changed fixed calibration/covariance")
    student.load_state_dict(state["model"], strict=True)
    student.input_normalizer.calibration_metadata = copy.deepcopy(state["input_calibration"])
    if any(not torch.isfinite(value).all() for value in student.state_dict().values()):
        raise ValueError("Nonfinite continuation model")
    validate_optimizer(student, state["optimizer"], state["updates"], config.learning_rate)
    torch.Generator().set_state(state["rng_state"])
    return student.eval(), config, state, binding["files"]["checkpoint.pt"]


def load_batch_v1(run_dir, checkpoint, deadline):
    run_dir = Path(run_dir).resolve()
    if Path(checkpoint).name != checkpoint:
        raise ValueError("Checkpoint must be an immediate batch directory")
    directory = run_dir / checkpoint
    binding = verify_binding(directory)
    if set(binding["files"]) != {"checkpoint.pt", "data.pt", "manifest.json"}:
        raise ValueError("Incomplete batch binding")
    state = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
    replay = torch.load(directory / "data.pt", map_location="cpu", weights_only=True)
    provenance = state["provenance"]
    student, _, parent_state, data, receipt = load_parent(
        provenance["parent"], provenance["parent_source_root"], min(120, deadline.remaining()),
    )
    if (provenance["parent_binding"] != receipt["parent_binding"]
            or provenance["source_sha256"] != source_hashes()
            or provenance["parent_snapshot_sha256"] != receipt["parent_snapshot_sha256"]
            or state["model_spec"] != parent_state["model_spec"]
            or state["encoder_manifest"] != parent_state["encoder_manifest"]
            or state["input_calibration"] != parent_state["input_calibration"]
            or state.get("qualification_evidence") is not False
            or state.get("long_run_authorized") is not False):
        raise ValueError("Batch source/model/provenance differs from verified parent")
    rows = replay["corrections"]
    config = live_config(Config(**provenance["parent_config"]), provenance["overrides"])
    trial_ids = validate_trial_ids(config, provenance.get("planned_trial_ids", [0]))
    if provenance.get("training_trial_ids", trial_ids) != trial_ids:
        raise ValueError("Collection trial provenance differs from its declared plan")
    if (state["kind"] != KIND or type(state["new_labels"]) is not int
            or not 0 <= state["new_labels"] <= 16 or state["new_labels"] != len(rows)
            or state["total_labels"] != 8 + len(rows)
            or len({row["uid"] for row in rows}) != len(rows)
            or type(state["updates"]) is not int or not 0 <= state["updates"] <= 400
            or state["teacher_queries"] < len(rows)
            or state["teacher_queries"] > 16
            or state["student_executed_actions"] < state["teacher_queries"]
            or state["student_executed_actions"] > 16):
        raise ValueError("Invalid bounded OPD counters or duplicate states")
    demo = replay["demonstrations"]
    for name in ("features", "actions"):
        if not torch.equal(data[name], demo[name]):
            raise ValueError("Inherited demonstration tensors changed")
    if (data["records"] != demo["records"]
            or data["demonstration_provenance"] != demo["demonstration_provenance"]):
        raise ValueError("Inherited demonstration provenance changed")
    previous = None
    for row in rows:
        record_path = (Path("archive/observations")
                       / (hashlib.sha256(row["uid"].encode()).hexdigest() + ".json"))
        if (row["archive_record"] != str(record_path)
                or json.loads((run_dir / record_path).read_text())["record_sha256"]
                != row["record_sha256"]):
            raise ValueError("Replay record differs from its collected immutable binding")
        observation, target, metadata = load_labeled_observation(
            run_dir / "archive", row["uid"], require_teacher_evidence=True,
        )
        if (not np.array_equal(observation.features, row["features"].numpy())
                or not np.array_equal(target.values, row["samples"].numpy())
                or metadata != row["metadata"] or row["samples"].shape != (2, 7)
                or metadata["behavior"] != "student" or metadata["trial_id"] not in trial_ids
                or metadata["policy_version"] > state["updates"]):
            raise ValueError("Replay row differs from exact student-owned HTTP archive")
        # Every reset cycles the declared TRAIN plan; labels preserve actual episode order.
        run_id, separator, number = metadata["episode_id"].rpartition(":episode-")
        if not separator or not run_id or not number.isdecimal():
            raise ValueError("Invalid correction episode identity")
        episode = int(number)
        step = metadata["step"]
        if (row["uid"] != f"{metadata['episode_id']}:step-{step}"
                or metadata["trial_id"] != trial_ids[episode % len(trial_ids)]
                or observation.context["native_steps"] >= metadata["native_steps_after"]):
            raise ValueError("Correction episode/trial/native-step accounting differs")
        current = dict(run_id=run_id, episode=episode, step=step,
                       native_after=metadata["native_steps_after"],
                       done=(metadata["success_after"] or metadata["native_steps_after"]
                             >= observation.context["native_step_limit"]))
        if previous is None:
            valid = episode == step == observation.context["native_steps"] == 0
        elif episode == previous["episode"]:
            valid = (not previous["done"] and step == previous["step"] + 1
                     and observation.context["native_steps"] == previous["native_after"])
        else:
            valid = (previous["done"] and episode == previous["episode"] + 1
                     and step == observation.context["native_steps"] == 0)
        if not valid or (previous is not None and run_id != previous["run_id"]):
            raise ValueError("Correction episode order or reset accounting differs")
        previous = current
    for key in ("input_normalizer.mean", "input_normalizer.scale", "input_normalizer.fitted",
                "fixed_action_std"):
        if not torch.equal(state["model"][key], parent_state["model"][key]):
            raise ValueError("Frozen parent calibration/gain/covariance changed")
    student.load_state_dict(state["model"], strict=True)
    student.input_normalizer.calibration_metadata = copy.deepcopy(state["input_calibration"])
    if any(not torch.isfinite(value).all() for value in student.state_dict().values()):
        raise ValueError("Nonfinite OPD checkpoint")
    student.eval()
    if config.to_dict() != state["config"] or state["config"] != provenance["config"]:
        raise ValueError("Batch live configuration differs from declared teacher overrides")
    return student, config, state, binding["files"]["checkpoint.pt"]


def evaluate(run_dir, checkpoint, output, max_actions=220, wall_seconds=1200, trial_ids=(0,)):
    if Path(output).exists():
        raise FileExistsError("Use a fresh frozen evaluation directory")
    if type(max_actions) is not int or not 1 <= max_actions <= 220:
        raise ValueError("Frozen TRAIN diagnostic allows at most 220 actions")
    deadline = Deadline(wall_seconds)
    student, config, state, digest = load_batch(run_dir, checkpoint, deadline)
    trial_ids = validate_trial_ids(config, trial_ids)
    sources = source_hashes()
    encoder = bootstrap.make_encoder(config)
    if encoder.manifest != state["encoder_manifest"]:
        raise ValueError("Evaluation encoder differs from bound correction run")
    output = bootstrap.fresh_directory(output)
    bootstrap.write_json(output / "manifest.json", dict(
        kind=KIND, checkpoint_sha256=digest, checkpoint=checkpoint,
        source_sha256=sources, trial_ids=trial_ids, action_selection="deterministic",
        config=config.to_dict(), max_actions=max_actions, wall_seconds=wall_seconds,
        qualification_evidence=False, long_run_authorized=False,
    ))
    before = {key: value.clone() for key, value in student.state_dict().items()}
    env = make_environment(config, encoder, output)
    results, error, cleanup_error = [], None, None
    try:
        deadline.remaining()
        # Reuse the established actor-labelled, native-termination/video evaluator.
        results = bootstrap.online_helpers().evaluate_student(
            env, student, config, trial_ids, "deterministic", output, max_actions,
        )
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        try:
            env.close()
        except Exception as exc:
            cleanup_error = dict(type=type(exc).__name__, message=str(exc))
        unchanged = all(torch.equal(value, student.state_dict()[key])
                        for key, value in before.items())
        sources_unchanged = sources == source_hashes()
        bootstrap.write_json(output / "summary.json", dict(
            kind=KIND, episodes=results, successes=sum(row["success"] for row in results),
            requested_episodes=len(trial_ids), new_teacher_queries=0, optimizer_updates=0,
            weights_unchanged=unchanged, source_unchanged=sources_unchanged,
            error=error, cleanup_error=cleanup_error, video_recordings=env.recordings,
            qualification_evidence=False, long_run_authorized=False,
        ))
        bind_files(output)
        if not unchanged or not sources_unchanged or cleanup_error:
            raise RuntimeError("Frozen evaluation integrity/cleanup failure")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--parent", required=True)
    train.add_argument("--parent-source-root", required=True)
    train.add_argument("--parent-checkpoint-sha256", required=True)
    train.add_argument("--teacher-overrides", help="JSON with allowlisted teacher settings only")
    train.add_argument("--labels", type=int, default=16)
    train.add_argument("--updates-per-batch", type=int, default=100)
    continuation = commands.add_parser("continue", help="One explicitly pinned bounded OPD round")
    continuation.add_argument("--run", required=True)
    continuation.add_argument("--checkpoint", required=True)
    continuation.add_argument("--source-root", required=True)
    continuation.add_argument("--checkpoint-sha256", required=True)
    continuation.add_argument("--labels", type=int, default=8)
    continuation.add_argument("--updates-per-batch", type=int, default=100)
    continuation.add_argument("--replay-updates", type=int, default=0)
    continuation.add_argument("--replay-only", action="store_true",
                              help="Fit saved replay only; requires zero labels and 1–100 updates")
    continuation.add_argument("--label-start-action", type=int, default=0)
    continuation.add_argument("--thinking-budget-transition",
                              help="Reviewed migration receipt JSON")
    continuation.add_argument("--thinking-budget-transition-sha256")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--run", required=True)
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--max-actions", type=int, default=220)
    for command in (train, continuation, evaluation):
        command.add_argument("--output", required=True)
        command.add_argument("--trials", type=int, nargs="+", default=[0])
        command.add_argument("--wall-seconds", type=int, default=1200)
        command.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    Deadline(args.wall_seconds)
    if not args.worker:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
            start_new_session=True,
        )
        try:
            raise SystemExit(process.wait(timeout=args.wall_seconds))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            output = Path(args.output)
            if output.is_dir():
                bootstrap.write_json(output / "watchdog-timeout.json", dict(
                    kind=KIND, wall_seconds=args.wall_seconds, process_group_killed=True,
                    completed=False, last_completed_batch_remains_immutable=True,
                    qualification_evidence=False, long_run_authorized=False,
                ))
            raise SystemExit("Hard wall deadline stopped the entire diagnostic process group")
    if args.command == "train":
        overrides = (json.loads(Path(args.teacher_overrides).read_text())
                     if args.teacher_overrides else {})
        run(args.parent, args.parent_source_root, args.output, overrides, args.labels,
            args.updates_per_batch, args.wall_seconds, args.parent_checkpoint_sha256, args.trials)
    elif args.command == "continue":
        if bool(args.thinking_budget_transition) != bool(args.thinking_budget_transition_sha256):
            raise ValueError("Thinking-budget receipt and SHA256 are both required")
        transition = (dict(path=args.thinking_budget_transition,
                           sha256=args.thinking_budget_transition_sha256)
                      if args.thinking_budget_transition else None)
        run(None, None, args.output, labels=args.labels, updates_per_batch=args.updates_per_batch,
            wall_seconds=args.wall_seconds, trial_ids=args.trials,
            continue_run=args.run, continue_checkpoint=args.checkpoint,
            continue_source_root=args.source_root,
            continue_checkpoint_sha256=args.checkpoint_sha256,
            replay_updates=args.replay_updates, label_start_action=args.label_start_action,
            replay_only=args.replay_only, thinking_transition=transition)
    else:
        evaluate(args.run, args.checkpoint, args.output, args.max_actions, args.wall_seconds,
                 args.trials)


if __name__ == "__main__":
    main()
