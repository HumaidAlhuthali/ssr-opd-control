"""Bounded TRAIN-only PEAR corrections from an immutable demonstration warmstart.

This diagnostic inherits eight K=1 demonstration rows and collects at most sixteen
K=2 states under its deterministic student. It never executes a teacher sample,
recalibrates the encoder, launches cloud resources, or qualifies a handoff.
Use the CLI watchdog for a hard process-group wall limit; evaluation is separate.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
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
from ssr_opd.execution_history import execute_action
from ssr_opd.observation_archive import (
    load_labeled_observation,
    make_teacher_evidence,
    save_labeled_observation,
)
from ssr_opd.pear import PearTeacher, encode_action
from ssr_opd.policy import Student
from ssr_opd.teacher_protocol import context_kwargs, protocol_sha256, sampling_kwargs
from ssr_opd.types import TeacherTarget

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "_opd_bootstrap_helpers", ROOT / "scripts/bootstrap_pear_student.py",
)
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)
KIND = "bounded-demonstration-initialized-pear-opd-v1"
PARENT_FILES = ("manifest.json", "training-data.pt", "initial-checkpoint.pt", "checkpoint.pt",
                "update-diagnostics.json", "summary.json")
# These are the reviewed request/archive clarification and bootstrap-loader changes.
# Every other imported kernel must remain identical to the frozen parent's code.
MIGRATION_FILES = {
    "scripts/bootstrap_pear_student.py", "scripts/diagnose_teacher_control.py",
    "src/ssr_opd/pear.py", "src/ssr_opd/teacher_protocol.py",
    "src/ssr_opd/teacher_control_contract.py", "src/ssr_opd/observation_archive.py",
}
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
    bootstrap.save_torch(directory / "checkpoint.pt", state)
    bootstrap.save_torch(directory / "data.pt", dict(demonstrations=data, corrections=rows))
    bootstrap.write_json(directory / "manifest.json", dict(
        kind=KIND, **counters, unique_training_states=8 + len(rows),
        checkpoint_complete=True, qualification_evidence=False, long_run_authorized=False,
    ))
    bind_files(directory)
    return directory


def run(parent, frozen_root, output, overrides=None, labels=16, updates_per_batch=100,
        wall_seconds=1200, parent_checkpoint_sha256=None, trial_ids=(0,)):
    if (type(labels) is not int or not 1 <= labels <= 16
            or type(updates_per_batch) is not int or not 1 <= updates_per_batch <= 100):
        raise ValueError("At most 16 new states / 100 updates per four-state batch are allowed")
    if Path(output).exists():
        raise FileExistsError("Use a fresh OPD probe directory")
    deadline = Deadline(wall_seconds)
    student, parent_config, state, data, receipt = load_parent(
        parent, frozen_root, timeout=min(120, deadline.remaining()),
    )
    if (parent_checkpoint_sha256 is not None
            and receipt["parent_binding"]["files"]["checkpoint.pt"] != parent_checkpoint_sha256):
        raise ValueError("Parent checkpoint differs from explicitly pinned warmstart SHA256")
    config = live_config(parent_config, overrides or {})
    trial_ids = validate_trial_ids(config, trial_ids)
    torch.manual_seed(config.seed)
    torch.set_num_threads(1)
    optimizer = torch.optim.Adam(student.parameters(), lr=config.learning_rate)
    output = bootstrap.fresh_directory(output)
    helper, rows, trace = bootstrap.online_helpers(), [], []
    control = helper.control
    counters = dict(new_labels=0, teacher_queries=0, student_executed_actions=0, updates=0)
    provenance = dict(
        kind=KIND, **receipt, config=config.to_dict(), overrides=overrides or {},
        explicitly_pinned_parent_checkpoint_sha256=parent_checkpoint_sha256,
        parent_config=parent_config.to_dict(), planned_labels=labels, samples_per_new_state=2,
        label_batch=4, updates_per_batch=updates_per_batch,
        planned_updates=math.ceil(labels / 4) * updates_per_batch, wall_seconds=wall_seconds,
        action_selection="deterministic", training_trial_ids=trial_ids,
        planned_trial_ids=trial_ids, calibration_training_trial_ids=[0],
        optimizer_initialization="fresh Adam; parent warmstart optimizer is not inherited",
        replay_objective=("mean over unique states of within-state mean sample "
                          "negative log likelihood"),
        calibration="inherited unchanged from eight TRAIN0 demonstration observations",
        demonstration_provenance=state["demonstration_provenance"],
        qualification_evidence=False, long_run_authorized=False,
    )
    bootstrap.write_json(output / "initialization.json", provenance)
    save_batch(output, "initial", student, optimizer, state, data, rows, counters, provenance)
    teacher, env, error, cleanup_errors = None, None, None, []
    last_checkpoint, diagnostics, episodes = "initial", [], []
    try:
        deadline.remaining()
        encoder = bootstrap.make_encoder(config)
        if encoder.manifest != state["encoder_manifest"]:
            raise ValueError("Live encoder differs from immutable parent")
        teacher = make_teacher(config)
        teacher.client.timeout = min(config.teacher_timeout_seconds, deadline.remaining())
        teacher.healthcheck()
        correction_model = teacher.request_manifest["prompt_budget"]["model_id"]
        correction_precision = {
            "mit-han-lab/Qwen3.8-27B-PEAR": "BF16",
            "mit-han-lab/Qwen3.8-27B-PEAR-NVFP4": "NVFP4",
        }.get(correction_model, "unknown")
        provenance.update(
            new_teacher_protocol=teacher.request_manifest, teacher_server_manifest=teacher.manifest,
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
        bootstrap.write_json(output / "manifest.json", provenance)
        env = make_environment(config, encoder, output)
        observation, episode, episode_step = None, -1, 0
        run_id = uuid.uuid4().hex
        settings = control.Settings()
        for batch in range(math.ceil(labels / 4)):
            student.eval()
            for _ in range(min(4, labels - counters["new_labels"])):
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
                              policy_version=counters["updates"], action_selection="deterministic",
                              executed_action=requested.tolist(), teacher_executed=False,
                              execution_status="submitted_awaiting_confirmation")
                trace.append(record)
                control.write_json(output / "trace.json", trace)
                deadline.remaining()
                observation, done, success = execute_action(env, requested, "student")
                counters["student_executed_actions"] += 1
                episodes[-1]["executed_actions"] += 1
                record.update(execution_status="confirmed", done=bool(done), success=bool(success))
                control.write_json(output / "trace.json", trace)
                bootstrap.write_json(directory / "observation-after.json",
                                     control.audit_observation(observation, output))
                helper.native_transition(before, observation, done, success)
                teacher.client.timeout = min(config.teacher_timeout_seconds, deadline.remaining())
                counters["teacher_queries"] += 1
                record["teacher_query_started"] = True
                control.write_json(output / "trace.json", trace)
                actions, body = control.request_actions(teacher, payload, directory)
                if actions.shape != (2, 7) or not np.isfinite(actions).all():
                    raise ValueError("Every new state must retain exactly two finite PEAR samples")
                metadata = dict(
                    behavior="student", policy_version=counters["updates"], iteration=batch,
                    episode_id=f"{run_id}:episode-{episode}", trial_id=trial, step=episode_step,
                    suite=config.suite, task_id=config.task_id, teacher_model=config.teacher_model,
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
            student.train()
            for _ in range(updates_per_batch):
                deadline.remaining()
                optimizer.zero_grad(set_to_none=True)
                loss = state_mean_nll(student, data, rows)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 5.,
                                                     error_if_nonfinite=True)
                optimizer.step()
                counters["updates"] += 1
                diagnostics.append(dict(update=counters["updates"], loss=float(loss.detach()),
                                        gradient_norm=float(norm)))
            if source_hashes() != receipt["source_sha256"]:
                raise ValueError("Runtime source changed during bounded OPD")
            last_checkpoint = f"batch-{batch + 1:03d}"
            save_batch(output, last_checkpoint, student, optimizer, state, data, rows,
                       counters, provenance)
            print(json.dumps(dict(event="bounded_pear_batch_saved", batch=batch + 1,
                                  **counters)), flush=True)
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
            kind=KIND, **counters, inherited_unique_labels=8, total_unique_labels=8 + len(rows),
            planned_trial_ids=trial_ids,
            observed_trial_ids=sorted({row["metadata"]["trial_id"] for row in rows}),
            validated_teacher_sample_actions=2 * len(rows),
            requested_teacher_sample_actions=2 * counters["teacher_queries"],
            teacher_executed_actions=0,
            completed=error is None and not cleanup_errors and sources_unchanged,
            error=error, cleanup_errors=cleanup_errors,
            last_checkpoint=last_checkpoint, episodes=episodes,
            source_unchanged=sources_unchanged,
            task_success_measured=False, qualification_evidence=False, long_run_authorized=False,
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


def load_batch(run_dir, checkpoint, deadline):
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
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--run", required=True)
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--max-actions", type=int, default=220)
    for command in (train, evaluation):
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
    else:
        evaluate(args.run, args.checkpoint, args.output, args.max_actions, args.wall_seconds,
                 args.trials)


if __name__ == "__main__":
    main()
