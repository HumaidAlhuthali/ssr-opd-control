"""Bounded supervised PEAR demonstration warmstart, explicitly not distributional OPD.

prepare-features reads the verified eight-action successful TRAIN0 demonstration
and encodes it once using the locally cached frozen vision model, entirely on CPU.
train performs at most 400 full-batch single-action likelihood updates. evaluate
is a separate, frozen, TRAIN-only native diagnostic. No command queries a teacher.
Single-demo calibration is deliberately ineligible for the production preflight.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ssr_opd.config import Config
from ssr_opd.policy import Student
from ssr_opd.vlm import (
    SMOLVLM_MODEL,
    SMOLVLM_REVISION,
    FrozenVLMEncoder,
    encoder_preprocessing_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
KIND = "single-pear-demonstration-warmstart-v1"
CACHE_KIND = "single-pear-demonstration-features-v1"
LABELS, FEATURE_DIM, MAX_UPDATES = 8, 4254, 400
ARM_STD = [.25, .25, .25, .001, .001, .001]
SOURCE_FILES = (
    "scripts/bootstrap_pear_student.py", "scripts/diagnose_student_online.py",
    "scripts/diagnose_teacher_control.py",
    *(f"src/ssr_opd/{name}.py" for name in (
        "pear_demonstrations", "policy", "hybrid_distribution", "feature_normalization",
        "vlm", "config", "pear", "transition_history", "execution_history", "types",
        "teacher_actions", "teacher_protocol", "teacher_prompt_budget", "robot_sim", "sim_worker",
    )),
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {name: sha256(ROOT / name) for name in SOURCE_FILES}


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def save_torch(path, value):
    with Path(path).open("xb") as stream:
        torch.save(value, stream)


def fresh_directory(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def bind_directory(directory, filenames):
    write_json(directory / "integrity.json", dict(
        kind=KIND, files={name: sha256(directory / name) for name in filenames},
    ))


def verify_directory(directory, required):
    directory = Path(directory).resolve()
    binding = json.loads((directory / "integrity.json").read_text())
    if binding.get("kind") != KIND or set(binding.get("files", {})) != set(required):
        raise ValueError("Incomplete bootstrap artifact binding")
    for name, digest in binding["files"].items():
        path = directory / name
        if Path(name).name != name or path.is_symlink() or sha256(path) != digest:
            raise ValueError(f"Bootstrap artifact checksum mismatch: {name}")
    return directory, binding


@lru_cache(maxsize=1)
def online_helpers():
    spec = importlib.util.spec_from_file_location(
        "_bootstrap_online_helpers", ROOT / "scripts/diagnose_student_online.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def validate_config(config):
    expected = dict(
        environment="pear_libero", mode="opd", device="cpu", student_encoder="smolvlm",
        student_feature_normalization="standardize", student_mean_initialization="zero",
        student_initial_action_std=ARM_STD, student_covariance_mode="fixed",
        student_fixed_action_std=ARM_STD, vlm_model=SMOLVLM_MODEL, vlm_revision=SMOLVLM_REVISION,
        vlm_spatial_side=16, vlm_state_encoding="continuous", vlm_history_mode="one_transition",
        robot_action_contract="upstream", teacher_context_mode="one_transition",
        hidden=128, components=4, learning_rate=.0003, suite="libero_object", task_id=1,
    )
    for name, value in expected.items():
        if getattr(config, name) != value:
            raise ValueError(f"Bootstrap requires the reviewed configuration: {name}={value!r}")
    if 0 not in config.train_trials or 0 in config.validation_trials or 0 in config.test_trials:
        raise ValueError("Demonstration TRAIN0 must be exclusively in the training split")


def validate_encoder(manifest):
    expected = encoder_preprocessing_manifest(
        SMOLVLM_MODEL, SMOLVLM_REVISION, 576, 16, "continuous", "one_transition", "upstream",
    )
    if (any(manifest.get(key) != value for key, value in expected.items())
            or manifest.get("feature_dim") != FEATURE_DIM or manifest.get("frozen") is not True):
        raise ValueError("Bootstrap requires the exact frozen 4254D v5 vision encoder")


def make_encoder(config):
    # Set before FrozenVLMEncoder imports transformers/huggingface_hub. No downloads.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    return FrozenVLMEncoder(
        config.vlm_model, config.vlm_revision, "cpu", config.vlm_cache_dir,
        spatial_side=16, state_encoding="continuous", history_mode="one_transition",
        action_contract="upstream",
    )


def load_demonstrations(reference_root):
    from ssr_opd.pear_demonstrations import load_pear_demonstrations

    return load_pear_demonstrations(reference_root)


def record_metadata(dataset):
    records = dataset.records
    if len(records) != LABELS or len({record.uid for record in records}) != LABELS:
        raise ValueError("Warmstart requires exactly eight unique demonstration actions")
    steps = [record.native_step for record in records]
    if steps[0] != 0 or any(b <= a for a, b in zip(steps, steps[1:])):
        raise ValueError("Demonstration observations must be ordered by pre-action native step")
    actions = np.stack([record.action for record in records])
    if (actions.shape != (LABELS, 7) or actions.dtype != np.float32
            or not np.isfinite(actions).all() or not np.isin(actions[:, -1], [-1, 0, 1]).all()):
        raise ValueError("Expected one finite normalized hybrid action per demonstration state")
    rows = [dict(uid=record.uid, native_step=record.native_step, raw_action=record.raw_action,
                 provenance=record.provenance) for record in records]
    return rows, torch.from_numpy(actions.copy())


def verify_demonstrations(data, reference_root):
    dataset = load_demonstrations(reference_root)
    rows, actions = record_metadata(dataset)
    if (dataset.provenance != data["demonstration_provenance"] or rows != data["records"]
            or not torch.equal(actions, data["actions"])):
        raise ValueError("Cached demonstrations differ from the verified raw teacher episode")


def validate_feature_tensors(data):
    x, y, rows = data["features"], data["actions"], data["records"]
    if (x.shape != (LABELS, FEATURE_DIM) or y.shape != (LABELS, 7)
            or x.dtype != torch.float32 or y.dtype != torch.float32
            or not torch.isfinite(x).all() or not torch.isfinite(y).all()
            or not torch.isin(y[:, -1], torch.tensor([-1., 0., 1.])).all()
            or len(rows) != LABELS or len({row["uid"] for row in rows}) != LABELS):
        raise ValueError("Invalid demonstration cache tensors/identities")


def prepare_features(config, reference_root, output):
    if Path(output).exists():
        raise FileExistsError("Use a fresh feature-cache directory")
    validate_config(config)
    sources = source_hashes()
    dataset = load_demonstrations(reference_root)
    rows, actions = record_metadata(dataset)
    encoder = make_encoder(config)
    validate_encoder(encoder.manifest)
    features, timings = [], []
    for record in dataset.records:
        started = time.monotonic()
        feature = np.asarray(encoder.encode(copy.deepcopy(record.observation)))
        if feature.dtype != np.float32 or feature.shape != (FEATURE_DIM,):
            raise ValueError("Encoder returned an incompatible demonstration feature")
        features.append(feature.copy())
        timings.append(time.monotonic() - started)
    x = torch.from_numpy(np.stack(features))
    if not torch.isfinite(x).all() or source_hashes() != sources:
        raise ValueError("Nonfinite features or sources changed during extraction")
    data = dict(kind=CACHE_KIND, config=config.to_dict(), features=x, actions=actions,
                records=rows, demonstration_provenance=dataset.provenance,
                encoder_manifest=encoder.manifest, source_sha256=sources)
    validate_feature_tensors(data)
    verify_demonstrations(data, reference_root)
    output = fresh_directory(output)
    save_torch(output / "features.pt", data)
    write_json(output / "manifest.json", dict(
        kind=CACHE_KIND, config=config.to_dict(),
        reference_root=str(Path(reference_root).resolve()),
        source_sha256=sources, encoder_manifest=encoder.manifest,
        demonstration_provenance=dataset.provenance, records=rows,
        extraction_seconds=timings, unique_demonstration_actions=LABELS,
        teacher_samples_per_state=1, new_teacher_queries=0, new_environment_actions=0,
        optimizer_updates=0, distributional_opd=False, qualification_evidence=False,
        long_run_authorized=False,
    ))
    bind_directory(output, ("features.pt", "manifest.json"))
    return output


def load_features(directory):
    directory, binding = verify_directory(directory, ("features.pt", "manifest.json"))
    data = torch.load(directory / "features.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((directory / "manifest.json").read_text())
    config = Config(**data["config"])
    validate_config(config)
    validate_encoder(data["encoder_manifest"])
    for name in ("config", "source_sha256", "encoder_manifest", "demonstration_provenance",
                 "records"):
        if data[name] != manifest[name]:
            raise ValueError(f"Feature cache metadata mismatch: {name}")
    if data.get("kind") != CACHE_KIND or data["source_sha256"] != source_hashes():
        raise ValueError("Feature cache source mismatch")
    validate_feature_tensors(data)
    verify_demonstrations(data, manifest["reference_root"])
    return config, data, manifest, binding


@torch.inference_mode()
def measure(student, features, actions, records):
    student.eval()
    distribution = student.distribution(features)
    losses = -distribution.log_prob(actions)  # Exactly [N], no artificial K dimension.
    predictions = student.deterministic_action_tensor(features)
    errors_cm = (predictions[:, :3] - actions[:, :3]) * 20
    expected = torch.sign(actions[:, 6]).long() + 1
    predicted = torch.sign(predictions[:, 6]).long() + 1
    confusion = torch.bincount(expected * 3 + predicted, minlength=9).reshape(3, 3)
    if losses.shape != (LABELS,) or not torch.isfinite(losses).all():
        raise ValueError("Nonfinite or incorrectly shaped single-action likelihood")
    return dict(
        mean_single_action_nll=float(losses.mean()), mean_xyz_absolute_error_cm=float(
            errors_cm.abs().mean()), xyz_axis_mae_cm=errors_cm.abs().mean(0).tolist(),
        gripper_accuracy=float((expected == predicted).float().mean()),
        gripper_confusion_rows_teacher_cols_student_close_hold_open=confusion.tolist(),
        rows=[dict(uid=record["uid"], native_step=record["native_step"],
                   single_action_nll=float(losses[i]), teacher_action=actions[i].tolist(),
                   student_action=predictions[i].tolist(), xyz_error_cm=errors_cm[i].tolist(),
                   gripper_correct=bool(expected[i] == predicted[i]))
              for i, record in enumerate(records)],
    )


def validate_semantic_gain(semantic_gain):
    if (type(semantic_gain) not in (int, float) or not math.isfinite(semantic_gain)
            or not 0 < semantic_gain <= 1):
        raise ValueError("Semantic gain must be a finite number in (0, 1]")
    return float(semantic_gain)


def validate_proprio_gain(proprio_gain):
    if (type(proprio_gain) not in (int, float) or not math.isfinite(proprio_gain)
            or not 0 < proprio_gain <= 20):
        raise ValueError("Proprioception gain must be a finite number in (0, 20]")
    return float(proprio_gain)


def fit_student(config, data, semantic_gain=1., proprio_gain=1.):
    semantic_gain = validate_semantic_gain(semantic_gain)
    proprio_gain = validate_proprio_gain(proprio_gain)
    validate_encoder(data["encoder_manifest"])
    student = Student(**online_helpers().student_parameters(config, FEATURE_DIM)).cpu()
    student.fit_input_normalizer(data["features"], encoder_manifest=data["encoder_manifest"])
    semantic_dim = data["encoder_manifest"]["semantic_dim"]
    observation_dim = data["encoder_manifest"]["observation_feature_dim"]
    semantic_blocks = [[0, semantic_dim], [observation_dim, observation_dim + semantic_dim]]
    proprio_start = semantic_dim + 6 * data["encoder_manifest"]["spatial_side"]**2
    proprio_blocks = [[proprio_start, observation_dim],
                      [observation_dim + proprio_start, 2 * observation_dim]]
    if any(stop - start != 11 for start, stop in proprio_blocks):
        raise ValueError("Proprioception gain requires two complete eleven-field blocks")
    # This fixed experimental gain is installed before any optimizer step. The
    # saved buffers apply it identically at training and inference. Only the
    # explicitly selected blocks change; RGB, confirmed action, history mask,
    # and fitted means are unchanged. A unit gain performs no tensor operation.
    if semantic_gain != 1.:
        with torch.no_grad():
            for start, stop in semantic_blocks:
                student.input_normalizer.scale[start:stop].div_(semantic_gain)
        if not torch.isfinite(student.input_normalizer.scale).all():
            raise ValueError("Semantic gain produces nonfinite calibration scales")
    if proprio_gain != 1.:
        with torch.no_grad():
            for start, stop in proprio_blocks:
                student.input_normalizer.scale[start:stop].div_(proprio_gain)
        if not torch.isfinite(student.input_normalizer.scale).all():
            raise ValueError("Proprioception gain produces nonfinite calibration scales")
    student.input_normalizer.calibration_metadata.update(
        training_trial_ids=[0], source="eight verified PEAR TRAIN0 demonstration observations",
        demonstration_uids=[row["uid"] for row in data["records"]],
        unique_training_trials=1, production_calibration_eligible=False,
        semantic_gain=semantic_gain,
        semantic_gain_transform=dict(
            kind="fixed-bootstrap-semantic-gain-v1", blocks_start_stop=semantic_blocks,
            rule="semantic fitted scale divided by gain; fitted mean unchanged",
            estimated_from_data=False, fixed_before_optimization=True,
        ),
        proprio_gain=proprio_gain,
        proprio_gain_transform=dict(
            kind="fixed-bootstrap-proprio-gain-v1", blocks_start_stop=proprio_blocks,
            fields=copy.deepcopy(data["encoder_manifest"]["proprio_fields"]),
            rule="proprio fitted scale divided by gain; fitted mean unchanged",
            estimated_from_data=False, fixed_before_optimization=True,
        ),
    )
    return student


def checkpoint(student, config, data, sources, offline_updates):
    return dict(
        kind=KIND, schema_version=1, model=student.state_dict(), model_spec=student.spec,
        config=config.to_dict(), encoder_manifest=data["encoder_manifest"],
        input_calibration=copy.deepcopy(student.input_normalizer.calibration_metadata),
        semantic_gain=student.input_normalizer.calibration_metadata["semantic_gain"],
        proprio_gain=student.input_normalizer.calibration_metadata["proprio_gain"],
        proprio_gain_transform=copy.deepcopy(
            student.input_normalizer.calibration_metadata["proprio_gain_transform"]),
        source_sha256=sources, offline_updates=offline_updates, updates=0,
        total_labels=LABELS, unique_demonstration_actions=LABELS, teacher_samples_per_state=1,
        demonstration_provenance=data["demonstration_provenance"],
        training_method="single-action demonstration negative log likelihood",
        distributional_opd=False, qualification_evidence=False, long_run_authorized=False,
    )


def train(feature_cache, output, updates=400, semantic_gain=1., proprio_gain=1.):
    if type(updates) is not int or not 1 <= updates <= MAX_UPDATES:
        raise ValueError("Warmstart permits 1–400 explicitly bounded full-batch updates")
    semantic_gain = validate_semantic_gain(semantic_gain)
    proprio_gain = validate_proprio_gain(proprio_gain)
    if Path(output).exists():
        raise FileExistsError("Use a fresh warmstart training directory")
    config, data, cache_manifest, cache_binding = load_features(feature_cache)
    sources = source_hashes()
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    student = fit_student(config, data, semantic_gain, proprio_gain)
    optimizer = torch.optim.Adam(student.parameters(), lr=config.learning_rate)
    output = fresh_directory(output)
    save_torch(output / "training-data.pt", data)
    write_json(output / "manifest.json", dict(
        kind=KIND, config=config.to_dict(), source_sha256=sources,
        cache_manifest=cache_manifest, cache_binding=cache_binding,
        feature_cache=str(Path(feature_cache).resolve()),
        semantic_gain=semantic_gain,
        proprio_gain=proprio_gain,
        proprio_gain_transform=copy.deepcopy(
            student.input_normalizer.calibration_metadata["proprio_gain_transform"]),
        planned_updates=updates, batch_size=LABELS, sampling="full batch, each unique row once",
        objective="mean negative log probability of the single actual PEAR action per state",
        unique_demonstration_actions=LABELS, teacher_samples_per_state=1,
        new_teacher_queries=0, new_environment_actions=0, distributional_opd=False,
        qualification_evidence=False, long_run_authorized=False,
    ))
    save_torch(output / "initial-checkpoint.pt", checkpoint(student, config, data, sources, 0))
    initial = measure(student, data["features"], data["actions"], data["records"])
    history = []
    for index in range(updates):
        student.train()
        loss = -student.distribution(data["features"]).log_prob(data["actions"]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite single-demonstration training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(update=index + 1, loss_before_update=float(loss.detach()),
                            preclip_gradient_norm=float(norm),
                            gradient_clip_factor=min(1., 5. / (float(norm) + 1e-6))))
    final = measure(student, data["features"], data["actions"], data["records"])
    verify_demonstrations(data, cache_manifest["reference_root"])
    if source_hashes() != sources:
        raise ValueError("Warmstart source files changed during training")
    save_torch(output / "checkpoint.pt", checkpoint(student, config, data, sources, updates))
    write_json(output / "update-diagnostics.json", history)
    write_json(output / "summary.json", dict(
        kind=KIND, optimizer_updates=updates, unique_demonstration_actions=LABELS,
        semantic_gain=semantic_gain,
        proprio_gain=proprio_gain,
        proprio_gain_transform=copy.deepcopy(
            student.input_normalizer.calibration_metadata["proprio_gain_transform"]),
        new_teacher_queries=0, new_environment_actions=0, initial=initial, final=final,
        distributional_opd=False, qualification_evidence=False, long_run_authorized=False,
        task_success_measured=False, calibration_training_trial_ids=[0], source_unchanged=True,
    ))
    bind_directory(output, ("manifest.json", "training-data.pt", "initial-checkpoint.pt",
                            "checkpoint.pt", "update-diagnostics.json", "summary.json"))
    return output


def load_run(directory, which="final"):
    directory, binding = verify_directory(directory, (
        "manifest.json", "training-data.pt", "initial-checkpoint.pt", "checkpoint.pt",
        "update-diagnostics.json", "summary.json",
    ))
    if which not in ("initial", "final"):
        raise ValueError("Choose initial or final bootstrap checkpoint")
    name = "initial-checkpoint.pt" if which == "initial" else "checkpoint.pt"
    state = torch.load(directory / name, map_location="cpu", weights_only=True)
    data = torch.load(directory / "training-data.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((directory / "manifest.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    diagnostics = json.loads((directory / "update-diagnostics.json").read_text())
    semantic_gain = validate_semantic_gain(state.get("semantic_gain"))
    proprio_gain = validate_proprio_gain(state.get("proprio_gain"))
    if (manifest.get("semantic_gain") != semantic_gain
            or summary.get("semantic_gain") != semantic_gain):
        raise ValueError("Bootstrap semantic gain metadata mismatch")
    if (any(validate_proprio_gain(record.get("proprio_gain")) != proprio_gain
            for record in (manifest, summary, state["input_calibration"]))
            or state.get("proprio_gain_transform") != state["input_calibration"].get(
                "proprio_gain_transform")
            or any(record.get("proprio_gain_transform") != state.get("proprio_gain_transform")
                   for record in (manifest, summary))):
        raise ValueError("Bootstrap proprioception gain metadata mismatch")
    config = Config(**state["config"])
    validate_config(config)
    validate_encoder(state["encoder_manifest"])
    validate_feature_tensors(data)
    planned = manifest.get("planned_updates")
    if (type(planned) is not int or not 1 <= planned <= MAX_UPDATES
            or summary.get("optimizer_updates") != planned
            or len(diagnostics) != planned
            or [row.get("update") for row in diagnostics] != list(range(1, planned + 1))
            or state.get("offline_updates") != (0 if which == "initial" else planned)
            or state.get("updates") != 0 or state.get("total_labels") != LABELS
            or state.get("unique_demonstration_actions") != LABELS
            or state.get("teacher_samples_per_state") != 1
            or manifest.get("batch_size") != LABELS
            or state.get("demonstration_provenance") != data["demonstration_provenance"]):
        raise ValueError("Bootstrap demonstration/update accounting mismatch")
    if (state.get("kind") != KIND or state.get("distributional_opd") is not False
            or state.get("qualification_evidence") is not False
            or state.get("long_run_authorized") is not False
            or state["config"] != data["config"] or state["config"] != manifest["config"]
            or state["source_sha256"] != source_hashes()
            or state["source_sha256"] != manifest["source_sha256"]
            or state["encoder_manifest"] != data["encoder_manifest"]
            or state["model_spec"] != online_helpers().student_parameters(config, FEATURE_DIM)):
        raise ValueError("Bootstrap checkpoint source/config/model schema mismatch")
    with torch.random.fork_rng(devices=[]):
        calibrated = fit_student(config, data, semantic_gain, proprio_gain)
    if calibrated.input_normalizer.calibration_metadata != state["input_calibration"]:
        raise ValueError("Bootstrap calibration provenance mismatch")
    for key in ("input_normalizer.mean", "input_normalizer.scale", "input_normalizer.fitted",
                "fixed_action_std"):
        if not torch.equal(calibrated.state_dict()[key], state["model"][key]):
            raise ValueError("Bootstrap calibration/covariance buffers changed")
    calibrated.load_state_dict(state["model"], strict=True)
    calibrated.input_normalizer.calibration_metadata = copy.deepcopy(state["input_calibration"])
    if any(not torch.isfinite(value).all() for value in calibrated.state_dict().values()):
        raise ValueError("Nonfinite bootstrap weights")
    calibrated.eval()
    return calibrated, config, state, binding["files"][name]


def evaluate(directory, output, trials=(0,), which="final", mode="deterministic", max_actions=220):
    if Path(output).exists():
        raise FileExistsError("Use a fresh bootstrap evaluation directory")
    student, config, state, digest = load_run(directory, which)
    if (not 1 <= len(trials) <= 3 or len(set(trials)) != len(trials)
            or any(type(trial) is not int for trial in trials)
            or not set(trials) <= set(config.train_trials)
            or mode not in ("deterministic", "sample")
            or type(max_actions) is not int or not 1 <= max_actions <= 220):
        raise ValueError("Bootstrap evaluation requires 1–3 TRAIN starts and at most 220 actions")
    sources = source_hashes()
    encoder = make_encoder(config)
    if encoder.manifest != state["encoder_manifest"]:
        raise ValueError("Evaluation encoder differs from feature extraction")
    output = fresh_directory(output)
    helper = online_helpers()
    write_json(output / "manifest.json", dict(
        kind=KIND, checkpoint_sha256=digest, checkpoint=which, config=config.to_dict(),
        semantic_gain=state["semantic_gain"],
        proprio_gain=state["proprio_gain"],
        proprio_gain_transform=state["proprio_gain_transform"],
        source_sha256=sources, trials=list(trials), action_selection=mode,
        max_actions=max_actions, calibration_training_trial_ids=[0],
        qualification_evidence=False, long_run_authorized=False,
    ))
    before = {key: value.clone() for key, value in student.state_dict().items()}
    raw = helper.PearLibero(
        config.pear_root, config.simulator_python, config.suite, config.task_id,
        record_dir=str(output / "videos"), teacher_context_mode="one_transition",
        action_contract="upstream",
    )
    env = helper.DiagnosticEnvironment(raw, encoder, output / "videos")
    results, error, cleanup_error = [], None, None
    try:
        results = helper.evaluate_student(env, student, config, list(trials), mode,
                                          output, max_actions)
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        try:
            env.close()
        except Exception as exc:
            cleanup_error = dict(type=type(exc).__name__, message=str(exc))
        unchanged = all(torch.equal(value, student.state_dict()[key])
                        for key, value in before.items())
        source_unchanged = source_hashes() == sources
        write_json(output / "summary.json", dict(
            kind=KIND, checkpoint_sha256=digest, episodes=results, error=error,
            semantic_gain=state["semantic_gain"],
            proprio_gain=state["proprio_gain"],
            proprio_gain_transform=state["proprio_gain_transform"],
            successes=sum(row["success"] for row in results), requested_episodes=len(trials),
            new_teacher_queries=0, optimizer_updates=0, weights_unchanged=unchanged,
            source_unchanged=source_unchanged, cleanup_error=cleanup_error,
            video_recordings=env.recordings,
            qualification_evidence=False, long_run_authorized=False,
        ))
        if not unchanged:
            raise RuntimeError("Frozen bootstrap evaluation changed model weights")
        if not source_unchanged:
            raise RuntimeError("Bootstrap evaluation source files changed")
        if cleanup_error is not None and error is None:
            raise RuntimeError("Bootstrap evaluation cleanup failed")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-features")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--reference-root", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    training = commands.add_parser("train")
    training.add_argument("--feature-cache", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--updates", type=int, default=400)
    training.add_argument("--semantic-gain", type=float, default=1.,
                          help="Fixed semantic-block gain in (0, 1]")
    training.add_argument("--proprio-gain", type=float, default=1.,
                          help="Fresh warmstart: fixed previous/current proprio gain in (0, 20]")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--run", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--trials", nargs="+", type=int, default=[0])
    evaluation.add_argument("--checkpoint", choices=("initial", "final"), default="final")
    evaluation.add_argument("--mode", choices=("deterministic", "sample"), default="deterministic")
    evaluation.add_argument("--max-actions", type=int, default=220)
    args = parser.parse_args()
    if args.command == "prepare-features":
        output = prepare_features(Config.load(args.config), args.reference_root, args.output)
    elif args.command == "train":
        output = train(args.feature_cache, args.output, args.updates, args.semantic_gain,
                       args.proprio_gain)
    else:
        output = evaluate(args.run, args.output, args.trials, args.checkpoint,
                          args.mode, args.max_actions)
    print(json.dumps(dict(output=str(output), qualification_evidence=False)))


if __name__ == "__main__":
    main()
