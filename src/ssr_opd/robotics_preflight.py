"""Verify evidence before a long robotics run; never infer competence from a flag.

The manifest binds the candidate, initialization, learning controls, pilot plan,
controller contract and all three frozen-policy pilots. Every JSON artifact repeats
the manifest's architecture, config_sha256, checkpoint_sha256 and source_sha256.
Artifact paths are relative to the manifest (absolute paths also work). This is
an integrity/acceptance gate for measured evidence, not an evidence generator.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .diagnostic_continuation import load_verified_replay_chain
from .policy import Student
from .teacher_protocol import (
    configured_manifest,
    configured_parameters,
    protocol_sha256,
    verify_protocol,
)
from .vision_conditioning import camera_feature_ranges
from .vlm import SMOLVLM_MODEL, SMOLVLM_REVISION, encoder_preprocessing_manifest

ARCHITECTURE = "hybrid-gripper-standardized-v1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATHS = tuple(
    f"src/ssr_opd/{name}.py" for name in (
        "policy", "hybrid_distribution", "feature_normalization", "pear", "sim_worker",
        "robot_sim", "trainer", "losses", "experiment", "vlm", "config", "export",
        "robotics_preflight", "cli", "covariance_annealing", "observation_archive",
        "execution_history", "teacher_control_contract", "replay_identity",
        "teacher_actions", "handoff", "handoff_runtime", "teacher_protocol",
        "async_teacher", "replay", "types",
        "transition_history", "teacher_prompt_budget", "vision_conditioning",
        "diagnostic_continuation",
    )
) + ("scripts/diagnose_student_conditioning.py", "scripts/check_robotics_candidate.py",
     "scripts/run_robotics_long.py")
UPSTREAM_CONTROLLER = "upstream/pear/envs/libero/controller.py"
UPSTREAM_RUNTIME = (
    UPSTREAM_CONTROLLER, "upstream/pear/envs/libero/env.py",
    "upstream/pear/agent_loop/protocol.py",
)
UPSTREAM_PROMPTS = (
    "upstream/pear/envs/system_prompt.md", "upstream/pear/envs/libero/environment_prompt.md",
)
NATIVE_HORIZONS = {
    "libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520,
}
ARTIFACTS = {"checkpoint", "conditioning", "controller_contract", "teacher_pilot", "student_pilot",
             "teacher_protocol", "pilot_plan", "initial_checkpoint", "initial_student_pilot"}
# Text hidden width of the exact pinned 256M encoder. Unknown models/revisions
# require an explicit schema update; preflight never infers width from a candidate.
ENCODER_WIDTHS = {(SMOLVLM_MODEL, SMOLVLM_REVISION): 576}


def _require(condition, message):
    if not condition:
        raise ValueError(f"Robotics preflight: {message}")


def canonical_config_sha256(config) -> str:
    """Digest every resolved configuration field, including data splits and paths."""
    payload = config.to_dict() if hasattr(config, "to_dict") else config
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_state_sha256(state) -> str:
    """Content digest for checking frozen inference, independent of torch.save metadata."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def source_hashes(config) -> dict[str, str]:
    """Bind evidence to the actual implementation, including the native controller."""
    paths = {name: PROJECT_ROOT / name for name in SOURCE_PATHS}
    paths.update({name: Path(config.pear_root) / name.removeprefix("upstream/")
                  for name in (*UPSTREAM_RUNTIME, *UPSTREAM_PROMPTS)})
    try:
        return {name: sha256_file(path) for name, path in paths.items()}
    except OSError as exc:
        raise ValueError(f"Robotics preflight: required source unavailable: {exc}") from exc


def _finite_tree(value, label):
    if isinstance(value, float):
        _require(math.isfinite(value), f"{label} contains a nonfinite number")
    elif isinstance(value, dict):
        for key, item in value.items():
            _finite_tree(item, f"{label}.{key}")
    elif isinstance(value, list):
        for item in value:
            _finite_tree(item, label)


def _json(payload, label):
    try:
        value = json.loads(payload)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Robotics preflight: invalid {label} JSON") from exc
    _require(isinstance(value, dict), f"{label} must be a JSON object")
    _finite_tree(value, label)
    return value


def _number(value, label, minimum=None):
    _require(type(value) in (int, float) and math.isfinite(value), f"{label} must be finite")
    _require(minimum is None or value >= minimum, f"{label} must be >= {minimum}")
    return value


def _integer(value, label, minimum=0):
    _require(type(value) is int and value >= minimum, f"{label} must be an integer >= {minimum}")
    return value


def _identifiers(value, label):
    _require(isinstance(value, list) and value, f"{label} must be a nonempty list")
    _require(all(isinstance(item, str) and item for item in value), f"{label} needs string IDs")
    _require(len(set(value)) == len(value), f"{label} contains duplicate IDs")
    return set(value)


def _binding(evidence, manifest, label):
    _require(evidence.get("schema_version") == 1, f"{label} requires schema_version 1")
    for field in ("architecture", "config_sha256", "checkpoint_sha256", "source_sha256"):
        _require(evidence.get(field) == manifest[field], f"{label} has stale/missing {field}")


def validate_checkpoint_calibration(checkpoint, config, expected_encoder):
    """Share continuous calibration checks across candidate gates and bounded reuse."""
    metadata = checkpoint.get("input_calibration")
    history = config.vlm_history_mode == "one_transition"
    calibration_kind = ("continuous-history-v5-fixed-physical-v1" if history
                        else "continuous-v4-fixed-physical-v1")
    _require(isinstance(metadata, dict)
             and metadata.get("kind") == calibration_kind,
             "checkpoint needs matching fixed physical calibration provenance")
    unique = _integer(metadata.get("unique_observations"), "calibration unique observations", 3)
    _integer(metadata.get("observations"), "calibration observations", unique)
    trials = metadata.get("training_trial_ids")
    _require(isinstance(trials, list) and len(trials) >= 3
             and all(type(trial) is int for trial in trials)
             and len(set(trials)) == len(trials)
             and set(trials) <= set(config.train_trials),
             "calibration needs at least three unique training trial IDs")
    for name in ("feature_schema", "semantic_dim", "spatial_side"):
        _require(metadata.get(name) == expected_encoder[name],
                 f"calibration schema mismatch: {name}")
    _require(metadata.get("min_scale") == 0.05, "calibration semantic scale floor must be 0.05")
    state = checkpoint["model"]
    mean, scale = state["input_normalizer.mean"], state["input_normalizer.scale"]
    width = expected_encoder["feature_dim"]
    semantic = expected_encoder["semantic_dim"]
    observation_width = expected_encoder.get("observation_feature_dim", width)
    proprio = observation_width - expected_encoder["proprio_dim"]
    _require(mean.shape == scale.shape == (width,), "calibration buffer dimensions are invalid")
    _require(bool((scale[:semantic] >= 0.05).all()),
             "semantic calibration scale is below its floor")
    expected_mean, expected_scale = mean.clone(), scale.clone()
    expected_mean[semantic:proprio], expected_scale[semantic:proprio] = 0.5, 0.5
    expected_scale[proprio:proprio + 3] = 1.0
    expected_mean[proprio + 3:proprio + 9], expected_scale[proprio + 3:proprio + 9] = 0.0, 1.0
    expected_mean[proprio + 9], expected_scale[proprio + 9] = 0.5, 0.5
    expected_mean[proprio + 10], expected_scale[proprio + 10] = 0.0, 1.0
    if history:
        _require(metadata.get("history_mode") == "one_transition"
                 and metadata.get("observation_feature_dim") == observation_width
                 and metadata.get("shared_observation_transform") is True,
                 "history calibration must share the observation transform")
        _integer(metadata.get("unique_frames"), "calibration unique frames", 3)
        _require(metadata.get("action_contract", "bounded") == config.robot_action_contract,
                 "history calibration action contract mismatch")
        expected_mean[observation_width:2 * observation_width] = expected_mean[:observation_width]
        expected_scale[observation_width:2 * observation_width] = expected_scale[:observation_width]
        expected_mean[-8:], expected_scale[-8:] = 0.0, 1.0
    _require(torch.equal(mean, expected_mean) and torch.equal(scale, expected_scale),
             "physical feature calibration must use fixed RGB/proprioception scaling")


def _checkpoint(payload, manifest):
    try:
        checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        spec = checkpoint["model_spec"]
        _require(spec.get("gripper_mode") == "categorical", "checkpoint needs categorical gripper")
        _require(spec.get("feature_normalization") == "standardize",
                 "checkpoint needs standardized observation features")
        _require(spec.get("min_action_std") == 0.001,
                 "checkpoint needs explicit corrected min_action_std=0.001")
        _require(spec.get("kind") == "samples" and spec.get("action_dim") == 7,
                 "checkpoint must model six arm dimensions and a ternary gripper")
        _require(isinstance(checkpoint.get("config"), dict),
                 "checkpoint needs its complete configuration, not only a digest")
        _require(checkpoint.get("source_sha256") == manifest["source_sha256"],
                 "checkpoint training source binding is missing or stale")
        digest = canonical_config_sha256(checkpoint["config"])
        _require(digest == manifest["config_sha256"], "checkpoint configuration binding mismatch")
        config = Config(**checkpoint["config"])
        _configuration(config)
        if config.teacher_context_mode == "one_transition":
            verify_protocol(checkpoint.get("teacher_context_manifest"),
                            configured_manifest(config, require_explicit=True))
        width = ENCODER_WIDTHS.get((config.vlm_model, config.vlm_revision))
        _require(width is not None, "encoder model/revision has no verified feature-width schema")
        expected_encoder = encoder_preprocessing_manifest(
            config.vlm_model, config.vlm_revision, width,
            config.vlm_spatial_side, config.vlm_state_encoding,
            **({"history_mode": config.vlm_history_mode}
               if config.vlm_history_mode != "none" else {}),
            **({"action_contract": config.robot_action_contract}
               if config.robot_action_contract != "bounded" else {}),
        )
        feature_dim = expected_encoder["feature_dim"]
        _require(spec.get("feature_dim") == feature_dim and spec.get("image_side", 0) == 0,
                 "checkpoint feature dimension disagrees with continuous encoder configuration")
        for name, expected, default in (
            ("hidden", config.hidden, 128),
            ("components", config.components, 4),
            ("mean_initialization", config.student_mean_initialization, "default"),
            ("initial_action_std", config.student_initial_action_std, None),
            ("covariance_mode", config.student_covariance_mode, "learned"),
            ("fixed_action_std", config.student_fixed_action_std, None),
        ):
            _require(spec.get(name, default) == expected,
                     f"checkpoint model/config mismatch: {name}")
        encoder = checkpoint.get("encoder_manifest")
        _require(isinstance(encoder, dict), "continuous checkpoint requires its encoder manifest")
        for name, expected in expected_encoder.items():
            _require(encoder.get(name) == expected,
                     f"checkpoint encoder manifest mismatch: {name}")
        validate_checkpoint_calibration(checkpoint, config, expected_encoder)
        state = checkpoint["model"]
        _require(all(torch.isfinite(tensor).all().item() for tensor in state.values()),
                 "checkpoint contains nonfinite model state")
        fitted = state.get("input_normalizer.fitted")
        _require(isinstance(fitted, torch.Tensor) and fitted.numel() == 1
                 and fitted.dtype == torch.bool and fitted.item(),
                 "checkpoint normalizer has not been fitted")
        with torch.random.fork_rng(devices=[]):
            student = Student(**spec)
            student.load_state_dict(state, strict=True)
            student.eval()
            with torch.no_grad():
                action = student.deterministic_action_tensor(student.input_normalizer.mean[None])
        _require(action.shape == (1, 7) and torch.isfinite(action).all().item()
                 and action[0, -1].item() in (-1, 0, 1), "checkpoint action contract is invalid")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Robotics preflight: invalid corrected checkpoint: {exc}") from exc
    return checkpoint


def _verified_source(evidence, checkpoint, config):
    proof = evidence.get("source_provenance")
    _require(isinstance(proof, dict) and proof.get("kind") == "verified-pear-http-replay-v1",
             "conditioning needs verified PEAR HTTP replay provenance")
    _require(checkpoint.get("source_provenance") == proof,
             "candidate and conditioning source provenance differ")
    _require(proof.get("http_response_derivation_verified") is True,
             "conditioning lacks verified HTTP response-derived targets")
    _require(isinstance(proof.get("directory"), str) and proof["directory"],
             "conditioning source directory is missing")
    directory = Path(proof["directory"]).resolve()
    for name, field in (("checkpoint.pt", "checkpoint_sha256"),
                        ("continuation-integrity.json", "integrity_sha256")):
        _require(sha256_file(directory / name) == proof.get(field),
                 f"conditioning source {name} hash mismatch")
    # Re-read and derive every saved target from its original raw PEAR HTTP
    # response. A JSON boolean or a self-reported model alias is not this proof.
    verified = load_verified_replay_chain(directory, require_teacher_evidence=True)
    _require(verified.get("http_response_derivation_verified") is True,
             "source chain has no verified HTTP response derivation")
    records = {trace["uid"]: trace["record_sha256"]
               for node in verified["nodes"] for trace in node["traces"]}
    _require(records and proof.get("records") == records,
             "conditioning raw-record hash coverage differs from its source chain")
    source = verified["state"]
    source_config = Config(**source["config"])
    for field in ("environment", "suite", "task_id", "student_encoder", "vlm_model",
                  "vlm_revision", "vlm_spatial_side", "vlm_state_encoding", "vlm_history_mode",
                  "robot_action_contract", "train_trials", "validation_trials", "test_trials"):
        _require(getattr(source_config, field) == getattr(config, field),
                 f"conditioning source changes replay interpretation: {field}")
    expected_protocol = configured_manifest(config, require_explicit=True)
    verify_protocol(source.get("teacher_context_manifest"), expected_protocol)
    _require(source.get("encoder_manifest") == checkpoint.get("encoder_manifest"),
             "conditioning source encoder differs from the candidate")
    raw = verified["raw_records"]
    _require(set(raw) == set(records), "conditioning source has incomplete verified raw records")
    known_episodes = {record["metadata"]["episode_id"] for record in raw.values()}
    for field in ("fit_episode_ids", "calibration_episode_ids"):
        _require(set(evidence[field]) <= known_episodes,
                 f"conditioning {field} has no verified source observations")
    return raw


def _paired_interval(groups, label):
    _require(len(groups) >= 3, f"{label} needs at least three held-out episodes")
    gains = np.array([np.mean(groups[key]) for key in sorted(groups)], dtype=np.float64)
    draws = np.random.default_rng(7).choice(gains, size=(2000, len(gains)), replace=True).mean(1)
    lower, upper = np.quantile(draws, [.025, .975])
    _require(np.isfinite(draws).all() and lower > 0,
             f"{label} fails: paired episode bootstrap 95% CI lower bound <= 0")
    return dict(episode_count=len(groups), mean_nll_gain=float(gains.mean()),
                paired_bootstrap_95_ci=[float(lower), float(upper)], seed=7, resamples=2000)


def _visual_controls(evidence, checkpoint, raw):
    rows = {row["uid"]: row for row in evidence["observations"]}
    camera = evidence.get("camera_conditioning")
    _require(isinstance(camera, dict) and camera.get("kind") == "camera-only-permutation-v1",
             "conditioning requires a camera-only control")
    encoder = checkpoint["encoder_manifest"]
    expected_ranges = [list(pair) for pair in camera_feature_ranges(encoder)]
    _require(camera.get("feature_schema") == encoder["feature_schema"]
             and camera.get("camera_ranges") == expected_ranges,
             "camera control uses a different feature schema or camera range")
    control_rows = camera.get("observations")
    _require(isinstance(control_rows, list) and len(control_rows) == len(rows)
             and all(isinstance(row, dict) for row in control_rows),
             "camera control must cover every held-out observation")
    by_uid = {row.get("uid"): row for row in control_rows}
    _require(set(by_uid) == set(rows), "camera control has missing or duplicate observations")
    permuted, groups = [], {}
    for uid, row in by_uid.items():
        base = rows[uid]
        _require(uid in raw, "conditioning observation is not in the verified source")
        source = row.get("permuted_from_uid")
        _require(source in rows and source != uid,
                 "camera permutation contains a fixed/unknown row")
        record, alternate = raw[uid], raw[source]
        instruction = record["observation"].context["instruction"]
        valid = (int(record["observation"].features[-1])
                 if encoder.get("history_mode") == "one_transition" else 0)
        alternate_valid = (int(alternate["observation"].features[-1])
                           if encoder.get("history_mode") == "one_transition" else 0)
        instruction_sha256 = hashlib.sha256(instruction.encode()).hexdigest()
        _require(instruction == alternate["observation"].context["instruction"]
                 and valid == alternate_valid
                 and row.get("instruction_sha256") == instruction_sha256
                 and row.get("history_valid") == valid,
                 "camera permutation changes task/history or lacks raw instruction binding")
        for field in ("episode_id", "trial_id"):
            _require(row.get(field) == base[field] == record["metadata"][field],
                     f"camera control differs from source {field}")
        _require(row.get("matched_nll") == base["matched_nll"],
                 "camera and whole-input controls disagree on matched likelihood")
        groups.setdefault(base["episode_id"], []).append(
            _number(row.get("camera_permuted_nll"), "camera_permuted_nll") - base["matched_nll"],
        )
        permuted.append(source)
    _require(set(permuted) == set(rows) and len(set(permuted)) == len(permuted),
             "camera permutation is not a held-out bijection")
    camera_result = _paired_interval(groups, "camera conditioning")
    control = evidence.get("proprio_control")
    _require(isinstance(control, dict) and control.get("kind") == "fitted-proprio-only-nll-v1"
             and control.get("image_replacement") == "fit-only-mean",
             "conditioning requires a fitted proprio-only likelihood control")
    for field in ("fit_episode_ids", "calibration_episode_ids"):
        _require(control.get(field) == evidence[field], f"proprio control changes {field}")
    training = evidence.get("training_protocol")
    _require(isinstance(training, dict) and checkpoint.get("training_protocol") == training,
             "candidate needs its matched-budget training protocol")
    for field in ("updates", "batch_size", "learning_rate", "seed"):
        if field == "learning_rate":
            _number(training.get(field), f"training protocol {field}", 0)
        else:
            _integer(training.get(field), f"training protocol {field}")
        _require(control.get(field) == training[field], f"proprio control changes {field}")
    _require(training["updates"] > 0 and training["batch_size"] > 0
             and training["learning_rate"] > 0, "training protocol must have positive fit budget")
    controls = control.get("observations")
    _require(isinstance(controls, list) and len(controls) == len(rows)
             and all(isinstance(row, dict) for row in controls),
             "proprio control must cover every held-out observation")
    controls_by_uid = {row.get("uid"): row for row in controls}
    _require(set(controls_by_uid) == set(rows),
             "proprio control has missing/duplicate observations")
    groups = {}
    for uid, row in controls_by_uid.items():
        base = rows[uid]
        for field in ("episode_id", "trial_id", "matched_nll"):
            _require(row.get(field) == base[field], f"proprio control mismatches {field}")
        groups.setdefault(base["episode_id"], []).append(
            _number(row.get("proprio_only_nll"), "proprio_only_nll") - base["matched_nll"],
        )
    reference = control.get("control_checkpoint")
    _require(isinstance(reference, dict) and isinstance(reference.get("path"), str),
             "proprio control requires its saved fitted checkpoint")
    payload = Path(reference["path"]).read_bytes()
    _require(hashlib.sha256(payload).hexdigest() == reference.get("sha256"),
             "proprio control checkpoint hash mismatch")
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    initial_sha = checkpoint.get("initial_checkpoint_sha256")
    _require(saved.get("model_spec") == checkpoint["model_spec"]
             and saved.get("updates") == training["updates"]
             and isinstance(initial_sha, str) and len(initial_sha) == 64
             and saved.get("initial_checkpoint_sha256") == initial_sha
             and control.get("initial_checkpoint_sha256") == initial_sha,
             "proprio control changed the model, initialization or optimizer budget")
    fit_uids = control.get("fit_uids")
    expected_fit = {uid for uid, record in raw.items()
                    if record["metadata"]["episode_id"] in evidence["fit_episode_ids"]}
    _require(isinstance(fit_uids, list) and fit_uids and len(set(fit_uids)) == len(fit_uids)
             and set(fit_uids) == expected_fit,
             "proprio control fit observations differ from the verified fitting split")
    fitting = torch.as_tensor(np.stack([raw[uid]["observation"].features for uid in fit_uids]))
    expected_fill = torch.cat([fitting[:, start:stop].mean(0) for start, stop in expected_ranges])
    _require(isinstance(saved.get("image_fill_values"), torch.Tensor)
             and torch.equal(saved["image_fill_values"], expected_fill)
             and hashlib.sha256(expected_fill.numpy().tobytes()).hexdigest()
             == control.get("image_fill_sha256"),
             "proprio image replacement was not computed only from fitting observations")
    with torch.random.fork_rng(devices=[]):
        Student(**saved["model_spec"]).load_state_dict(saved["model"], strict=True)
    _require(all(torch.isfinite(tensor).all().item() for tensor in saved["model"].values()),
             "proprio control contains nonfinite weights")
    for name in ("mean", "scale", "fitted"):
        key = "input_normalizer." + name
        _require(torch.equal(saved["model"][key], checkpoint["model"][key]),
                 "proprio control changed the candidate feature calibration")
    return dict(camera=camera_result, proprio=_paired_interval(groups, "vision versus proprio"))


def _conditioning(evidence, config, checkpoint):
    fit = _identifiers(evidence.get("fit_episode_ids"), "conditioning fit_episode_ids")
    calibration = _identifiers(evidence.get("calibration_episode_ids"),
                               "conditioning calibration_episode_ids")
    rows = evidence.get("observations")
    _require(isinstance(rows, list) and rows, "conditioning needs per-observation NLL evidence")
    uids, permuted, groups = [], [], {}
    for row in rows:
        _require(isinstance(row, dict), "conditioning observations must be objects")
        uid, episode, source = row.get("uid"), row.get("episode_id"), row.get("permuted_from_uid")
        _require(all(isinstance(s, str) and s for s in (uid, episode, source)),
                 "conditioning observations need UID, episode_id and permutation mapping")
        _require(_integer(row.get("trial_id"), "conditioning trial_id") in config.train_trials,
                 "conditioning uses a trial outside the training split")
        _require(episode not in fit | calibration,
                 "conditioning holdout leaks fit/calibration episodes")
        _require(uid != source, "conditioning permutation contains an unchanged observation")
        matched = _number(row.get("matched_nll"), "matched_nll")
        shuffled = _number(row.get("permuted_nll"), "permuted_nll")
        groups.setdefault(episode, []).append(shuffled - matched)
        uids.append(uid)
        permuted.append(source)
    _require(len(set(uids)) == len(uids), "conditioning contains duplicate observation UIDs")
    _require(len(set(permuted)) == len(permuted) and set(permuted) == set(uids),
             "conditioning permutation must be a bijection of held-out observations")
    _require(len(groups) >= 3, "conditioning needs at least three held-out episodes")
    gains = np.array([np.mean(groups[key]) for key in sorted(groups)], dtype=np.float64)
    rng = np.random.default_rng(7)
    bootstrap = rng.choice(gains, size=(2000, len(gains)), replace=True).mean(axis=1)
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    _require(np.isfinite(bootstrap).all() and lower > 0,
             "observation conditioning fails: paired episode bootstrap 95% CI lower bound <= 0")
    physical = evidence.get("physical_errors")
    _require(isinstance(physical, dict), "conditioning needs physical-unit errors")
    for field in ("translation_mae_cm", "rotation_mae_rad"):
        values = physical.get(field)
        _require(isinstance(values, list) and len(values) == 3, f"{field} needs three axis errors")
        for value in values:
            _number(value, field, 0)
    matrix = physical.get("gripper_confusion")
    _require(isinstance(matrix, list) and len(matrix) == 3
             and all(isinstance(row, list) and len(row) == 3 for row in matrix),
             "gripper_confusion must be a close/hold/open 3x3 count matrix")
    counts = [_integer(value, "gripper_confusion") for row in matrix for value in row]
    _require(sum(counts) >= len(rows), "gripper_confusion does not cover held-out observations")
    raw = _verified_source(evidence, checkpoint, config)
    controls = _visual_controls(evidence, checkpoint, raw)
    return {"episode_count": len(groups), "mean_nll_gain": float(gains.mean()),
            "paired_bootstrap_95_ci": [float(lower), float(upper)], "seed": 7, "resamples": 2000,
            "verified_http_source": True, "visual_controls": controls}


def _contract(evidence, config):
    _require(evidence.get("controller") == "pear.envs.libero.controller.MotionController"
             and evidence.get("backend") == "native_libero",
             "contract must use native LIBERO controller")
    _require(_integer(evidence.get("trial_id"), "contract trial_id") in config.train_trials,
             "controller contract must use a training trial")
    rows = evidence.get("measurements")
    phases = ("open", "hold_after_open", "close", "hold_after_close")
    _require(isinstance(rows, list) and len(rows) == 4
             and all(isinstance(row, dict) for row in rows)
             and [row.get("phase") for row in rows] == list(phases),
             "contract needs measured open, hold-after-open, close, hold-after-close sequence")
    previous = None
    for row, request in zip(rows, (1, 0, -1, 0), strict=True):
        _require(_number(row.get("requested_gripper"), "requested_gripper") == request,
                 "contract must exercise exact close/hold/open commands")
        _integer(row.get("native_steps"), "contract native_steps", 1)
        gap = _number(row.get("gap_cm"), "contract gap_cm", 0)
        before = _number(row.get("command_before"), "contract command_before")
        after = _number(row.get("command_after"), "contract command_after")
        _require(-1 <= before <= 1 and -1 <= after <= 1, "native gripper command out of bounds")
        if previous is not None:
            _require(before == previous, "controller measurement sequence is discontinuous")
        if request == 1:
            _require(gap > 6 and after == 1, "native open contract failed: gap must exceed 6 cm")
        elif request == -1:
            _require(gap < 1 and after == -1,
                     "native close contract failed: gap must be under 1 cm")
        else:
            _require(before == after, "exact hold must preserve the preceding native command")
            _require((gap > 6 if after == 1 else gap < 1),
                     "exact hold must preserve the measured open/closed gap")
        previous = after


def _pilot(evidence, config, actor, *, trials, plan_sha256, checkpoint_sha256,
           model_sha256, minimum_successes=4):
    _require(evidence.get("actor") == actor, f"{actor} pilot actor mismatch")
    _require(evidence.get("pilot_plan_sha256") == plan_sha256,
             f"{actor} pilot differs from the predeclared plan")
    _require(evidence.get("evaluated_checkpoint_sha256") == checkpoint_sha256
             and evidence.get("weights_before_sha256") == model_sha256
             and evidence.get("weights_after_sha256") == model_sha256,
             f"{actor} pilot did not preserve the exact frozen checkpoint")
    _require(_integer(evidence.get("training_updates"), f"{actor} pilot training_updates") == 0,
             f"{actor} pilot cannot update the policy")
    if actor == "student":
        _require(evidence.get("action_selection") == "deterministic",
                 "student pilot must use the predeclared deterministic action selection")
    episodes = evidence.get("episode_records")
    _require(isinstance(episodes, list) and len(episodes) == 5,
             f"{actor} pilot requires five full-horizon episodes")
    expected_trials, trials, successes = trials, [], 0
    for episode in episodes:
        _require(isinstance(episode, dict), f"{actor} pilot episode must be an object")
        trial = _integer(episode.get("seed"), f"{actor} pilot seed")
        _require(trial in config.train_trials, f"{actor} pilot leaks outside the training split")
        trials.append(trial)
        _require(episode.get("completed") is True, f"{actor} pilot has an aborted episode")
        success = episode.get("success")
        _require(type(success) is bool, f"{actor} pilot success must be boolean")
        successes += success
        native = _integer(episode.get("native_steps"), f"{actor} pilot native_steps", 1)
        horizon = NATIVE_HORIZONS[config.suite]
        _require(episode.get("native_step_limit") == horizon and native <= horizon,
                 f"{actor} pilot native horizon does not match the task suite")
        _require(native == horizon or success, f"{actor} pilot truncated a failed episode")
        expected_reason = "success" if success else "environment_done"
        _require(episode.get("termination_reason") == expected_reason,
                 f"{actor} pilot has an invalid termination reason")
        _integer(episode.get("steps"), f"{actor} pilot steps", 1)
        _require(_number(episode.get("seconds"), f"{actor} pilot seconds", 0) > 0,
                 f"{actor} pilot must record elapsed simulation time")
    _require(len(set(trials)) == len(trials), f"{actor} pilot repeats a training trial")
    _require(trials == expected_trials, f"{actor} pilot changed the predeclared training starts")
    _require(successes >= minimum_successes,
             f"{actor} pilot needs at least {minimum_successes}/5 task successes")
    moves = sum(episode["steps"] for episode in episodes)
    for key, expected in {
        "episodes": len(episodes), "completed_episodes": len(episodes), "successes": successes,
        "aborted_episodes": 0, "hold_decisions": 0,
        "teacher_queries": moves if actor == "teacher" else 0,
        "teacher_executed_moves": moves if actor == "teacher" else 0,
        "student_executed_moves": moves if actor == "student" else 0,
    }.items():
        _require(_integer(evidence.get(key), f"{actor} pilot {key}") == expected,
                 f"{actor} pilot {key} inconsistent with independent actor episodes")
    steps = evidence.get("step_records")
    _require(isinstance(steps, list) and len(steps) == moves,
             f"{actor} pilot needs all executed step records")
    for step in steps:
        _require(isinstance(step, dict) and step.get("actor") == actor
                 and step.get("executed") is True and step.get("seed") in trials,
                 f"{actor} pilot includes an invalid or assisted step")
        _number(step.get("latency_ms"), f"{actor} pilot latency_ms", 0)
    for episode in episodes:
        indices = [step.get("step") for step in steps if step["seed"] == episode["seed"]]
        _require(indices == list(range(episode["steps"])),
                 f"{actor} pilot step sequence is incomplete")
    return {"episodes": len(episodes), "successes": successes, "trial_ids": trials}


def validate_initial_checkpoint(payload, checkpoint, evidence):
    """Bind the untouched initialization before any native baseline evaluation."""
    digest = hashlib.sha256(payload).hexdigest()
    _require(checkpoint.get("initial_checkpoint_sha256") == digest
             and evidence.get("initial_checkpoint_sha256") == digest,
             "candidate lacks its exact pre-update initial checkpoint binding")
    initial = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    _require(initial.get("initialization_kind") == "fresh-before-first-update"
             and initial.get("offline_updates") == 0,
             "initial checkpoint must precede all candidate optimizer updates")
    for field in ("model_spec", "config", "encoder_manifest", "input_calibration"):
        _require(initial.get(field) == checkpoint.get(field),
                 f"initial checkpoint changed candidate {field}")
    for name in ("mean", "scale", "fitted"):
        key = "input_normalizer." + name
        _require(torch.equal(initial["model"][key], checkpoint["model"][key]),
                 "initial baseline uses different feature calibration")
    _require(all(torch.isfinite(tensor).all().item() for tensor in initial["model"].values()),
             "initial checkpoint contains nonfinite model state")
    with torch.random.fork_rng(devices=[]):
        Student(**initial["model_spec"]).load_state_dict(initial["model"], strict=True)
    _require(model_state_sha256(initial["model"]) != model_state_sha256(checkpoint["model"]),
             "candidate is identical to its pre-update baseline")
    return initial


def _pilot_plan(evidence, config, initial_sha256):
    _require(evidence.get("kind") == "pear-vision-five-start-preflight-v2"
             and evidence.get("prepared_before_pilots") is True,
             "pilots require their predeclared five-start plan")
    trials = evidence.get("trial_ids")
    _require(isinstance(trials, list) and len(trials) == 5
             and all(type(trial) is int for trial in trials)
             and len(set(trials)) == 5 and set(trials) <= set(config.train_trials),
             "pilot plan requires five distinct training starts")
    _require(evidence.get("minimum_successes") == 4
             and evidence.get("initial_checkpoint_sha256") == initial_sha256
             and evidence.get("student_action_selection") == "deterministic"
             and _integer(evidence.get("training_updates"), "plan training_updates") == 0
             and evidence.get("initial_baseline_rule") == "strict_success_count_gain",
             "pilot plan changes the frozen-policy acceptance rules")
    return trials


def _teacher_protocol(evidence, config):
    expected = configured_manifest(config, require_explicit=True)
    verify_protocol(evidence.get("request_manifest"), expected)
    _require(evidence.get("request_contract_sha256") == protocol_sha256(expected),
             "teacher request contract digest mismatch")
    observed = evidence.get("observed_model_identity")
    _require(isinstance(observed, dict) and observed.get("id") == config.teacher_model,
             "teacher protocol requires the observed served model identity")
    # /models exposes an alias and optional root/context fields. This is useful
    # drift detection, but must never be mislabeled loaded-weight attestation.
    _require(evidence.get("runtime_attestation") == "not_proven_by_models_response",
             "teacher protocol must distinguish model discovery from runtime attestation")
    return dict(request_manifest=expected, observed_model_identity=observed,
                runtime_attestation=evidence["runtime_attestation"])


def _configuration(config):
    configured_parameters(config, require_explicit=True)
    _require(config.environment == "pear_libero" and config.mode == "opd",
             "gate requires real LIBERO distributional OPD")
    _require(config.student_encoder == "smolvlm"
             and config.student_feature_normalization in ("auto", "standardize"),
             "gate requires a standardized frozen-VLM student")
    _require(config.vlm_state_encoding == "continuous",
             "robotics requires continuous angle encoding; legacy state encoding is blocked")
    _require(config.teacher_history_turns == 0
             and (config.teacher_context_mode == "one_transition")
             == (config.vlm_history_mode == "one_transition"),
             "teacher and vision student must have matching one-transition information")
    _require(config.suite in NATIVE_HORIZONS and config.max_steps >= NATIVE_HORIZONS[config.suite],
             "configured macro cap can truncate the native horizon")
    other_trials = set(config.validation_trials) | set(config.test_trials)
    _require(not (set(config.train_trials) & other_trials),
             "training pilot trials overlap validation/test trials")


def validate_candidate_evidence(config, checkpoint_path, conditioning_path) -> dict:
    """Check the candidate and offline evidence before spending time on robot pilots.

    This partial check does not authorize a long run. Only ``validate_preflight``
    also verifies successful native-controller and closed-loop pilot evidence.
    """
    _configuration(config)
    try:
        checkpoint_path = Path(checkpoint_path).resolve()
        payload = checkpoint_path.read_bytes()
        bindings = {
            "schema_version": 1, "architecture": ARCHITECTURE,
            "config_sha256": canonical_config_sha256(config),
            "checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
            "source_sha256": source_hashes(config),
        }
        evidence = _json(Path(conditioning_path).read_bytes(), "conditioning")
        _binding(evidence, bindings, "conditioning")
        checkpoint = _checkpoint(payload, bindings)
        conditioning = _conditioning(evidence, config, checkpoint)
    except OSError as exc:
        raise ValueError(f"Robotics preflight: required evidence unavailable: {exc}") from exc
    return {**bindings, "resolved_checkpoint_path": str(checkpoint_path),
            "verified_conditioning": conditioning}


def validate_preflight(config, report_path) -> dict:
    """Return a verified manifest and resolved checkpoint, or fail before launching.

    A passing report is valid only for these exact config, weights and sources.
    The caller must initialize from ``resolved_checkpoint_path``. Unit fixtures,
    offline loss reductions and historical legacy checkpoints cannot replace the
    measured native-controller contract and successful closed-loop pilots.
    """
    _configuration(config)
    path = Path(report_path).resolve()
    try:
        manifest = _json(path.read_bytes(), "manifest")
        _require(manifest.get("schema_version") == 1, "manifest requires schema_version 1")
        _require(manifest.get("architecture") == ARCHITECTURE, "unsupported legacy architecture")
        _require(manifest.get("config_sha256") == canonical_config_sha256(config),
                 "configuration digest mismatch")
        _require(manifest.get("source_sha256") == source_hashes(config),
                 "source hash mismatch or missing source; rerun affected evidence")
        refs = manifest.get("artifacts")
        _require(isinstance(refs, dict) and set(refs) == ARTIFACTS,
                 "manifest requires candidate, conditioning, controller contract, "
                 "both pilots and teacher protocol")
        artifacts, paths = {}, {}
        for name, reference in refs.items():
            _require(isinstance(reference, dict) and isinstance(reference.get("path"), str)
                     and reference["path"], f"{name} artifact needs a path and SHA256")
            target = (path.parent / reference["path"]).resolve()
            payload = target.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            _require(reference.get("sha256") == digest, f"{name} artifact hash mismatch")
            if name == "checkpoint":
                _require(manifest.get("checkpoint_sha256") == digest, "checkpoint digest mismatch")
            artifacts[name], paths[name] = payload, target
        checkpoint = _checkpoint(artifacts.pop("checkpoint"), manifest)
        initial_payload = artifacts.pop("initial_checkpoint")
        evidence = {name: _json(payload, name) for name, payload in artifacts.items()}
        for name, value in evidence.items():
            _binding(value, manifest, name)
        conditioning = _conditioning(evidence["conditioning"], config, checkpoint)
        _contract(evidence["controller_contract"], config)
        teacher_protocol = _teacher_protocol(evidence["teacher_protocol"], config)
        initial = validate_initial_checkpoint(initial_payload, checkpoint, evidence["conditioning"])
        initial_sha = hashlib.sha256(initial_payload).hexdigest()
        trials = _pilot_plan(evidence["pilot_plan"], config, initial_sha)
        plan_sha = sha256_file(paths["pilot_plan"])
        pilots = {actor: _pilot(
            evidence[f"{actor}_pilot"], config, actor, trials=trials, plan_sha256=plan_sha,
            checkpoint_sha256=manifest["checkpoint_sha256"],
            model_sha256=model_state_sha256(checkpoint["model"]),
        ) for actor in ("teacher", "student")}
        baseline = _pilot(
            evidence["initial_student_pilot"], config, "student", trials=trials,
            plan_sha256=plan_sha, checkpoint_sha256=initial_sha,
            model_sha256=model_state_sha256(initial["model"]), minimum_successes=0,
        )
        _require(pilots["student"]["successes"] > baseline["successes"],
                 "student did not improve success count over its frozen initial baseline")
        pilots["initial_student"] = baseline
    except OSError as exc:
        raise ValueError(f"Robotics preflight: required evidence unavailable: {exc}") from exc
    return {**manifest, "resolved_checkpoint_path": str(paths["checkpoint"]),
            "verified_conditioning": conditioning, "verified_pilots": pilots,
            "verified_teacher_protocol": teacher_protocol}
