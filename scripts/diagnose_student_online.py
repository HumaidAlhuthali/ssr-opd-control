"""Strictly bounded pure-OPD diagnostic, never a long-run/preflight launcher.

At most 16 labeled states and three collection/evaluation starts are permitted.
Feature calibration uses all configured training starts, without actions or labels. The
default optimizer ceiling is 1,600 updates; an explicit CPU-only ceiling of
4,000 supports short fit controls. The student executes before the teacher labels its saved
pre-action observation. Teacher samples are never executed. Optional evaluation
uses training starts only and reports truncated episodes explicitly.

--checkpoint loads weights only and starts fresh replay, optimizer, and counters.
--continue-from restores a verified completed diagnostic's learner state and RNG,
but starts fresh physics. Each continuation is explicitly invoked, capped at 16
new labels / 1600 updates, with lineage caps of 64 labels / 6400 updates.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import random
import sys
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ssr_opd.config import Config
from ssr_opd.diagnostic_continuation import (
    VERSION as CONTINUATION_VERSION,
)
from ssr_opd.diagnostic_continuation import (
    add_counts,
    bind_finished_run,
    capture_rng,
    load_continuation,
    load_restart_receipt,
    restore_rng,
    validate_optimizer,
    validate_restart_migration,
    zero_counts,
)
from ssr_opd.execution_history import execute_action
from ssr_opd.observation_archive import make_teacher_evidence, save_labeled_observation
from ssr_opd.pear import PearLibero, PearTeacher, encode_action
from ssr_opd.policy import Student
from ssr_opd.replay import Example
from ssr_opd.robotics_preflight import validate_checkpoint_calibration
from ssr_opd.teacher_protocol import context_kwargs, sampling_kwargs
from ssr_opd.trainer import DistillationTrainer
from ssr_opd.types import TeacherTarget
from ssr_opd.vlm import (
    FrozenVLMEncoder,
    VLMObservationEnvironment,
    encoder_preprocessing_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "_bounded_opd_teacher_control", Path(__file__).with_name("diagnose_teacher_control.py")
)
control = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = control
_SPEC.loader.exec_module(control)
Settings = control.Settings
INITIAL_STD = [0.25, 0.25, 0.25, 0.001, 0.001, 0.001]
FINAL_STD = [0.025, 0.025, 0.025, 0.001, 0.001, 0.001]


class DiagnosticEnvironment(VLMObservationEnvironment):
    """Keep calibration, collection, and evaluation videos from overwriting each other."""

    def __init__(self, env, encoder, video_root):
        super().__init__(env, encoder)
        self.video_root, self.recordings = Path(video_root), []

    def reset(self, seed):
        directory = self.video_root / f"reset-{len(self.recordings):03d}"
        self.env.record_dir = str(directory)
        self.recordings.append(dict(trial_id=seed, path=str(directory / f"trial-{seed}.mp4")))
        return super().reset(seed)


@dataclass(frozen=True)
class Budget:
    labels: int = 12
    label_batch: int = 4
    updates_per_batch: int = 100
    max_evaluation_actions: int = 220
    max_total_updates: int = 1600

    @property
    def planned_updates(self):
        return math.ceil(self.labels / self.label_batch) * self.updates_per_batch

    def validate(self):
        bounds = {
            "labels": (0, 16),
            "label_batch": (1, 16),
            "updates_per_batch": (1, 400),
            "max_evaluation_actions": (1, 220),
        }
        for name, (low, high) in bounds.items():
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"Diagnostic {name} must be an integer in [{low}, {high}]")
        if self.max_total_updates not in (1600, 4000):
            raise ValueError("Diagnostic max_total_updates must be 1600 or 4000")
        if self.planned_updates > self.max_total_updates:
            raise ValueError("Diagnostic total optimizer budget exceeds its explicit ceiling")


def validate_student_configuration(config, checkpoint, anneal_covariance):
    if config.student_feature_normalization not in ("auto", "standardize"):
        raise ValueError("Diagnostic config must enable standardized student features")
    if anneal_covariance and config.student_covariance_mode != "fixed":
        raise ValueError("Covariance annealing requires explicit fixed covariance in config")
    if checkpoint is None:
        if config.student_mean_initialization != "zero":
            raise ValueError(
                "Fresh diagnostic config must explicitly request zero mean initialization"
            )
        scales = (
            config.student_fixed_action_std
            if config.student_covariance_mode == "fixed"
            else config.student_initial_action_std
        )
        if scales != INITIAL_STD:
            raise ValueError("Fresh diagnostic config must explicitly set the initial arm scales")


def student_parameters(config, feature_dim):
    """Resolve the same constructor settings that are persisted in the config."""
    return dict(
        feature_dim=feature_dim,
        action_dim=7,
        kind="samples",
        hidden=config.hidden,
        components=config.components,
        image_side=0,
        gripper_mode="categorical",
        feature_normalization=(
            "standardize"
            if config.student_feature_normalization in ("auto", "standardize")
            else "none"
        ),
        min_action_std=0.001,
        mean_initialization=config.student_mean_initialization,
        initial_action_std=config.student_initial_action_std,
        covariance_mode=config.student_covariance_mode,
        fixed_action_std=config.student_fixed_action_std,
    )


def validate_request(
    config, settings, trials, budget, checkpoint, evaluation_modes, anneal_covariance=False
):
    budget.validate()
    if budget.max_total_updates == 4000 and config.device != "cpu":
        raise ValueError("The explicit 4000-update fit-control ceiling is CPU-only")
    if (
        config.environment != "pear_libero"
        or config.mode != "opd"
        or config.student_encoder != "smolvlm"
    ):
        raise ValueError("This diagnostic requires pure OPD with a real SmolVLM robot encoder")
    if (
        not 1 <= len(trials) <= 3
        or any(type(trial) is not int for trial in trials)
        or len(set(trials)) != len(trials)
        or not set(trials) <= set(config.train_trials)
    ):
        raise ValueError("Use one to three unique training trial IDs only")
    if len(set(evaluation_modes)) != len(evaluation_modes) or not set(evaluation_modes) <= {
        "sample",
        "deterministic",
    }:
        raise ValueError("Evaluation modes must be unique: sample and/or deterministic")
    if budget.labels == 0 and (checkpoint is None or not evaluation_modes):
        raise ValueError("Zero-label diagnostics require a checkpoint and student evaluation")
    validate_student_configuration(config, checkpoint, anneal_covariance)
    parameters = settings.request_parameters(config)
    if config.teacher_history_turns and (
        settings.variant not in ("current-history", "text-history")
        or settings.history_turns != config.teacher_history_turns
    ):
        raise ValueError("Diagnostic history settings must match configured teacher_history_turns")
    if type(parameters["n"]) is not int or not 2 <= parameters["n"] <= 8:
        raise ValueError("Distributional diagnostic requires two to eight teacher samples")
    return parameters


def source_hashes(config):
    hashes = control.source_hashes(config)
    paths = {
        "student_diagnostic": Path(__file__),
        **{
            name: ROOT / "src/ssr_opd" / f"{name}.py"
            for name in (
                "policy",
                "vlm",
                "feature_normalization",
                "execution_history",
                "robotics_preflight",
                "config",
                "sim_worker",
                "replay",
                "types",
                "hybrid_distribution",
                "observation_archive",
                "trainer",
                "losses",
                "diagnostic_continuation",
            )
        },
    }
    optional = ROOT / "src/ssr_opd/covariance_annealing.py"
    if optional.exists():
        paths["covariance_annealing"] = optional
    hashes.update(
        {
            name: dict(path=str(path.resolve()), sha256=control.digest(path))
            for name, path in paths.items()
        }
    )
    return hashes


def native_transition(before, after, done, success):
    previous, current = before.context["native_steps"], after.context["native_steps"]
    limit = before.context["native_step_limit"]
    if (
        type(current) is not int
        or not previous < current <= limit
        or after.context["native_step_limit"] != limit
        or (success and not done)
        or (done and not success and current != limit)
    ):
        raise ValueError("Invalid native simulator transition/horizon accounting")


def fresh_observation(env, trial):
    observation = env.reset(trial)
    limit = observation.context["native_step_limit"]
    if observation.context["native_steps"] != 0 or type(limit) is not int or limit < 1:
        raise ValueError("Simulator reset must provide a fresh native-horizon episode")
    return observation


def make_student(
    config,
    encoder,
    env,
    trials,
    checkpoint,
    anneal_covariance,
    *,
    validated_state=None,
    validated_checkpoint_sha256=None,
):
    validate_student_configuration(config, checkpoint, anneal_covariance)
    if checkpoint is not None:
        if validated_state is not None and validated_checkpoint_sha256 is None:
            raise ValueError("In-memory continuation state requires its verified checkpoint digest")
        state = (
            validated_state
            if validated_state is not None
            else torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        previous = Config(**state["config"])
        for name in (
            "environment",
            "student_encoder",
            "vlm_model",
            "vlm_revision",
            "vlm_spatial_side",
            "vlm_state_encoding",
            "vlm_history_mode",
            "robot_action_contract",
            "suite",
            "task_id",
            "device",
        ):
            if getattr(previous, name) != getattr(config, name):
                raise ValueError(f"Candidate feature/context mismatch: {name}")
        spec = state["model_spec"]
        if (
            spec["feature_dim"] != encoder.feature_dim
            or spec["action_dim"] != 7
            or spec["kind"] != "samples"
            or spec.get("gripper_mode") != "categorical"
            or spec.get("feature_normalization") != "standardize"
        ):
            raise ValueError("Candidate must have exact compatible hybrid standardized features")
        old_manifest = state.get("encoder_manifest")
        if config.vlm_state_encoding == "continuous":
            if not isinstance(old_manifest, dict):
                raise ValueError("Continuous candidate requires its complete encoder manifest")
            expected = encoder_preprocessing_manifest(
                encoder.manifest["model_id"],
                encoder.manifest["revision"],
                encoder.manifest["semantic_dim"],
                config.vlm_spatial_side,
                "continuous",
                config.vlm_history_mode,
                config.robot_action_contract,
            )
            for name, value in expected.items():
                if old_manifest.get(name) != value:
                    raise ValueError(f"Candidate encoder manifest mismatch: {name}")
            validate_checkpoint_calibration(state, config, expected)
        elif old_manifest is not None:
            for name in ("model_id", "revision", "feature_dim", "feature_schema", "spatial_side"):
                if old_manifest.get(name) != encoder.manifest.get(name):
                    raise ValueError(f"Candidate encoder manifest mismatch: {name}")
        student = Student(**spec).to(config.device)
        for origin, candidate_config in (("requested", config), ("saved", previous)):
            for name, value in student_parameters(candidate_config, encoder.feature_dim).items():
                if student.spec[name] != value:
                    raise ValueError(f"Candidate {origin} model/config mismatch: {name}")
        student.load_state_dict(state["model"], strict=True)
        student.input_normalizer.calibration_metadata = copy.deepcopy(
            state.get("input_calibration"),
        )
        if not student.input_normalizer.fitted.item() or any(
            not torch.isfinite(t).all() for t in student.state_dict().values()
        ):
            raise ValueError("Candidate has invalid weights or unfitted normalization")
        if anneal_covariance and student.spec.get("covariance_mode") != "fixed":
            raise ValueError(
                "Annealing requires a fixed-covariance checkpoint; no implicit conversion"
            )
        provenance = dict(
            kind="checkpoint",
            checkpoint_sha256=validated_checkpoint_sha256 or control.digest(checkpoint),
            source_updates=state.get("updates"),
            source_offline_updates=state.get("offline_updates"),
            source_labels=state.get("total_labels"),
            note="Source counts are separate from this diagnostic's counters",
        )
        return student, provenance
    student = Student(**student_parameters(config, encoder.feature_dim)).to(config.device)
    # Calibration covers all training starts independently of the small collection
    # budget. No teacher labels, actions, or validation/test starts enter it.
    calibration_trials = list(config.train_trials)
    if config.vlm_state_encoding == "legacy" and len(calibration_trials) == 1:
        calibration_trials *= 2  # Preserve the legacy transform's two-row requirement.
    calibration = np.stack([fresh_observation(env, trial).features for trial in calibration_trials])
    student.fit_input_normalizer(
        torch.as_tensor(calibration, device=student.device),
        encoder_manifest=encoder.manifest if config.vlm_state_encoding == "continuous" else None,
    )
    student.input_normalizer.calibration_metadata["training_trial_ids"] = calibration_trials
    student.input_normalizer.calibration_metadata["source"] = "all training-trial resets"
    return student, dict(
        kind="fresh_zero_mean",
        calibration_trials=calibration_trials,
        calibration_observations=len(calibration),
        input_calibration=copy.deepcopy(student.input_normalizer.calibration_metadata),
        mean_initialization=config.student_mean_initialization,
        initial_action_std=config.student_initial_action_std,
        covariance_mode=config.student_covariance_mode,
        fixed_action_std=config.student_fixed_action_std,
    )


def evaluate_student(env, student, config, trials, mode, output, max_actions):
    results = []
    for trial in trials:
        torch.manual_seed(config.seed + 73000 + trial)
        directory = output / f"evaluation-{mode}-trial-{trial}"
        directory.mkdir()
        record = dict(
            actor="student",
            trial_id=trial,
            action_selection=mode,
            policy_seed=config.seed + 73000 + trial,
            success=False,
            completed=False,
            aborted=False,
            truncated=False,
            teacher_queries=0,
            native_steps=0,
            executed_actions=0,
            execution_uncertain=False,
        )
        try:
            observation = fresh_observation(env, trial)
            record["native_step_limit"] = observation.context["native_step_limit"]
            student.eval()
            for turn in range(max_actions):
                before = copy.deepcopy(observation)
                requested, _ = student.act(before.features, deterministic=mode == "deterministic")
                executed = (requested.copy() if config.robot_action_contract == "upstream"
                            else np.clip(requested, -1, 1))
                decision = dict(
                    actor="student",
                    requested_action=requested.tolist(),
                    executed_action=executed.tolist(),
                    action_selection=mode,
                    before=control.audit_observation(before, output),
                    execution_status="submitted_awaiting_confirmation",
                )
                path = directory / f"turn-{turn:03d}.json"
                control.write_json(path, decision)
                record["execution_uncertain"] = True
                observation, done, success = execute_action(env, executed, "student")
                record["execution_uncertain"] = False
                decision.update(
                    after=control.audit_observation(observation, output),
                    done=bool(done),
                    success=bool(success),
                    execution_status="confirmed",
                )
                control.write_json(path, decision)
                record["executed_actions"] += 1
                record["native_steps"] = observation.context["native_steps"]
                native_transition(before, observation, done, success)
                if done:
                    record.update(
                        completed=True,
                        success=bool(success),
                        termination_reason="success" if success else "native_horizon",
                    )
                    break
            else:
                record.update(truncated=True, termination_reason="diagnostic_action_limit")
        except Exception as exc:
            record.update(
                aborted=True,
                completed=False,
                success=False,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            control.write_json(directory / "result.json", record)
            raise
        control.write_json(directory / "result.json", record)
        results.append(record)
    return results


@torch.inference_mode()
def measure_batch_fit(student, examples):
    """All-K likelihood on just-collected rows; no sampling, updates or RNG changes."""
    training = student.training
    student.eval()
    try:
        features = torch.as_tensor(np.stack([e.features for e in examples]),
                                   dtype=torch.float32, device=student.device)
        targets = torch.as_tensor(np.stack([e.target.values for e in examples]),
                                  dtype=torch.float32, device=student.device)
        nll = -student.distribution(features).log_prob(targets.transpose(0, 1)).transpose(0, 1)
        if not torch.isfinite(nll).all():
            raise FloatingPointError("Nonfinite fresh-batch fit diagnostic")
        return dict(mean_sample_nll=float(nll.mean()), nll_each_row_sample=nll.cpu().tolist())
    finally:
        student.train(training)


def run(
    config,
    settings,
    output,
    trials,
    budget=Budget(),
    checkpoint=None,
    evaluation_modes=(),
    anneal_covariance=False,
    continue_from=None,
    restart_receipt=None,
    restart_receipt_sha256=None,
):
    if checkpoint is not None and continue_from is not None:
        raise ValueError("--checkpoint (weights only) and --continue-from are mutually exclusive")
    migration = load_restart_receipt(restart_receipt, restart_receipt_sha256)
    if migration is not None and continue_from is None:
        raise ValueError("A restart receipt requires --continue-from; never weights-only loading")
    if migration is not None and budget.labels == 0:
        raise ValueError("A teacher restart must verify live discovery in a labeled diagnostic")
    requested_checkpoint = (
        Path(continue_from) / "checkpoint.pt" if continue_from is not None else checkpoint
    )
    parameters = validate_request(
        config, settings, trials, budget, requested_checkpoint, evaluation_modes, anneal_covariance
    )
    from ssr_opd.teacher_protocol import configured_manifest

    context_contract = configured_manifest(
        config, require_explicit=config.teacher_context_mode == "one_transition",
    )
    sources = source_hashes(config)
    continuation = (
        load_continuation(
            continue_from, config, asdict(settings), parameters, sources, budget, anneal_covariance,
            restart_migration=migration,
        )
        if continue_from is not None
        else None
    )
    prior_counts = continuation["prior_counts"] if continuation else zero_counts()
    lineage = continuation["lineage"] if continuation else []
    run_id = uuid.uuid4().hex
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh bounded diagnostic directory")
    output.mkdir(parents=True, exist_ok=True)
    if migration is not None:
        receipt_bytes = Path(restart_receipt).read_bytes()
        if hashlib.sha256(receipt_bytes).hexdigest() != migration["sha256"]:
            raise ValueError("Reviewed restart receipt changed during validation")
        (output / "restart-receipt.json").write_bytes(receipt_bytes)
    control.write_json(
        output / "manifest.json",
        dict(
            schema_version=2,
            continuation_version=CONTINUATION_VERSION,
            run_id=run_id,
            lineage=lineage,
            prior_counters=prior_counts,
            initialization_mode="continuation"
            if continuation
            else ("weights_only" if checkpoint is not None else "fresh"),
            physics_resume=False,
            restart_migration=migration,
            kind="bounded_pure_opd_diagnostic",
            config=config.to_dict(),
            settings=asdict(settings),
            teacher_request_parameters=parameters,
            teacher_context_manifest=context_contract,
            trials=trials,
            budget=asdict(budget),
            planned_updates=budget.planned_updates,
            evaluation_modes=list(evaluation_modes),
            anneal_covariance=anneal_covariance,
            source_hashes=sources,
            started_utc=datetime.now(timezone.utc).isoformat(),
            limitations=[
                "No validation/test starts and no benchmark claim",
                "Collection may truncate when the total label budget is exhausted",
                "No preflight pass or long-run authorization is generated",
            ],
        ),
    )
    control.write_json(output / "config.json", config.to_dict())
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    rng = np.random.default_rng(config.seed)
    env = teacher = student = trainer = None
    replay = list(continuation["replay"]) if continuation else []
    replay_origins = dict(continuation["state"]["replay_origins"]) if continuation else {}
    replay_metadata = (
        {
            e["uid"]: {name: e[name] for name in ("episode_id", "trial_id", "step")}
            for e in continuation["state"]["replay"]
        }
        if continuation
        else {}
    )
    traces, segments, evaluations, update_diagnostics, batch_fit_diagnostics = [], [], [], [], []
    initialization = None
    encoder_manifest = None
    schedule = None
    initial_checkpoint_sha = None
    counters = zero_counts()
    continuation_rng = None
    for filename in ("trace.json", "collection-segments.json", "update-diagnostics.json",
                     "batch-fit-diagnostics.json"):
        control.write_json(output / filename, [])
    error = None

    def save_checkpoint():
        if student is None:
            return
        temporary = output / "checkpoint.tmp"
        torch.save(
            dict(
                schema_version=1,
                continuation_version=CONTINUATION_VERSION,
                run_id=run_id,
                lineage=lineage,
                physics_resume=False,
                restart_migration=migration,
                diagnostic_kind="bounded_pure_opd",
                config=config.to_dict(),
                teacher_diagnostic_settings=asdict(settings),
                teacher_request_parameters=parameters,
                teacher_context_manifest=context_contract,
                update_diagnostics=update_diagnostics,
                batch_fit_diagnostics=batch_fit_diagnostics,
                initial_checkpoint_sha256=initial_checkpoint_sha,
                model_spec=student.spec,
                model=student.state_dict(),
                optimizer=trainer.optimizer.state_dict() if trainer else None,
                updates=trainer.updates if trainer else 0,
                total_labels=len(replay),
                initialization=initialization,
                encoder_manifest=encoder_manifest,
                input_calibration=copy.deepcopy(student.input_normalizer.calibration_metadata),
                covariance_schedule=schedule,
                counters=dict(counters),
                counter_scope="segment counters are new; updates and total_labels are cumulative",
                segment_counters=dict(counters),
                cumulative_counters=add_counts(prior_counts, counters),
                rng_state=continuation_rng or capture_rng(rng, config.device),
                replay_origins=dict(replay_origins),
                replay=[
                    dict(
                        uid=e.uid,
                        features=torch.from_numpy(e.features.copy()),
                        values=torch.from_numpy(e.target.values.copy()),
                        kind=e.target.kind,
                        policy_version=e.policy_version,
                        behavior=e.behavior,
                        iteration=e.iteration,
                        **replay_metadata[e.uid],
                    )
                    for e in replay
                ],
                source_sha256={name: value["sha256"] for name, value in sources.items()},
                archive_directory="archive",
                trace_path="trace.json",
            ),
            temporary,
        )
        temporary.replace(output / "checkpoint.pt")

    try:
        encoder = FrozenVLMEncoder(
            config.vlm_model,
            config.vlm_revision,
            config.device,
            config.vlm_cache_dir,
            spatial_side=config.vlm_spatial_side,
            state_encoding=config.vlm_state_encoding,
            history_mode=config.vlm_history_mode,
            action_contract=config.robot_action_contract,
        )
        encoder_manifest = encoder.manifest
        raw = PearLibero(
            config.pear_root,
            config.simulator_python,
            config.suite,
            config.task_id,
            record_dir=str(output / "videos"),
            teacher_context_mode=config.teacher_context_mode,
            action_contract=config.robot_action_contract,
        )
        env = DiagnosticEnvironment(raw, encoder, output / "videos")
        student, initialization = make_student(
            config,
            encoder,
            env,
            trials,
            requested_checkpoint,
            anneal_covariance,
            validated_state=continuation["state"] if continuation else None,
            validated_checkpoint_sha256=lineage[-1]["checkpoint_sha256"] if continuation else None,
        )
        if continuation:
            if encoder_manifest != continuation["state"]["encoder_manifest"]:
                raise ValueError("Loaded encoder differs from continuation's exact manifest")
            trainer = validate_optimizer(
                student,
                continuation["state"]["optimizer"],
                continuation["state"]["updates"],
                config.learning_rate,
            )
            initialization = dict(
                kind="bounded_continuation",
                parent_run_id=continuation["state"]["run_id"],
                parent_checkpoint_sha256=lineage[-1]["checkpoint_sha256"],
                prior_counters=prior_counts,
                physics_resume=False,
                note="Replay, optimizer, weights and RNG restored; physics starts a new episode",
            )
            restore_rng(continuation["state"]["rng_state"], rng, config.device)
        else:
            trainer = DistillationTrainer(student, config.learning_rate)
        if anneal_covariance:
            schedule = dict(
                start=student.fixed_action_std.detach().cpu().tolist(),
                end=np.minimum(student.fixed_action_std.detach().cpu().numpy(), FINAL_STD).tolist(),
                completed_updates=0,
                planned_updates=budget.planned_updates,
                fraction=0.0,
                interpolation="geometric",
            )
        control.write_json(output / "initialization.json", initialization)
        control.write_json(output / "encoder-manifest.json", encoder_manifest)
        save_checkpoint()
        save_checkpoint()
        initial_path = output / "initial-checkpoint.pt"
        initial_path.write_bytes((output / "checkpoint.pt").read_bytes())
        initial_checkpoint_sha = control.digest(initial_path)
        manifest_path = output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["initial_checkpoint_sha256"] = initial_checkpoint_sha
        control.write_json(manifest_path, manifest)
        if budget.labels:
            teacher = PearTeacher(
                config.teacher_url,
                config.teacher_model,
                config.pear_root,
                samples=config.teacher_samples,
                temperature=config.teacher_temperature,
                timeout=config.teacher_timeout_seconds,
                max_tokens=config.teacher_max_tokens,
                history_turns=config.teacher_history_turns,
                reasoning_effort=config.teacher_reasoning_effort,
                control_contract=config.teacher_control_contract,
                **sampling_kwargs(config),
                **context_kwargs(config),
            )
            teacher.healthcheck()
            if context_contract is not None:
                from ssr_opd.teacher_protocol import verify_protocol

                verify_protocol(teacher.request_manifest, context_contract)
            if migration is not None:
                validate_restart_migration(
                    migration, continuation["terminal"], config.to_dict(),
                    {name: value["sha256"] for name, value in sources.items()}, teacher.manifest,
                )
            elif (
                continuation
                and continuation["teacher_manifest"] is not None
                and teacher.manifest != continuation["teacher_manifest"]
            ):
                raise ValueError("Teacher server manifest differs from continuation source")
            control.write_json(output / "teacher-model.json", teacher.manifest)
        elif continuation and continuation["teacher_manifest"] is not None:
            control.write_json(output / "teacher-model.json", continuation["teacher_manifest"])
        episode_index = 0
        batches = math.ceil(budget.labels / budget.label_batch)
        observation, segment = None, None
        for batch in range(batches):
            goal = min(budget.label_batch, budget.labels - counters["labels"])
            first_new_row = len(replay)
            student.eval()
            for _ in range(goal):
                if observation is None:
                    trial = trials[episode_index % len(trials)]
                    episode_index += 1
                    episode_id = f"{run_id}-episode-{episode_index}"
                    observation = fresh_observation(env, trial)
                    history = control.ExecutionHistory()
                    segment = dict(
                        episode_id=episode_id,
                        trial_id=trial,
                        batch=batch,
                        success=False,
                        completed=False,
                        truncated=False,
                        native_steps=0,
                        native_step_limit=observation.context["native_step_limit"],
                        student_actions=0,
                    )
                    segments.append(segment)
                before = copy.deepcopy(observation)
                turn_dir = output / f"label-{counters['labels']:03d}"
                turn_dir.mkdir()
                uid = f"{episode_id}:{segment['student_actions']}"
                # Capture pre-action context/history before any simulator mutation.
                payload = control.make_payload(teacher, before, settings, parameters, history)
                control.write_json(
                    turn_dir / "request.json", control.audit_request(payload, output)
                )
                control.write_json(
                    turn_dir / "observation-before.json", control.audit_observation(before, output)
                )
                requested, _ = student.act(before.features, deterministic=False)
                executed = (requested.copy() if config.robot_action_contract == "upstream"
                            else np.clip(requested, -1, 1))
                macro = encode_action(executed, clip=config.robot_action_contract == "bounded")
                trace = dict(
                    uid=uid,
                    episode_id=episode_id,
                    episode_step=segment["student_actions"],
                    trial_id=trial,
                    actor="student",
                    batch=batch,
                    policy_version=trainer.updates,
                    action_selection="sample",
                    requested_normalized=requested.tolist(),
                    executed_normalized=executed.tolist(),
                    executed_macro=macro,
                    teacher_executed=False,
                    teacher_query_started=False,
                    execution_status="submitted_awaiting_confirmation",
                )
                traces.append(trace)
                control.write_json(output / "trace.json", traces)
                observation, done, success = execute_action(env, executed, "student")
                counters["student_executed_actions"] += 1
                segment["student_actions"] += 1
                segment["native_steps"] = observation.context["native_steps"]
                trace.update(
                    execution_status="confirmed",
                    native_steps=segment["native_steps"],
                    success=bool(success),
                    done=bool(done),
                )
                control.write_json(output / "trace.json", traces)
                control.write_json(
                    turn_dir / "observation-after.json",
                    control.audit_observation(observation, output),
                )
                native_transition(before, observation, done, success)
                history.record(
                    before,
                    macro,
                    observation,
                    actor="student",
                    done=done,
                    success=success,
                )
                # The teacher now labels the immutable PRE-action observation.
                # No request is sent until student execution has been confirmed.
                counters["teacher_queries"] += 1
                trace["teacher_query_started"] = True
                control.write_json(output / "trace.json", traces)
                actions, body = control.request_actions(teacher, payload, turn_dir)
                target = TeacherTarget("samples", actions)
                metadata = dict(
                    behavior="student",
                    policy_version=trainer.updates,
                    iteration=batch,
                    episode_id=episode_id,
                    trial_id=trial,
                    step=segment["student_actions"] - 1,
                    suite=config.suite,
                    task_id=config.task_id,
                    encoder_model=config.vlm_model,
                    encoder_revision=config.vlm_revision,
                    teacher_model=config.teacher_model,
                    teacher_temperature=parameters["temperature"],
                    teacher_samples=parameters["n"],
                    teacher_history_turns=(
                        settings.history_turns
                        if settings.variant
                        in (
                            "current-history",
                            "text-history",
                        )
                        else 0
                    ),
                    feature_schema=encoder_manifest["feature_schema"],
                    robot_action_contract=config.robot_action_contract,
                    executed_action=executed.tolist(),
                    action_selection="sample",
                    native_steps_after=segment["native_steps"],
                    success_after=bool(success),
                    collected_utc=datetime.now(timezone.utc).isoformat(),
                )
                if config.teacher_context_mode == "one_transition":
                    from ssr_opd.teacher_protocol import protocol_sha256

                    metadata.update(teacher_context_mode="one_transition",
                                    teacher_context_sha256=protocol_sha256(teacher.request_manifest))
                if config.vlm_spatial_side:
                    metadata["encoder_spatial_side"] = config.vlm_spatial_side
                if isinstance(body.get("id"), str):
                    metadata["teacher_request_id"] = body["id"]
                if isinstance(observation.context.get("motion_outcome"), str):
                    metadata["motion_outcome"] = observation.context["motion_outcome"]
                archived = save_labeled_observation(
                    output / "archive", uid, before, target, metadata,
                    teacher_evidence=make_teacher_evidence(
                        uid, before, payload, (turn_dir / "response.txt").read_bytes(),
                        json.loads((turn_dir / "response-metadata.json").read_text()),
                        teacher.request_manifest,
                        dict(system=teacher.template, environment=teacher.environment),
                        asdict(settings),
                    ),
                )
                trace.update(
                    label_validated=True,
                    record_sha256=archived["record_sha256"],
                    archive_record=str(archived["record"].relative_to(output)),
                )
                replay.append(
                    Example(uid, before.features.copy(), target, trainer.updates, "student", batch)
                )
                replay_origins[uid] = run_id
                replay_metadata[uid] = {
                    name: metadata[name] for name in ("episode_id", "trial_id", "step")
                }
                counters["labels"] += 1
                control.write_json(output / "trace.json", traces)
                print(json.dumps(dict(event="bounded_opd_label", **counters)), flush=True)
                if done:
                    segment.update(completed=True, success=bool(success))
                    observation = None
            fresh_examples = replay[first_new_row:]
            fit = dict(
                batch=batch, collection_policy_version=trainer.updates,
                fresh_uids=[e.uid for e in fresh_examples], replay_size=len(replay),
                before=measure_batch_fit(student, fresh_examples),
                qualification_evidence=False,
            )
            for _ in range(budget.updates_per_batch):
                if schedule is not None:
                    from ssr_opd.covariance_annealing import annealed_action_std

                    fraction = min(
                        1.0, (counters["optimizer_updates"] + 1) / budget.planned_updates
                    )
                    student.set_fixed_action_std(
                        annealed_action_std(
                            schedule["start"],
                            schedule["end"],
                            fraction,
                        )
                    )
                    schedule.update(
                        fraction=fraction, completed_updates=counters["optimizer_updates"] + 1
                    )
                chosen = rng.integers(len(replay), size=config.batch_size)
                loss = trainer.update([replay[index] for index in chosen])
                counters["optimizer_updates"] += 1
                update_diagnostics.append(dict(
                    update=trainer.updates, loss=loss,
                    diagnostics=copy.deepcopy(getattr(trainer, "last_diagnostics", None)),
                ))
                control.write_json(output / "update-diagnostics.json", update_diagnostics)
            fit.update(after_policy_version=trainer.updates,
                       after=measure_batch_fit(student, fresh_examples))
            batch_fit_diagnostics.append(fit)
            control.write_json(output / "batch-fit-diagnostics.json", batch_fit_diagnostics)
            control.write_json(output / "collection-segments.json", segments)
            save_checkpoint()
            print(json.dumps(dict(event="bounded_opd_batch", loss=loss, **counters)), flush=True)
        if segment is not None and not segment["completed"]:
            segment.update(truncated=True, termination_reason="diagnostic_label_budget")
            control.write_json(output / "collection-segments.json", segments)
        # Evaluation seeds must never replace the post-training continuation stream.
        continuation_rng = capture_rng(rng, config.device)
        for mode in evaluation_modes:
            evaluations.extend(
                evaluate_student(
                    env,
                    student,
                    config,
                    trials,
                    mode,
                    output,
                    budget.max_evaluation_actions,
                )
            )
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        cleanup_errors = []
        for name, operation in (
            ("checkpoint", save_checkpoint),
            ("simulator", env.close if env is not None else lambda: None),
            ("teacher", teacher.close if teacher is not None else lambda: None),
        ):
            try:
                operation()
            except Exception as exc:
                cleanup_errors.append(dict(stage=name, type=type(exc).__name__, message=str(exc)))
        summary = dict(
            kind="bounded_pure_opd_diagnostic",
            run_id=run_id,
            lineage=lineage,
            physics_resume=False,
            restart_migration=migration,
            segment_counters=dict(counters),
            cumulative_counters=add_counts(prior_counts, counters),
            **counters,
            label_budget_completed=counters["labels"] == budget.labels,
            optimizer_budget_completed=counters["optimizer_updates"] == budget.planned_updates,
            initialization=initialization,
            collection_segments=segments,
            student_evaluations=evaluations,
            error=error,
            cleanup_errors=cleanup_errors,
            source_unchanged=source_hashes(config) == sources,
            covariance_schedule=schedule,
            update_diagnostics=update_diagnostics,
            batch_fit_diagnostics=batch_fit_diagnostics,
            initial_checkpoint_sha256=initial_checkpoint_sha,
            execution_uncertain=any(trace["execution_status"] != "confirmed" for trace in traces),
            video_recordings=env.recordings if env is not None else [],
            long_run_authorized=False,
            finished_utc=datetime.now(timezone.utc).isoformat(),
        )
        control.write_json(output / "summary.json", summary)
        bind_finished_run(
            output,
            ready=(
                error is None
                and not cleanup_errors
                and summary["source_unchanged"]
                and not summary["execution_uncertain"]
                and summary["label_budget_completed"]
                and summary["optimizer_budget_completed"]
                and student is not None
                and trainer is not None
            ),
        )
        if cleanup_errors and error is None:
            raise RuntimeError(f"Diagnostic cleanup failed: {cleanup_errors}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trials", nargs="+", type=int, required=True)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--checkpoint", help="Weights only; new replay, Adam, counters")
    initialization.add_argument(
        "--continue-from",
        metavar="RUN_DIR",
        help="Restore verified bounded learner state; fresh physics episode",
    )
    parser.add_argument("--restart-receipt", help="Explicit reviewed BF16 teacher restart receipt")
    parser.add_argument("--restart-receipt-sha256",
                        help="SHA256 pinned after reviewing the receipt")
    parser.add_argument("--labels", type=int, default=12)
    parser.add_argument("--label-batch", type=int, default=4)
    parser.add_argument("--updates-per-batch", type=int, default=100)
    parser.add_argument("--max-evaluation-actions", type=int, default=220)
    parser.add_argument("--max-total-updates", type=int, choices=(1600, 4000), default=1600)
    parser.add_argument("--evaluate", nargs="+", choices=("sample", "deterministic"), default=[])
    parser.add_argument("--anneal-covariance", action="store_true")
    parser.add_argument(
        "--variant",
        choices=("current", "current-history", "explicit", "text-history"),
        default="current",
    )
    parser.add_argument("--history-turns", type=int, default=4)
    for flag in ("temperature", "top-p", "repetition-penalty"):
        parser.add_argument("--" + flag, type=float)
    for flag in ("top-k", "samples", "max-tokens"):
        parser.add_argument("--" + flag, type=int)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"))
    args = parser.parse_args()
    settings = Settings(**{name: getattr(args, name) for name in Settings.__dataclass_fields__})
    budget = Budget(**{name: getattr(args, name) for name in Budget.__dataclass_fields__})
    summary = run(
        Config.load(args.config),
        settings,
        args.output,
        args.trials,
        budget,
        args.checkpoint,
        args.evaluate,
        args.anneal_covariance,
        args.continue_from,
        args.restart_receipt,
        args.restart_receipt_sha256,
    )
    print(json.dumps(summary), flush=True)
    if not summary["source_unchanged"] or any(
        record["aborted"] or record["truncated"] for record in summary["student_evaluations"]
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
