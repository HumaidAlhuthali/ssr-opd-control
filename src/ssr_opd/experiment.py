from __future__ import annotations

import csv
import hashlib
import json
import platform
import tempfile
import time
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .async_teacher import AsyncLabeler
from .config import Config
from .envs import GridTeacher, PickPlace, Reach, ReachTeacher
from .execution_history import execute_action
from .handoff import HandoffController, ValidationResult
from .metrics import latency_summary
from .policy import Student
from .replay import Example, ReplayBuffer
from .teacher_actions import teacher_action
from .teacher_protocol import (
    context_kwargs,
    observed_model_identity,
    sampling_kwargs,
    verify_protocol,
)
from .trainer import DistillationTrainer, SupportMonitor


def make_components(config: Config):
    if config.environment == "pick_place":
        return PickPlace(max_steps=config.max_steps), GridTeacher()
    if config.environment == "reach":
        return Reach(max_steps=config.max_steps), ReachTeacher(config.teacher_samples)
    from .pear import PearLibero, PearTeacher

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
    env = None
    try:
        teacher.healthcheck()
        env = PearLibero(
            config.pear_root,
            config.simulator_python,
            config.suite,
            config.task_id,
            config.image_side,
            teacher_context_mode=config.teacher_context_mode,
            **({"action_contract": config.robot_action_contract}
               if config.robot_action_contract != "bounded" else {}),
        )
        if config.student_encoder == "smolvlm":
            from .vlm import FrozenVLMEncoder, VLMObservationEnvironment

            encoder = FrozenVLMEncoder(
                config.vlm_model, config.vlm_revision, config.device, config.vlm_cache_dir,
                spatial_side=config.vlm_spatial_side,
                state_encoding=config.vlm_state_encoding,
                **({"history_mode": config.vlm_history_mode}
                   if config.vlm_history_mode != "none" else {}),
                **({"action_contract": config.robot_action_contract}
                   if config.robot_action_contract != "bounded" else {}),
            )
            env = VLMObservationEnvironment(env, encoder)
    except Exception:
        if env is not None:
            env.close()
        teacher.close()
        raise
    return env, teacher


def split_seeds(config: Config, split: str, iteration: int = 0) -> list[int]:
    if config.environment == "pear_libero":
        return list(getattr(config, split + "_trials"))
    # Distinct PRNG namespaces for train, validation and untouched final test.
    base = {"train": 0, "validation": 1_000_000_000, "test": 2_000_000_000}[split]
    offset = config.seed * 100000 + iteration * config.eval_episodes
    return [base + offset + i for i in range(config.eval_episodes)]


def synchronize(student):
    if student.device.type == "cuda":
        torch.cuda.synchronize(student.device)
    elif student.device.type == "mps":
        torch.mps.synchronize()


def evaluate(
    env, teacher, student, seeds, config, actor="student", controller=None, support=None,
    progress_callback=None,
) -> dict:
    """No updates or replay writes; student-only validation never asks the teacher."""
    was_training = student.training
    student.eval()
    rng = np.random.default_rng(config.seed + 9187)
    episodes, steps = [], []
    queries = holds = 0
    robot_handoff = actor == "handoff" and config.environment == "pear_libero"
    controller_metrics = None
    if robot_handoff:
        from .handoff_runtime import resolve_robot_handoff

        saved = controller.state_dict()
        if saved["active_episode"] is not None:
            controller.observe_episode(
                False, completed=False, episode_id=saved["active_episode"],
                policy_version=controller.last_version,
            )
        controller_metrics = dict(controller.metrics)
    # Evaluation must not perturb the training action RNG, including CUDA state.
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    encode_enabled = getattr(env, "encode_enabled", None)
    if encode_enabled is not None:
        env.encode_enabled = actor != "teacher"
    # The same initial state may be evaluated again using the retained deployment
    # controller. Each attempt needs fresh runtime IDs, while qualification uses
    # the stable held-out start IDs constructed in validation_record separately.
    evaluation_sequence = controller.event_sequence if robot_handoff else 0
    try:
        for episode_index, seed in enumerate(seeds):
            started = time.perf_counter()
            observation = env.reset(seed)
            success = done = False
            completed = True
            aborted = False
            executed_steps = 0
            episode_id = f"evaluation:{evaluation_sequence}:{episode_index}:{seed}"
            for step in range(config.max_steps):
                synchronize(student)
                start = time.perf_counter()
                reason, chosen = actor, actor
                action = None
                if actor != "teacher":
                    action, uncertainty = student.act(observation.features, deterministic=True)
                step_holds = 0
                teacher_latency_seconds = None
                if robot_handoff:
                    unfamiliar = support.unfamiliar(observation.features) if support else False
                    decision, requested, step_holds = resolve_robot_handoff(
                        controller, teacher, observation, action, uncertainty, unfamiliar, rng,
                        episode_id=episode_id, observation_id=step,
                        policy_version=controller.last_version,
                    )
                    queries += requested
                    holds += step_holds
                    action, chosen, reason = decision.action, decision.owner, decision.reason
                    teacher_latency_seconds = decision.teacher_latency_seconds
                elif actor == "handoff":
                    unfamiliar = support.unfamiliar(observation.features) if support else False
                    chosen, reason = controller.choose(uncertainty, unfamiliar)
                if chosen == "teacher" and not robot_handoff:
                    queries += 1
                    action = teacher_action(teacher, observation, rng)
                synchronize(student)
                encoding_ms = observation.context.get("student_encoding_ms", 0)
                latency = (time.perf_counter() - start) * 1000 + encoding_ms
                if chosen == "hold":
                    # The adapter has kept physics paused. Abort this evaluation
                    # episode; neither a zero command nor a rejected action runs.
                    completed = False
                    aborted = True
                else:
                    observation, done, success = execute_action(env, action, chosen)
                    executed_steps += 1
                steps.append(
                    dict(
                        seed=seed, step=step, actor=chosen, reason=reason, latency_ms=latency,
                        executed=chosen != "hold", hold_decisions=step_holds,
                        teacher_latency_seconds=teacher_latency_seconds,
                    )
                )
                if done or not completed:
                    break
            # A diagnostic macro-action cap can stop a robot before its native
            # task horizon. Such a rollout is censored, not a completed failure
            # that may qualify or demote the deployed student.
            truncated = config.environment == "pear_libero" and not done and not aborted
            if truncated:
                completed = False
            if robot_handoff:
                controller.observe_episode(
                    success, completed=completed, episode_id=episode_id,
                    policy_version=controller.last_version,
                )
            elif controller is not None:
                controller.observe_episode(success)
            episodes.append(
                dict(
                    seed=seed,
                    success=success,
                    completed=completed,
                    aborted=aborted,
                    truncated=truncated,
                    steps=executed_steps,
                    native_steps=observation.context.get("native_steps"),
                    native_step_limit=observation.context.get("native_step_limit"),
                    termination_reason=(
                        "handoff_hold" if aborted else "success" if success
                        else "environment_done" if done else "macro_step_limit"
                    ),
                    hold_reason=reason if aborted else None,
                    seconds=time.perf_counter() - started,
                )
            )
            if progress_callback:
                progress_callback(
                    completed_episodes=sum(e["completed"] for e in episodes),
                    processed_episodes=len(episodes),
                    aborted_episodes=sum(e["aborted"] for e in episodes),
                    truncated_episodes=sum(e["truncated"] for e in episodes),
                    total_episodes=len(seeds),
                    successes=sum(e["success"] for e in episodes),
                    teacher_queries=queries,
                    latest_seed=seed,
                    latest_success=success,
                    latest_termination_reason=episodes[-1]["termination_reason"],
                    latest_native_steps=episodes[-1]["native_steps"],
                )
    finally:
        if encode_enabled is not None:
            env.encode_enabled = encode_enabled
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        student.train(was_training)
    successes = sum(e["success"] for e in episodes)
    return dict(
        actor=actor,
        successes=successes,
        episodes=len(episodes),
        completed_episodes=sum(e["completed"] for e in episodes),
        success_rate=successes / len(episodes),
        teacher_queries=queries,
        hold_decisions=holds,
        aborted_episodes=sum(e["aborted"] for e in episodes),
        truncated_episodes=sum(e["truncated"] for e in episodes),
        teacher_executed_moves=sum(s["actor"] == "teacher" for s in steps),
        student_executed_moves=sum(s["actor"] == "student" for s in steps),
        mean_episode_seconds=float(np.mean([e["seconds"] for e in episodes])),
        latency=latency_summary(steps, config.action_deadline_ms),
        episode_records=episodes,
        step_records=steps,
        controller_metrics=(
            {key: value - controller_metrics[key] for key, value in controller.metrics.items()}
            if controller_metrics is not None else None
        ),
    )


def validation_record(config, evaluation, policy_version):
    """Partition real held-out starts before qualification, without reusing an episode.

    Every batch belongs to the same immutable checkpoint. A newer checkpoint
    must qualify again; successes from older policies cannot be pooled with it.
    """
    episodes = evaluation["episode_records"]
    if (
        evaluation.get("actor") != "student"
        or evaluation["teacher_queries"]
        or evaluation["teacher_executed_moves"]
        or evaluation.get("hold_decisions", 0)
        or any(episode.get("completed") is not True for episode in episodes)
        or any(step["actor"] != "student" for step in evaluation["step_records"])
    ):
        raise ValueError("Handoff qualification requires student-only validation")
    expected = split_seeds(config, "validation", policy_version)
    if (
        [episode["seed"] for episode in episodes] != expected
        or len(episodes) != evaluation["episodes"]
        or sum(episode["success"] for episode in episodes) != evaluation["successes"]
    ):
        raise ValueError("Validation records do not match the held-out starts or counts")
    minimum = config.handoff.min_validation_episodes
    if len(episodes) < minimum:
        raise ValueError("Insufficient held-out episodes for handoff qualification")
    # The partition depends only on the configured count, not on successes.
    batch_count = min(
        len(episodes) // minimum,
        config.handoff.startup_validations + config.handoff.promotion_patience,
    )
    size, extra = divmod(len(episodes), batch_count)
    namespace = config.environment
    if config.environment == "pear_libero":
        namespace += f":{config.suite}:task-{config.task_id}"
    records = [
        dict(
            episode_id=f"{namespace}:start-{episode['seed']}",
            **{key: value for key, value in episode.items() if key != "seconds"},
        )
        for episode in episodes
    ]
    batches, offset = [], 0
    for index in range(batch_count):
        group = records[offset:offset + size + (index < extra)]
        offset += len(group)
        batches.append(asdict(ValidationResult(
            policy_version=policy_version,
            batch_id=f"policy-{policy_version}:validation-{index}",
            episode_ids=tuple(episode["episode_id"] for episode in group),
            successes=sum(episode["success"] for episode in group),
            student_only=True, teacher_steps=0, hold_steps=0,
        )))
    return dict(
        policy_version=policy_version, successes=evaluation["successes"],
        count=len(episodes), episode_records=records, batches=batches,
    )


def qualify_validation(controller, record):
    """Install one checkpoint and submit only its recorded independent batches."""
    if not record.get("batches"):
        raise ValueError("Checkpoint lacks validation episode provenance; evaluate it again")
    version = record["policy_version"]
    if any(batch["policy_version"] != version for batch in record["batches"]):
        raise ValueError("Validation batch belongs to a different checkpoint")
    controller.activate_policy(version)
    for batch in record["batches"]:
        controller.observe_validation_result(ValidationResult(**batch))


def collect(
    env, teacher, student, replay, config, iteration, episode_index, rng, controller, support,
    progress_callback=None, observation_archive=None,
):
    robot = config.environment == "pear_libero"
    if robot and config.mode == "handoff":
        raise ValueError(
            "Mixed-policy robotics collection is not implemented with validated arbitration; "
            "use pure OPD collection and separate handoff evaluation"
        )
    if robot and observation_archive is None:
        raise ValueError("Robotics collection requires a raw observation archive directory")
    archive_root = Path(observation_archive).resolve() if robot else None
    if archive_root is not None:
        archive_root.mkdir(parents=True, exist_ok=True)
        if any(archive_root.iterdir()):
            raise FileExistsError(
                "Use a fresh immutable archive directory for each collection attempt"
            )
    pending_observations, archive_records = {}, []
    encoder_manifest = getattr(getattr(env, "encoder", None), "manifest", None)
    collected = 0
    queries = teacher_moves = student_moves = 0
    seeds = split_seeds(config, "train")
    started = time.perf_counter()
    initial_labels = replay.total_labels
    student.eval()
    with AsyncLabeler(teacher, config.teacher_workers, config.max_pending) as labeler:
        def labeled():
            if progress_callback:
                progress_callback(
                    completed_new_labels=replay.total_labels - initial_labels,
                    target_new_labels=config.labels_per_iteration,
                    pending_labels=len(labeler.pending),
                )

        def commit(example):
            if archive_root is not None:
                from .observation_archive import save_labeled_observation

                source, metadata = pending_observations[example.uid]
                if (
                    not np.array_equal(source.features, example.features)
                    or metadata["behavior"] != example.behavior
                    or metadata["policy_version"] != example.policy_version
                    or metadata["iteration"] != example.iteration
                ):
                    raise ValueError("Asynchronous label differs from its raw source observation")
                saved = save_labeled_observation(
                    archive_root, example.uid, source, example.target, metadata,
                )
                archive_records.append(dict(
                    uid=example.uid, record=str(saved["record"].relative_to(archive_root)),
                    record_sha256=saved["record_sha256"],
                ))
                del pending_observations[example.uid]
            # A failed archive write must never produce an unarchived replay label.
            replay.add(example)
            labeled()

        while collected < config.labels_per_iteration:
            seed = (
                seeds[episode_index % len(seeds)]
                if config.environment == "pear_libero"
                else config.seed * 100000 + episode_index
            )
            observation = env.reset(seed)
            episode_index += 1
            success = False
            completed = False
            for step in range(config.max_steps):
                # Some environments mutate their previous observation on step.
                # Capture the actual decision state before executing any action.
                source = deepcopy(observation)
                behavior = "teacher" if config.mode == "off_policy" else "student"
                action, uncertainty = student.act(source.features)
                if config.mode == "handoff":
                    behavior, _ = controller.choose(
                        uncertainty, support.unfamiliar(source.features)
                    )
                uid = f"{config.seed}:{iteration}:{episode_index}:{step}"
                if behavior == "teacher":
                    target = teacher.label(deepcopy(source))
                    action = target.action(rng)
                    teacher_moves += 1
                else:
                    student_moves += 1
                # Step first: queued labels only supervise their immutable source
                # observation, and their latency is not hidden inside action latency.
                next_observation, done, success = execute_action(env, action, behavior)
                if archive_root is not None:
                    metadata = dict(
                        behavior=behavior, policy_version=iteration - 1, iteration=iteration,
                        episode_id=f"{config.seed}:{iteration}:{episode_index}", trial_id=seed,
                        step=step, suite=config.suite, task_id=config.task_id,
                        teacher_model=config.teacher_model,
                        teacher_temperature=config.teacher_temperature,
                        teacher_samples=config.teacher_samples,
                        teacher_history_turns=config.teacher_history_turns,
                        executed_action=np.clip(np.asarray(action), -1, 1).tolist(),
                        action_selection="sample", success_after=bool(success),
                    )
                    if config.teacher_context_mode == "one_transition":
                        from .teacher_protocol import protocol_sha256

                        metadata.update(teacher_context_mode="one_transition",
                                        teacher_context_sha256=protocol_sha256(teacher.request_manifest))
                    if config.student_encoder == "smolvlm":
                        from .vlm import vlm_feature_schema

                        metadata.update(
                            encoder_model=config.vlm_model, encoder_revision=config.vlm_revision,
                            encoder_spatial_side=config.vlm_spatial_side,
                            feature_schema=(encoder_manifest or {}).get(
                                "feature_schema", vlm_feature_schema(
                                    config.vlm_spatial_side, config.vlm_state_encoding,
                                ),
                            ),
                        )
                    else:
                        metadata["feature_schema"] = f"pear-rgb-chw-{config.image_side}-proprio-v1"
                    if next_observation.context.get("native_steps") is not None:
                        metadata["native_steps_after"] = next_observation.context["native_steps"]
                    if isinstance(next_observation.context.get("motion_outcome"), str):
                        metadata["motion_outcome"] = next_observation.context["motion_outcome"]
                    pending_observations[uid] = source, metadata
                if behavior == "student":
                    ready = labeler.submit(uid, source, iteration - 1, behavior, iteration)
                    for example in ready:
                        commit(example)
                else:
                    commit(Example(uid, source.features.copy(), target, iteration - 1,
                                   behavior, iteration))
                queries += 1
                collected += 1
                observation = next_observation
                if done:
                    completed = True
                    break
                if collected >= config.labels_per_iteration:
                    break
            # A label-budget cutoff is not a failed episode.
            if config.mode == "handoff" and (completed or step + 1 == config.max_steps):
                controller.observe_episode(success)
        for example in labeler.drain():
            commit(example)
    metrics = dict(
        labels=collected,
        teacher_queries=queries,
        teacher_executed_moves=teacher_moves,
        student_executed_moves=student_moves,
        seconds=time.perf_counter() - started,
    )
    if archive_root is not None:
        if pending_observations or len(archive_records) != collected:
            raise ValueError("Raw archive coverage differs from completed collection labels")
        index = dict(schema_version=1, iteration=iteration, records=archive_records,
                     encoder_manifest=encoder_manifest)
        destination = archive_root / "index.json"
        destination.write_text(json.dumps(index, indent=2) + "\n")
        metrics["observation_archive"] = dict(
            schema_version=1, root=str(archive_root), index="index.json",
            index_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
            labels=len(archive_records), iteration=iteration,
        )
    return episode_index, metrics


def restore_observation_archives(archives):
    """Retain source archive references when a checkpoint resumes into a new folder.

    Archive indexes are bound by hash. Individual camera/feature/target blobs are
    verified by load_labeled_observation when reused or re-encoded. Legacy runs
    can have no archive references; their missing coverage stays explicit.
    """
    restored = deepcopy(archives)
    for descriptor in restored:
        if descriptor.get("schema_version") != 1 or descriptor.get("index") != "index.json":
            raise ValueError("Unsupported raw observation archive descriptor")
        path = Path(descriptor["root"]) / "index.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != descriptor["index_sha256"]:
            raise ValueError("Raw observation archive index changed since the checkpoint")
        index = json.loads(path.read_text())
        if (index.get("schema_version") != 1
                or len(index["records"]) != descriptor["labels"]
                or len({record["uid"] for record in index["records"]}) != descriptor["labels"]):
            raise ValueError("Raw observation archive index coverage is inconsistent")
    return restored


def save_checkpoint(
    path, student, trainer, replay, controller, config, iteration, episode_index, rng, curves,
    validation_history=None, baselines=None, initialization=None, observation_archives=None,
    encoder_manifest=None, teacher_context_manifest=None,
):
    state = dict(
        format_version=1,
        config=config.to_dict(),
        model_spec=student.spec,
        model=student.state_dict(),
        optimizer=trainer.optimizer.state_dict(),
        updates=trainer.updates,
        handoff=controller.state_dict() if controller is not None else None,
        validation_history=validation_history or [],
        baselines=baselines,
        initialization=initialization,
        observation_archives=observation_archives or [],
        encoder_manifest=encoder_manifest,
        teacher_context_manifest=deepcopy(teacher_context_manifest),
        input_calibration=deepcopy(getattr(student.input_normalizer, "calibration_metadata", None)),
        iteration=iteration,
        episode_index=episode_index,
        rng=rng.bit_generator.state,
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        curves=curves,
        total_labels=replay.total_labels,
        replay=[
            dict(
                uid=e.uid,
                features=torch.from_numpy(e.features),
                kind=e.target.kind,
                values=torch.from_numpy(e.target.values),
                policy_version=e.policy_version,
                behavior=e.behavior,
                iteration=e.iteration,
            )
            for e in replay.items
        ],
    )
    temporary = Path(path).with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def canonical_student_spec(spec):
    """Fill legacy constructor defaults without consuming the training RNG."""
    with torch.random.fork_rng(devices=[]):
        return Student(**spec).spec


def load_checkpoint(path, student, trainer, replay, config, rng):
    from .types import TeacherTarget

    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format_version"] != 1 or canonical_student_spec(state["model_spec"]) != student.spec:
        raise ValueError("Incompatible checkpoint format/model")
    if config.teacher_context_mode == "one_transition":
        from .teacher_protocol import configured_manifest

        verify_protocol(state.get("teacher_context_manifest"),
                        configured_manifest(config, require_explicit=True))
    previous = Config(**state["config"]).to_dict()
    # Extending the iteration count and moving devices are supported.
    for key, value in config.to_dict().items():
        if key not in ("iterations", "device") and previous[key] != value:
            raise ValueError(f"Resume changes the experiment setting {key}")
    if any(
        e["features"].ndim != 1 or e["features"].numel() != student.spec["feature_dim"]
        for e in state["replay"]
    ):
        raise ValueError("Replay feature dimensions differ from the checkpoint's feature schema")
    state["observation_archives"] = restore_observation_archives(
        state.get("observation_archives", []),
    )
    student.load_state_dict(state["model"])
    if hasattr(student.input_normalizer, "calibration_metadata"):
        student.input_normalizer.calibration_metadata = deepcopy(state.get("input_calibration"))
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.updates = state["updates"]
    for e in state["replay"]:
        replay.add(
            Example(
                e["uid"],
                e["features"].numpy(),
                TeacherTarget(e["kind"], e["values"].numpy()),
                e["policy_version"],
                e["behavior"],
                e["iteration"],
            )
        )
    replay.total_labels = state["total_labels"]
    rng.bit_generator.state = state["rng"]
    torch.set_rng_state(state["torch_rng"])
    if torch.cuda.is_available() and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state


def initial_student_provenance(path, state):
    """Record known inherited work separately from this run's update/label counters."""
    counts = {}
    for name in ("offline_updates", "updates", "total_labels", "source_updates", "source_labels"):
        value = state.get(name)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"Invalid initial checkpoint provenance count: {name}")
        counts[name] = value
    indices = state.get("train_indices")
    return dict(
        kind="trained_checkpoint",
        checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        offline_only=state.get("offline_only"),
        inherited_counts=counts,
        fit_observations=len(indices) if isinstance(indices, list) else None,
        source_checkpoint_sha256=state.get("source_checkpoint_sha256"),
        prior_initialization=state.get("initialization"),
        counter_scope="labels and updates count this run only; inherited work is excluded",
        unknown_counts="null means unavailable, not zero; source counts are not additive",
    )


def write_curves(output, curves):
    with (output / "learning_curve.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([c["labels"] for c in curves], [c["validation_success"] for c in curves], "o-")
    axes[0].set(
        xlabel="Newly labeled observations (replay excluded)",
        ylabel="Unassisted validation success",
        ylim=(0, 1.05),
    )
    axes[1].plot([c["labels"] for c in curves[1:]], [c["loss"] for c in curves[1:]], "o-")
    axes[1].set(xlabel="Newly labeled observations", ylabel="Distillation loss")
    fig.tight_layout()
    fig.savefig(output / "learning_curve.png", dpi=160)
    plt.close(fig)


def report_progress(output, stage, *, training_updates=0, labels=0, iteration=0, **details):
    """Publish an atomic snapshot of completed work, separate from task success."""
    progress = dict(
        stage=stage,
        training_updates=training_updates,
        labels=labels,
        iteration=iteration,
        updated_at_utc=datetime.now(timezone.utc).isoformat(),
        **details,
    )
    destination = Path(output) / "progress.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(progress, indent=2) + "\n")
    temporary.replace(destination)
    print(json.dumps({"event": "progress", **progress}), flush=True)
    return progress


def run(
    config: Config, output: str | Path, resume: str | None = None,
    initial_checkpoint: str | Path | None = None,
    preflight_report: str | Path | None = None,
) -> dict:
    if resume is not None and initial_checkpoint is not None:
        raise ValueError("Choose either exact experiment resume or initial student weights")
    if config.environment == "pear_libero":
        from .robotics_preflight import sha256_file, validate_preflight

        if preflight_report is None:
            raise ValueError(
                "Robotics training is blocked until corrected-action, conditioning, "
                "and successful real teacher/student pilot evidence passes preflight"
            )
        verified = validate_preflight(config, preflight_report)
        candidate = verified["resolved_checkpoint_path"]
        if resume is not None:
            if sha256_file(resume) != verified["checkpoint_sha256"]:
                raise ValueError("Resume checkpoint differs from the validated candidate")
        else:
            if initial_checkpoint is not None and (
                sha256_file(initial_checkpoint) != verified["checkpoint_sha256"]
            ):
                raise ValueError("Initial checkpoint differs from the validated candidate")
            initial_checkpoint = candidate
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.json").exists() and resume is None:
        raise FileExistsError("Output already contains a run; use --resume or a new directory")
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    if config.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(config.device)
    env = teacher = trainer = replay = None
    failure = None
    iteration = 0
    stage = "initializing"
    initialization = None
    observation_archives = []

    def progress(next_stage, **details):
        nonlocal stage
        stage = next_stage
        return report_progress(
            output,
            stage,
            training_updates=trainer.updates if trainer is not None else 0,
            labels=replay.total_labels if replay is not None else 0,
            iteration=iteration,
            **details,
        )

    try:
        progress("initializing")
        env, teacher = make_components(config)
        if config.environment == "pear_libero":
            protocol = verified["verified_teacher_protocol"]
            verify_protocol(teacher.request_manifest, protocol["request_manifest"])
            if observed_model_identity(teacher.manifest) != protocol["observed_model_identity"]:
                raise ValueError("Teacher model discovery identity differs from pilot evidence")
            (output / "teacher_request_manifest.json").write_text(
                json.dumps(teacher.request_manifest, indent=2) + "\n"
            )
        teacher_manifest = getattr(teacher, "manifest", None)
        if teacher_manifest is not None:
            (output / "teacher_manifest.json").write_text(json.dumps(teacher_manifest, indent=2))
        student = Student(
            env.feature_dim,
            env.action_dim,
            env.action_kind,
            config.hidden,
            config.components,
            config.image_side
            if config.environment == "pear_libero" and config.student_encoder == "cnn"
            else 0,
            gripper_mode="categorical" if config.environment == "pear_libero" else "continuous",
            feature_normalization=(
                "standardize"
                if config.student_encoder == "smolvlm"
                and config.student_feature_normalization in ("auto", "standardize")
                else "none"
            ),
            mean_initialization=config.student_mean_initialization,
            initial_action_std=config.student_initial_action_std,
            covariance_mode=config.student_covariance_mode,
            fixed_action_std=config.student_fixed_action_std,
        ).to(config.device)
        if initial_checkpoint is not None:
            initial_state = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
            if canonical_student_spec(initial_state["model_spec"]) != student.spec:
                raise ValueError(
                    "Initial student architecture differs from the validated candidate"
                )
            student.load_state_dict(initial_state["model"])
            if hasattr(student.input_normalizer, "calibration_metadata"):
                student.input_normalizer.calibration_metadata = deepcopy(
                    initial_state.get("input_calibration"),
                )
            initialization = initial_student_provenance(initial_checkpoint, initial_state)
            (output / "initialization.json").write_text(json.dumps(initialization, indent=2))
        elif resume is None and student.feature_normalization == "standardize":
            # Calibration uses training observations only, never validation/test
            # frames or teacher actions. A long run instead starts from the exact
            # independently validated candidate, including its fitted statistics.
            calibration = np.stack([env.reset(seed).features for seed in config.train_trials])
            calibration_manifest = (
                env.encoder.manifest if config.vlm_state_encoding == "continuous" else None
            )
            student.fit_input_normalizer(torch.as_tensor(calibration, device=student.device),
                                         encoder_manifest=calibration_manifest)
            student.input_normalizer.calibration_metadata["training_trial_ids"] = list(
                config.train_trials,
            )
            student.input_normalizer.calibration_metadata["source"] = "all training-trial resets"
            (output / "input_calibration.json").write_text(json.dumps(
                student.input_normalizer.calibration_metadata, indent=2,
            ))
        trainer = DistillationTrainer(student, config.learning_rate)
        replay = ReplayBuffer(config.replay_capacity)
        support = SupportMonitor()
        encoder_manifest = getattr(getattr(env, "encoder", None), "manifest", None)
        if encoder_manifest:
            (output / "student_encoder.json").write_text(json.dumps(encoder_manifest, indent=2))
        start_iteration, episode_index = 1, 0
        validation_history = []
        baselines = None

        def checkpoint():
            save_checkpoint(
                output / "checkpoint.pt", student, trainer, replay, controller, config,
                iteration, episode_index, rng, curves, validation_history, baselines,
                initialization, observation_archives, encoder_manifest,
                getattr(teacher, "request_manifest", None),
            )
            if config.environment == "pear_libero":
                archived = sum(record["labels"] for record in observation_archives)
                (output / "observation_archives.json").write_text(json.dumps(dict(
                    schema_version=1, archives=observation_archives, archived_labels=archived,
                    labels_without_raw_observations=replay.total_labels - archived,
                    note="Earlier checkpoint archive roots remain referenced after resume",
                ), indent=2) + "\n")

        def eval_progress(evaluation_stage, actor="student"):
            return lambda **details: progress(evaluation_stage, actor=actor, **details)

        if resume:
            state = load_checkpoint(resume, student, trainer, replay, config, rng)
            controller = (
                HandoffController.from_state_dict(state["handoff"])
                if state["handoff"] is not None else None
            )
            validation_history = state.get("validation_history", [])
            baselines = state.get("baselines")
            initialization = state.get("initialization")
            observation_archives = state["observation_archives"]
            if initialization is not None:
                (output / "initialization.json").write_text(json.dumps(initialization, indent=2))
            curves = state["curves"]
            start_iteration, episode_index = state["iteration"] + 1, state["episode_index"]
            support.fit(replay)
            iteration = state["iteration"]
            progress("checkpoint_resumed", teacher_baseline_pending=controller is None)
        else:
            seeds = split_seeds(config, "validation")
            teacher_baseline = None
            if config.teacher_baseline_timing == "before_training":
                progress("teacher_baseline", episodes=len(seeds))
                teacher_baseline = evaluate(
                    env, teacher, student, seeds, config, actor="teacher",
                    progress_callback=eval_progress("teacher_baseline", "teacher"),
                )
                progress("teacher_baseline_complete", episodes=teacher_baseline["episodes"])
            progress("student_baseline", episodes=len(seeds))
            initial = evaluate(
                env, teacher, student, seeds, config,
                progress_callback=eval_progress("student_baseline"),
            )
            controller = (
                HandoffController(config.handoff, teacher_baseline["success_rate"])
                if teacher_baseline is not None else None
            )
            curves = [
                dict(
                    iteration=0,
                    labels=0,
                    validation_success=initial["success_rate"],
                    loss=None,
                    phase=controller.phase.value if controller else "awaiting_teacher_baseline",
                    updates=0,
                )
            ]
            baselines = dict(
                teacher=teacher_baseline,
                teacher_baseline_pending=controller is None,
            )
            baselines["initial_student" if initialization is not None else "untrained_student"] = (
                initial
            )
            progress("baseline_complete", teacher_baseline_pending=controller is None)
        if baselines is not None:
            (output / "baselines.json").write_text(json.dumps(baselines, indent=2))
        (output / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
        for iteration in range(start_iteration, config.iterations + 1):
            progress("collection_started", target_new_labels=config.labels_per_iteration)
            archive_directory = None
            if config.environment == "pear_libero":
                archive_parent = output / "observation_archive"
                archive_parent.mkdir(exist_ok=True)
                # An interrupted collection may already have immutable records.
                # A new attempt retains those records rather than overwriting UIDs.
                archive_directory = tempfile.mkdtemp(
                    prefix=f"iteration-{iteration:04d}-", dir=archive_parent,
                )
            episode_index, collection = collect(
                env,
                teacher,
                student,
                replay,
                config,
                iteration,
                episode_index,
                rng,
                controller,
                support,
                progress_callback=lambda **details: progress("collection_started", **details),
                observation_archive=archive_directory,
            )
            if "observation_archive" in collection:
                observation_archives.append(collection["observation_archive"])
            progress("collection_complete", new_labels=collection["labels"])
            losses = []
            synchronize(student)
            update_start = time.perf_counter()
            for _ in range(config.updates_per_iteration):
                batch = replay.sample(config.batch_size, iteration, config.recent_fraction, rng)
                losses.append(trainer.update(batch))
            synchronize(student)
            update_seconds = time.perf_counter() - update_start
            progress("optimizer_updates_complete")
            support.fit(replay)
            progress("student_validation")
            validation = evaluate(
                env, teacher, student, split_seeds(config, "validation", iteration), config,
                progress_callback=eval_progress("student_validation"),
            )
            validation_history.append(validation_record(config, validation, iteration))
            if controller is not None:
                qualify_validation(controller, validation_history[-1])
            row = dict(
                iteration=iteration,
                labels=replay.total_labels,
                validation_success=validation["success_rate"],
                loss=float(np.mean(losses)),
                phase=controller.phase.value if controller else "awaiting_teacher_baseline",
                updates=trainer.updates,
            )
            curves.append(row)
            with (output / "iterations.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        dict(
                            **row,
                            collection=collection,
                            update_seconds=update_seconds,
                            validation=validation,
                        )
                    )
                    + "\n"
                )
            checkpoint()
            print(json.dumps(row), flush=True)
        if controller is None:
            # Pure OPD never executes a controller decision. Its teacher baseline
            # can therefore wait until training is checkpointed. Qualification
            # uses actual saved student-only validation counts, not a placeholder.
            seeds = split_seeds(config, "validation")
            progress("teacher_baseline", episodes=len(seeds), teacher_baseline_pending=True)
            teacher_baseline = evaluate(
                env, teacher, student, seeds, config, actor="teacher",
                progress_callback=eval_progress("teacher_baseline", "teacher"),
            )
            baselines["teacher"] = teacher_baseline
            baselines["teacher_baseline_pending"] = False
            (output / "baselines.json").write_text(json.dumps(baselines, indent=2))
            controller = HandoffController(config.handoff, teacher_baseline["success_rate"])
            for saved_validation in validation_history:
                qualify_validation(controller, saved_validation)
            progress("teacher_baseline_complete", episodes=teacher_baseline["episodes"])

        # Retain the completed baseline and qualified controller even if a
        # subsequent final evaluation fails, including resume into a new folder.
        checkpoint()
        test_seeds = split_seeds(config, "test")
        deployment_controller = HandoffController.from_state_dict(controller.state_dict())
        evaluations = {}
        evaluation_dir = output / "evaluation"
        evaluation_dir.mkdir(exist_ok=True)
        simulator = env
        while hasattr(simulator, "env"):
            simulator = simulator.env
        for actor in ("student", "teacher", "handoff"):
            progress("final_evaluation", actor=actor, episodes=len(test_seeds))
            record_dir = getattr(simulator, "record_dir", None)
            if config.environment == "pear_libero":
                simulator.record_dir = str(evaluation_dir / actor)
            try:
                evaluations[actor] = evaluate(
                    env, teacher, student, test_seeds, config, actor=actor,
                    controller=deployment_controller if actor == "handoff" else None,
                    support=support if actor == "handoff" else None,
                    progress_callback=eval_progress("final_evaluation", actor),
                )
            finally:
                if config.environment == "pear_libero":
                    simulator.record_dir = record_dir
            (evaluation_dir / f"{actor}.json").write_text(
                json.dumps(evaluations[actor], indent=2)
            )
        result = dict(
            environment=config.environment,
            mode=config.mode,
            seed=config.seed,
            labels=replay.total_labels,
            updates=trainer.updates,
            initialization=initialization,
            observation_archives=observation_archives,
            student_parameters=sum(p.numel() for p in student.parameters())
            + (encoder_manifest["parameters"] if encoder_manifest else 0),
            trainable_student_parameters=sum(
                p.numel() for p in student.parameters() if p.requires_grad
            ),
            frozen_encoder=encoder_manifest,
            teacher_manifest=teacher_manifest,
            student=evaluations["student"],
            teacher=evaluations["teacher"],
            handoff=evaluations["handoff"],
            controller=controller.state_dict(),
            deployed_controller=deployment_controller.state_dict(),
            runtime=dict(
                python=platform.python_version(),
                torch=torch.__version__,
                platform=platform.platform(),
                device=config.device,
                cuda_peak_memory_bytes=(
                    torch.cuda.max_memory_allocated(config.device)
                    if config.device.startswith("cuda")
                    else None
                ),
            ),
        )
        (output / "results.json").write_text(json.dumps(result, indent=2))
        write_curves(output, curves)
        progress("complete")
        return result
    except BaseException as exc:
        failure = exc
        try:
            progress("failed", failed_stage=stage, error_type=type(exc).__name__, error=str(exc))
        except Exception:
            # A progress-file error must not hide the original training failure.
            pass
        raise
    finally:
        cleanup_error = None
        for component in (env, teacher):
            if hasattr(component, "close"):
                try:
                    component.close()
                except BaseException as exc:
                    if cleanup_error is None:
                        cleanup_error = exc
        if failure is None and cleanup_error is not None:
            try:
                progress(
                    "failed",
                    failed_stage="cleanup",
                    error_type=type(cleanup_error).__name__,
                    error=str(cleanup_error),
                )
            except Exception:
                pass
            raise cleanup_error
