"""Controlled, state-observed LIBERO distributional OPD and separate handoff.

This is a numerical-teacher baseline, not PEAR/vision distillation. Every training
transition executes the student. The frozen geometric teacher supplies full
conditional action-distribution parameters at those same pre-action states.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from ssr_opd.gaussian_opd import HybridGaussianOPDTrainer
from ssr_opd.policy import Student
from ssr_opd.simple_libero import FEATURE_FIELDS, FEATURE_SCHEMA, TASKS, SimpleLibero, SimpleTeacher

ROOT = Path(__file__).resolve().parents[1]


def _validate_resume_calibration(state, settings):
    """Bind the declared fixed physical transform to the actual loaded buffers."""
    mean = np.zeros(len(FEATURE_FIELDS), dtype=np.float32)
    scale = np.array([.1 if "_minus_" in name or name.startswith("sin_") else 1.
                      for name in FEATURE_FIELDS], dtype=np.float32)
    expected = dict(kind="declared-physical-scales-v1", feature_schema=settings["feature_schema"],
                    mean=mean.tolist(), scale=scale.tolist(), estimated_from_data=False)
    if state.get("input_calibration") != expected:
        raise ValueError("Resume normalization calibration metadata changed")
    model = state.get("model", {})
    fitted = model.get("input_normalizer.fitted")
    if (not isinstance(fitted, torch.Tensor) or fitted.dtype != torch.bool
            or fitted.shape != torch.Size([]) or not bool(fitted)):
        raise ValueError("Resume normalization calibration must be fitted")
    for name, value in (("mean", mean), ("scale", scale)):
        actual = model.get(f"input_normalizer.{name}")
        if (not isinstance(actual, torch.Tensor) or actual.dtype != torch.float32
                or not torch.equal(actual, torch.from_numpy(value))):
            raise ValueError("Resume normalization calibration buffers disagree with metadata")


def load_resume(path, settings, source_hashes, *, resume_from_runner_sha256=None):
    """Resume only the same teacher, state schema, optimizer and collection protocol."""
    path = Path(path).resolve()
    payload = path.read_bytes()
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    original = state["config"]
    fields = (
        "kind", "tasks", "hidden", "learning_rate", "action_std", "seed", "batch_size",
        "recent_fraction", "replay_capacity", "labels_per_task", "updates_per_iteration",
        "feature_schema", "task_contracts", "teacher_manifest", "training_trials",
        "validation_trials", "test_trials",
    )
    if any(original.get(key) != settings.get(key) for key in fields):
        raise ValueError("Resume requires an identical teacher and training protocol")
    if original.get("separate_gripper_body", False) != settings.get("separate_gripper_body", False):
        raise ValueError("Resume requires an identical teacher and training protocol")
    previous_sources = json.loads((path.parent / "source_hashes.json").read_text())
    runner_path = str(Path(__file__).relative_to(ROOT))
    previous_runner = previous_sources.get(runner_path)
    current_runner = source_hashes.get(runner_path)
    if (not isinstance(previous_runner, str) or not re.fullmatch(r"[0-9a-f]{64}", previous_runner)
            or not isinstance(current_runner, str)
            or not re.fullmatch(r"[0-9a-f]{64}", current_runner)):
        raise ValueError("Resume source is missing a valid runner SHA-256")
    if resume_from_runner_sha256 is not None:
        if (not isinstance(resume_from_runner_sha256, str)
                or not re.fullmatch(r"[0-9a-fA-F]{64}", resume_from_runner_sha256)):
            raise ValueError("Reviewed legacy runner SHA-256 must contain exactly 64 hex digits")
        if resume_from_runner_sha256.lower() != previous_runner:
            raise ValueError("Reviewed legacy runner SHA-256 does not match checkpoint source")
    elif previous_runner != current_runner:
        raise ValueError(f"Resume source changed: {runner_path}")
    for name in ("simple_libero", "simple_libero_worker", "gaussian_opd", "policy",
                 "feature_normalization", "hybrid_distribution", "losses", "pear"):
        relative = f"src/ssr_opd/{name}.py"
        if previous_sources.get(relative) != source_hashes.get(relative):
            raise ValueError(f"Resume source changed: {relative}")
    if (state["teacher_executed_training_moves"] != 0
            or state["student_executed_training_moves"] != state["labels"]):
        raise ValueError("Resume requires exclusively student-executed training states")
    _validate_resume_calibration(state, settings)
    return state, dict(checkpoint=str(path), checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
                       inherited_updates=state["updates"], inherited_labels=state["labels"],
                       inherited_iterations=state["iteration"],
                       runner_source=dict(path=runner_path, previous_sha256=previous_runner,
                                          current_sha256=current_runner,
                                          explicit_migration=resume_from_runner_sha256 is not None))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def check_policy(env, student, teacher, trials, actor, max_actions=220):
    """Training-start diagnostics only; never returns qualification evidence."""
    records = []
    for trial in trials:
        observation = env.reset(trial)
        success = done = False
        for step in range(max_actions):
            action = (teacher.act(observation) if actor == "teacher"
                      else student.act(observation.features, deterministic=True)[0])
            observation, done, success = env.step_with_actor(action, actor=actor)
            if done:
                break
        records.append(dict(trial_id=trial, actor=actor, success=bool(success),
                            completed=bool(done), truncated=not done, steps=step + 1,
                            native_steps=observation.context["native_steps"],
                            native_step_limit=observation.context["native_step_limit"]))
    return dict(successes=sum(r["success"] for r in records), episodes=len(records),
                records=records, teacher_queries=0 if actor == "student" else
                sum(r["steps"] for r in records))


def run(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Use an empty output directory")
    if getattr(args, "resume_from_runner_sha256", None) is not None and not args.resume:
        raise ValueError("A reviewed legacy runner SHA-256 requires --resume")
    if not args.tasks or len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Choose unique tasks")
    for task in args.tasks:
        if task not in TASKS:
            raise ValueError(f"Unknown task: {task}")
    if not 1 <= args.iterations <= 100 or not 1 <= args.labels_per_task <= 512:
        raise ValueError("Bounded run requires iterations<=100 and labels_per_task<=512")
    if not 1 <= args.updates_per_iteration <= 500:
        raise ValueError("Bounded run requires updates_per_iteration<=500")
    if not 0 <= args.recent_fraction <= 1 or args.replay_capacity < args.labels_per_task:
        raise ValueError("Invalid student-state replay settings")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    teacher = SimpleTeacher(arm_std=args.action_std)
    environments = {}
    started = time.perf_counter()
    labels = teacher_moves = student_moves = 0
    trainer = None
    iteration = 0

    def progress(stage, **details):
        row = dict(stage=stage, iteration=iteration, labels=labels,
                   updates=0 if trainer is None else trainer.updates,
                   training_teacher_moves=teacher_moves, training_student_moves=student_moves,
                   elapsed_seconds=time.perf_counter() - started)
        row.update(details)
        write_json(output / "progress.json", row)
        print(json.dumps(row), flush=True)

    settings = vars(args).copy()
    settings.update(kind="controlled_privileged_state_libero_opd",
                    teacher="geometric numerical teacher, not PEAR",
                    teacher_manifest=teacher.manifest,
                    objective="analytic KL(teacher || student), Gaussian arm + categorical gripper",
                    collection="student actions only; explicit recent/historical state replay",
                    feature_schema=FEATURE_SCHEMA,
                    task_contracts={task: TASKS[task] for task in args.tasks},
                    training_trials=list(range(10)), validation_trials=list(range(10, 40)),
                    test_trials=list(range(40, 50)), long_run_authorized=False)
    source_paths = [Path(__file__), *(ROOT / "src/ssr_opd" / f"{name}.py" for name in (
        "simple_libero", "simple_libero_worker", "simple_handoff_eval", "gaussian_opd",
        "policy", "feature_normalization", "hybrid_distribution", "losses",
        "handoff", "handoff_runtime", "pear",
    ))]
    source_hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths if path.exists()
    }
    resume_state = None
    if args.resume:
        resume_state, inherited = load_resume(
            args.resume, settings, source_hashes,
            resume_from_runner_sha256=getattr(args, "resume_from_runner_sha256", None),
        )
        settings["resume_provenance"] = inherited
    write_json(output / "config.json", settings)
    write_json(output / "source_hashes.json", source_hashes)
    try:
        progress("teacher_pilot")
        baselines = {}
        for task in args.tasks:
            environments[task] = SimpleLibero(args.pear_root, args.simulator_python, task=task)
            baselines[task] = check_policy(environments[task], None, teacher, [0, 1, 2], "teacher")
            write_json(output / "teacher_pilots.json", baselines)
            if baselines[task]["successes"] != 3:
                progress("teacher_pilot_failed", task=task, result=baselines[task])
                return
        feature_dims = {env.feature_dim for env in environments.values()}
        if len(feature_dims) != 1:
            raise ValueError("Shared student requires one feature schema across tasks")
        student = Student(feature_dims.pop(), 7, "samples", hidden=args.hidden, components=1,
                          gripper_mode="categorical", mean_initialization="zero",
                          feature_normalization="standardize",
                          covariance_mode="fixed", fixed_action_std=args.action_std,
                          separate_gripper_body=getattr(args, "separate_gripper_body", False))
        scales = np.array([.1 if "_minus_" in name or name.startswith("sin_") else 1.
                           for name in FEATURE_FIELDS], dtype=np.float32)
        student.input_normalizer.configure_fixed(
            np.zeros(len(FEATURE_FIELDS), np.float32), scales, feature_schema=FEATURE_SCHEMA,
        )
        trainer = HybridGaussianOPDTrainer(student, args.learning_rate)
        episode_indices = {task: 0 for task in args.tasks}
        history = None
        if resume_state is not None:
            if resume_state["model_spec"] != student.spec:
                raise ValueError("Resume model specification changed")
            student.load_state_dict(resume_state["model"], strict=True)
            student.input_normalizer.calibration_metadata = resume_state["input_calibration"]
            trainer.optimizer.load_state_dict(resume_state["optimizer"])
            trainer.updates = resume_state["updates"]
            labels = resume_state["labels"]
            student_moves = resume_state["student_executed_training_moves"]
            iteration = resume_state["iteration"]
            episode_indices = resume_state["episode_indices"].copy()
            history = [tensor.numpy().copy() for tensor in resume_state["replay"]]
            torch.set_rng_state(resume_state["torch_rng"])
            rng.bit_generator.state = resume_state["numpy_rng"]
        before = {task: check_policy(env, student, teacher, [0, 1, 2], "student")
                  for task, env in environments.items()}
        write_json(output / ("resumed_student.json" if resume_state is not None
                             else "untrained_student.json"), before)
        curves = []
        first_iteration = iteration + 1
        for iteration in range(first_iteration, first_iteration + args.iterations):
            progress("student_collection")
            features, means, scales, grippers, provenance = [], [], [], [], []
            for task, env in environments.items():
                collected = 0
                while collected < args.labels_per_task:
                    trial = episode_indices[task] % 10
                    episode_indices[task] += 1
                    observation = env.reset(trial)
                    for step in range(220):
                        source_features = observation.features.copy()
                        mean, scale, probs = teacher.distribution(observation)
                        action, _ = student.act(source_features, deterministic=False)
                        previous_native = observation.context["native_steps"]
                        observation, done, success = env.step_with_actor(action, actor="student")
                        current_native = observation.context["native_steps"]
                        if not (previous_native < current_native
                                <= observation.context["native_step_limit"]):
                            raise ValueError("Student action did not advance the native simulator")
                        if observation.context.get("executed_actor") != "student":
                            raise ValueError("Training transition was not executed by the student")
                        features.append(source_features)
                        means.append(np.array(mean, copy=True))
                        scales.append(np.array(scale, copy=True))
                        grippers.append(np.array(probs, copy=True))
                        provenance.append(dict(task=task, trial_id=trial,
                                               episode=episode_indices[task], step=step,
                                               policy_updates=trainer.updates, actor="student",
                                               action=np.asarray(action).tolist(),
                                               native_before=previous_native,
                                               native_after=current_native,
                                               success_after=bool(success)))
                        student_moves += 1
                        collected += 1
                        labels += 1
                        if done or collected >= args.labels_per_task:
                            break
            arrays = [np.stack(values) for values in (features, means, scales, grippers)]
            np.savez_compressed(output / f"batch-{iteration:03d}.npz",
                                features=arrays[0], teacher_mean=arrays[1],
                                teacher_std=arrays[2], teacher_gripper_probs=arrays[3])
            write_json(output / f"collection-{iteration:03d}.json", provenance)
            progress("optimizer_updates")
            losses = []
            for _ in range(args.updates_per_iteration):
                size = args.batch_size
                recent_size = round(size * args.recent_fraction) if history is not None else size
                indices = rng.integers(len(features), size=recent_size)
                batch = [array[indices] for array in arrays]
                if recent_size < size:
                    old_indices = rng.integers(len(history[0]), size=size - recent_size)
                    batch = [np.concatenate((new, old[old_indices]))
                             for new, old in zip(batch, history, strict=True)]
                losses.append(trainer.update(*batch))
            history = (arrays if history is None else
                       [np.concatenate((old, new))[-args.replay_capacity:]
                        for old, new in zip(history, arrays, strict=True)])
            state = dict(kind=settings["kind"], config=settings, model_spec=student.spec,
                         model=student.state_dict(), optimizer=trainer.optimizer.state_dict(),
                         input_calibration=student.input_normalizer.calibration_metadata,
                         replay=[torch.from_numpy(array) for array in history],
                         updates=trainer.updates, labels=labels, iteration=iteration,
                         teacher_executed_training_moves=teacher_moves,
                         student_executed_training_moves=student_moves,
                         torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state,
                         episode_indices=episode_indices)
            temporary = output / "checkpoint.tmp"
            torch.save(state, temporary)
            temporary.replace(output / "checkpoint.pt")
            diagnostic = {task: check_policy(env, student, teacher, [0, 1, 2], "student")
                          for task, env in environments.items()}
            row = dict(iteration=iteration, updates=trainer.updates, labels=labels,
                       mean_kl=float(np.mean(losses)), diagnostic=diagnostic)
            curves.append(row)
            write_json(output / "learning_curve.json", curves)
            progress("training_start_diagnostic", **row)
            if all(result["successes"] == 3 for result in diagnostic.values()):
                progress("small_learning_pilot_passed")
                break
        else:
            progress("small_learning_pilot_not_passed")
            return
        if args.evaluate_handoff:
            from ssr_opd.simple_handoff_eval import evaluate_simple_handoff

            checkpoint_sha = hashlib.sha256((output / "checkpoint.pt").read_bytes()).hexdigest()
            results = {}
            for task in args.tasks:
                progress("handoff_evaluation", task=task)
                results[task] = evaluate_simple_handoff(
                    lambda task=task: SimpleLibero(
                        args.pear_root, args.simulator_python, task=task,
                    ),
                    student, teacher, checkpoint_sha256=checkpoint_sha, task_id=task,
                )
                write_json(output / f"evaluation-{task}.json", results[task])
            write_json(output / "results.json", results)
        progress("complete")
    except BaseException as exc:
        progress("failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        for env in environments.values():
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", help="Matching checkpoint; iterations counts additional rounds")
    parser.add_argument("--resume-from-runner-sha256", help=(
        "Explicit reviewed legacy runner digest for a compatible runner-only migration; "
        "all teacher, model, normalization and collection checks still apply"
    ))
    parser.add_argument("--tasks", nargs="+", default=["cream_cheese"])
    parser.add_argument("--pear-root", default=str(ROOT / "external/pear"))
    parser.add_argument("--simulator-python", default=str(ROOT / ".venv-sim/bin/python"))
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--labels-per-task", type=int, default=48)
    parser.add_argument("--updates-per-iteration", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--recent-fraction", type=float, default=.5)
    parser.add_argument("--replay-capacity", type=int, default=8192)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--separate-gripper-body", action="store_true", help=(
        "Use independent arm and gripper feature trunks with the same exact joint KL objective"
    ))
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--action-std", type=float, nargs=6,
                        default=[.01, .01, .01, .002, .002, .002])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--evaluate-handoff", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
