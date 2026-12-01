import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from ssr_opd.config import Config
from ssr_opd.envs import GridTeacher, PickPlace
from ssr_opd.experiment import (
    canonical_student_spec,
    collect,
    evaluate,
    qualify_validation,
    run,
    split_seeds,
    validation_record,
)
from ssr_opd.handoff import HandoffController
from ssr_opd.policy import Student
from ssr_opd.replay import ReplayBuffer
from ssr_opd.trainer import SupportMonitor


def test_collector_is_student_on_policy_from_first_step_and_counts_labels():
    config = Config(labels_per_iteration=19)
    replay = ReplayBuffer(100)
    student = Student(11, 6)
    _, metrics = collect(
        PickPlace(),
        GridTeacher(),
        student,
        replay,
        config,
        1,
        0,
        np.random.default_rng(0),
        HandoffController(config.handoff, 1),
        SupportMonitor(),
    )
    assert metrics["teacher_executed_moves"] == 0
    assert metrics["student_executed_moves"] == 19
    assert metrics["teacher_queries"] == replay.total_labels == 19
    assert all(e.behavior == "student" for e in replay.items)


def test_student_validation_never_queries_teacher():
    class ForbiddenTeacher:
        def label(self, obs):
            raise AssertionError("Student-only evaluation queried teacher")

    config = Config(max_steps=5)
    result = evaluate(PickPlace(), ForbiddenTeacher(), Student(11, 6), [101, 102], config)
    assert result["teacher_queries"] == 0
    assert result["teacher_executed_moves"] == 0


def test_teacher_baseline_uses_action_api_and_counts_one_query_per_move():
    class Teacher:
        calls = 0

        def act(self, observation):
            self.calls += 1
            return 0

        def label(self, observation):
            pytest.fail("Evaluation must not request unused distributional targets")

    teacher = Teacher()
    config = Config(max_steps=2)
    result = evaluate(PickPlace(max_steps=2), teacher, Student(11, 6), [101, 102], config,
                      actor="teacher")
    assert result["teacher_queries"] == result["teacher_executed_moves"] == teacher.calls == 4


def test_no_split_leakage():
    config = Config()
    splits = [set(split_seeds(config, s)) for s in ["train", "validation", "test"]]
    assert not any(splits[i] & splits[j] for i in range(3) for j in range(i))
    env = PickPlace()
    starts = [{env.reset(seed).features.tobytes() for seed in split} for split in splits]
    assert not any(starts[i] & starts[j] for i in range(3) for j in range(i))
    with pytest.raises(ValueError, match="disjoint"):
        Config(
            environment="pear_libero",
            pear_root="x",
            simulator_python="x",
            validation_trials=list(range(20, 40)),
        )


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path):
    config = Config(
        iterations=1,
        labels_per_iteration=32,
        updates_per_iteration=3,
        batch_size=16,
        max_steps=8,
        eval_episodes=20,
        hidden=16,
    )
    run(config, tmp_path / "first")
    # Checkpoints made before initialization provenance was added still resume.
    legacy_path = tmp_path / "first/checkpoint.pt"
    legacy = torch.load(legacy_path, weights_only=True)
    legacy.pop("initialization")
    legacy.pop("observation_archives")
    for key in ("mean_initialization", "initial_action_std", "gripper_mode",
                "feature_normalization", "min_action_std", "covariance_mode", "fixed_action_std"):
        legacy["model_spec"].pop(key)
    for key in ("student_mean_initialization", "student_initial_action_std", "vlm_spatial_side",
                "student_covariance_mode", "student_fixed_action_std", "vlm_state_encoding"):
        legacy["config"].pop(key)
    torch.save(legacy, legacy_path)
    extended = replace(config, iterations=2)
    resumed = run(extended, tmp_path / "resumed", str(tmp_path / "first/checkpoint.pt"))
    full = run(extended, tmp_path / "full")
    a = torch.load(tmp_path / "resumed/checkpoint.pt", weights_only=True)
    b = torch.load(tmp_path / "full/checkpoint.pt", weights_only=True)
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name]), name
    assert a["handoff"] == b["handoff"]
    assert resumed["labels"] == full["labels"] == 64
    assert a["curves"] == b["curves"]
    progress = json.loads((tmp_path / "resumed/progress.json").read_text())
    assert progress["stage"] == "complete"
    assert progress["labels"] == 64
    assert progress["training_updates"] == resumed["updates"] == 6
    assert progress["iteration"] == 2
    assert progress["updated_at_utc"].endswith("+00:00")
    assert resumed["initialization"] is None
    assert "untrained_student" in a["baselines"]


def test_trained_initial_student_keeps_inherited_provenance_across_resume(tmp_path, monkeypatch):
    from ssr_opd import experiment

    config = Config(
        iterations=1, labels_per_iteration=4, updates_per_iteration=2, batch_size=4,
        max_steps=1, eval_episodes=1, hidden=8, handoff={"min_validation_episodes": 1},
    )
    student = Student(11, 6, hidden=8)
    candidate = tmp_path / "candidate.pt"
    legacy_spec = {key: value for key, value in student.spec.items()
                   if key not in ("mean_initialization", "initial_action_std", "covariance_mode",
                                  "fixed_action_std")}
    torch.save(dict(
        model_spec=legacy_spec, model=student.state_dict(), offline_only=True,
        offline_updates=1200, source_updates=1100, source_labels=352,
        source_checkpoint_sha256="a" * 64, train_indices=[0, 1, 3],
    ), candidate)
    output = tmp_path / "warm-started"
    actual_evaluate = experiment.evaluate

    def check_initialization_before_evaluation(*args, **kwargs):
        metadata = json.loads((output / "initialization.json").read_text())
        assert metadata["checkpoint_sha256"] == hashlib.sha256(candidate.read_bytes()).hexdigest()
        return actual_evaluate(*args, **kwargs)

    monkeypatch.setattr(experiment, "evaluate", check_initialization_before_evaluation)
    result = run(config, output, initial_checkpoint=candidate)
    saved = torch.load(output / "checkpoint.pt", weights_only=True)
    inherited = saved["initialization"]
    assert inherited == result["initialization"]
    assert inherited["source_checkpoint_sha256"] == "a" * 64
    assert inherited["inherited_counts"] == {
        "offline_updates": 1200, "updates": None, "total_labels": None,
        "source_updates": 1100, "source_labels": 352,
    }
    assert inherited["fit_observations"] == 3
    assert "this run only" in inherited["counter_scope"]
    assert "initial_student" in saved["baselines"]
    assert "untrained_student" not in saved["baselines"]
    assert result["updates"] == 2
    assert result["labels"] == 4

    monkeypatch.setattr(experiment, "evaluate", actual_evaluate)
    resumed_output = tmp_path / "resumed-warm-start"
    resumed = run(replace(config, iterations=2), resumed_output, str(output / "checkpoint.pt"))
    resumed_state = torch.load(resumed_output / "checkpoint.pt", weights_only=True)
    assert resumed["initialization"] == resumed_state["initialization"] == inherited
    assert json.loads((resumed_output / "initialization.json").read_text()) == inherited
    assert "initial_student" in resumed_state["baselines"]
    assert resumed["updates"] == 4
    assert resumed["labels"] == 8


def test_canonical_student_spec_preserves_rng_and_constructor_defaults():
    legacy = dict(feature_dim=11, action_dim=6, kind="categorical", hidden=8,
                  components=4, image_side=0)
    before = torch.get_rng_state().clone()
    spec = canonical_student_spec(legacy)
    assert torch.equal(torch.get_rng_state(), before)
    assert spec["mean_initialization"] == "default"
    assert spec["initial_action_std"] is None
    assert spec["gripper_mode"] == "continuous"
    assert spec["covariance_mode"] == "learned"
    assert spec["fixed_action_std"] is None


def test_configured_arm_initialization_reaches_experiment_student(tmp_path, monkeypatch):
    from ssr_opd import experiment

    config = Config(
        environment="reach", iterations=1, labels_per_iteration=2, updates_per_iteration=1,
        batch_size=2, max_steps=1, eval_episodes=1, hidden=8,
        handoff={"min_validation_episodes": 1}, student_mean_initialization="zero",
        student_initial_action_std=[0.25, 0.1],
    )
    actual_evaluate = experiment.evaluate
    checked = []

    def inspect_first_student(*args, **kwargs):
        student = args[2]
        if not checked:
            assert student.spec["mean_initialization"] == "zero"
            assert student.spec["initial_action_std"] == [0.25, 0.1]
            distribution = student.distribution(torch.randn(3, 6)).component_distribution.base_dist
            torch.testing.assert_close(distribution.loc, torch.zeros_like(distribution.loc))
            torch.testing.assert_close(
                distribution.scale, torch.tensor([0.25, 0.1]).expand_as(distribution.scale),
            )
            checked.append(True)
        return actual_evaluate(*args, **kwargs)

    monkeypatch.setattr(experiment, "evaluate", inspect_first_student)
    run(config, tmp_path / "configured")
    assert checked == [True]


@pytest.mark.parametrize("settings", [
    {"student_mean_initialization": "invalid"},
    {"student_initial_action_std": [0.1] * 5},
    {"student_initial_action_std": [0.1] * 5 + [True]},
    {"student_initial_action_std": [0.1] * 5 + [float("nan")]},
    {"student_initial_action_std": [0.1] * 5 + [0.0001]},
    {"student_initial_action_std": [0.1] * 5 + [3.0]},
    {"student_covariance_mode": "invalid"},
    {"student_fixed_action_std": [0.1] * 6},
    {"student_covariance_mode": "fixed"},
    {"student_covariance_mode": "fixed", "student_fixed_action_std": [0.1] * 5},
    {"student_covariance_mode": "fixed", "student_fixed_action_std": [0.1] * 5 + [True]},
])
def test_invalid_robot_initialization_settings_are_rejected(settings):
    with pytest.raises(ValueError, match="initialization|student_initial_action_std|covariance|"
                                        "student_fixed_action_std"):
        Config(environment="pear_libero", pear_root="unused", simulator_python="unused",
               handoff={"min_validation_episodes": 10}, **settings)


@pytest.mark.parametrize("settings", [
    {"learning_rate": float("nan")}, {"learning_rate": float("inf")},
    {"teacher_timeout_seconds": float("nan")}, {"teacher_timeout_seconds": float("inf")},
    {"action_deadline_ms": float("nan")}, {"action_deadline_ms": float("inf")},
    {"recent_fraction": float("nan")}, {"teacher_samples": 2.5},
    {"iterations": True}, {"batch_size": 1.5}, {"seed": -1}, {"seed": True},
])
def test_invalid_training_configuration_fails_before_startup(settings):
    with pytest.raises(ValueError):
        Config(**settings)


@pytest.mark.parametrize("settings", [
    {"train_trials": [False, 1, 2]}, {"train_trials": [0.5, 1, 2]},
    {"task_id": True}, {"task_id": -1},
])
def test_robot_identifiers_must_be_integer_trials_and_tasks(settings):
    with pytest.raises(ValueError, match="LIBERO"):
        Config(environment="pear_libero", pear_root="unused", simulator_python="unused",
               **settings)


def test_robot_initialization_roundtrips_and_legacy_replay_cannot_gain_spatial_features():
    import runpy
    from pathlib import Path

    config = Config(
        environment="pear_libero", pear_root="unused", simulator_python="unused",
        student_encoder="smolvlm", handoff={"min_validation_episodes": 10},
        student_mean_initialization="zero", student_initial_action_std=[0.25] * 3 + [0.001] * 3,
        student_covariance_mode="fixed", student_fixed_action_std=[0.25] * 3 + [0.001] * 3,
    )
    assert Config(**config.to_dict()) == config
    checkpoint = {"config": config.to_dict()}
    checkpoint["config"].pop("vlm_spatial_side")
    checkpoint["config"].pop("vlm_state_encoding")
    script = runpy.run_path(str(
        Path(__file__).parents[1] / "scripts/diagnose_student_conditioning.py"
    ))
    check = script["validate_replay_configuration"]
    check(config, checkpoint)
    with pytest.raises(ValueError, match="replay interpretation: vlm_spatial_side"):
        check(replace(config, vlm_spatial_side=16), checkpoint)
    with pytest.raises(ValueError, match="replay interpretation: vlm_state_encoding"):
        check(replace(config, vlm_state_encoding="continuous"), checkpoint)


def test_resume_rejects_replay_with_another_feature_dimension(tmp_path):
    config = Config(
        iterations=1, labels_per_iteration=2, updates_per_iteration=1, batch_size=2,
        max_steps=1, eval_episodes=1, hidden=8, handoff={"min_validation_episodes": 1},
    )
    run(config, tmp_path / "first")
    path = tmp_path / "first/checkpoint.pt"
    state = torch.load(path, weights_only=True)
    state["replay"][0]["features"] = torch.zeros(3)
    torch.save(state, path)
    with pytest.raises(ValueError, match="Replay feature dimensions"):
        run(replace(config, iterations=2), tmp_path / "resume", str(path))


def test_vision_student_forward_and_action_shape():
    student = Student(6 * 32**2 + 7, 7, "samples", image_side=32)
    features = np.zeros(6 * 32**2 + 7, np.float32)
    action, uncertainty = student.act(features)
    assert action.shape == (7,)
    assert np.isfinite(action).all() and np.isfinite(uncertainty)


def test_teacher_provenance_is_saved_before_first_baseline_query(tmp_path, monkeypatch):
    from ssr_opd import experiment
    from ssr_opd.handoff import HandoffConfig

    manifest = {"id": "test-teacher", "metadata": {"quantization": "nf4"}}

    class Teacher(GridTeacher):
        def label(self, observation):
            assert json.loads((tmp_path / "teacher_manifest.json").read_text()) == manifest
            return super().label(observation)

    teacher = Teacher()
    teacher.manifest = manifest
    monkeypatch.setattr(experiment, "make_components", lambda config: (PickPlace(), teacher))
    config = Config(
        iterations=1,
        labels_per_iteration=2,
        updates_per_iteration=1,
        max_steps=1,
        eval_episodes=1,
        handoff=HandoffConfig(min_validation_episodes=1),
    )
    result = run(config, tmp_path)
    assert result["teacher_manifest"] == manifest
    assert json.loads((tmp_path / "results.json").read_text())["teacher_manifest"] == manifest


def test_teacher_baseline_failure_reports_zero_training_and_preserves_error(tmp_path, monkeypatch):
    from ssr_opd import experiment
    from ssr_opd.handoff import HandoffConfig

    failure = RuntimeError("teacher stopped")

    class Teacher:
        def label(self, observation):
            current = json.loads((tmp_path / "progress.json").read_text())
            assert current["stage"] == "teacher_baseline"
            assert current["training_updates"] == current["labels"] == 0
            raise failure

        def close(self):
            raise ValueError("cleanup must not mask the teacher failure")

    monkeypatch.setattr(experiment, "make_components", lambda config: (PickPlace(), Teacher()))
    config = Config(
        iterations=1,
        labels_per_iteration=2,
        updates_per_iteration=1,
        max_steps=1,
        eval_episodes=1,
        handoff=HandoffConfig(min_validation_episodes=1),
    )
    with pytest.raises(RuntimeError) as caught:
        run(config, tmp_path)
    assert caught.value is failure
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["stage"] == "failed"
    assert progress["failed_stage"] == "teacher_baseline"
    assert progress["training_updates"] == progress["labels"] == 0
    assert progress["error"] == "teacher stopped"


def test_deferred_baseline_requires_pure_opd():
    for mode in ("off_policy", "handoff"):
        with pytest.raises(ValueError, match="pure opd"):
            Config(mode=mode, teacher_baseline_timing="before_final_evaluation")
    with pytest.raises(ValueError, match="baseline timing"):
        Config(teacher_baseline_timing="skip")


def test_deferred_baseline_preserves_training_and_qualifies_from_real_validation(
    tmp_path, monkeypatch,
):
    from ssr_opd import experiment

    config = Config(
        iterations=3, labels_per_iteration=8, updates_per_iteration=2,
        batch_size=8, max_steps=4, eval_episodes=20, hidden=16,
    )
    immediate = run(config, tmp_path / "immediate")
    output = tmp_path / "deferred"
    real_evaluate = experiment.evaluate
    real_observe = HandoffController.observe_validation_result
    evaluation_calls = []
    validations = []

    def evaluate_recorded(*args, **kwargs):
        status = json.loads((output / "progress.json").read_text())
        actor = kwargs.get("actor", "student")
        evaluation_calls.append((status["stage"], actor, status["training_updates"]))
        if status["stage"] == "teacher_baseline":
            saved = torch.load(output / "checkpoint.pt", weights_only=True)
            assert saved["updates"] == 6
            assert saved["handoff"] is None
            assert saved["baselines"]["teacher"] is None
            assert saved["baselines"]["teacher_baseline_pending"] is True
            assert [v["policy_version"] for v in saved["validation_history"]] == [1, 2, 3]
        return real_evaluate(*args, **kwargs)

    def observe_recorded(self, evidence):
        baseline = json.loads((output / "baselines.json").read_text())
        assert baseline["teacher"] is not None
        assert baseline["teacher_baseline_pending"] is False
        validations.append((evidence.successes, len(evidence.episode_ids), evidence.policy_version))
        return real_observe(self, evidence)

    monkeypatch.setattr(experiment, "evaluate", evaluate_recorded)
    monkeypatch.setattr(HandoffController, "observe_validation_result", observe_recorded)
    deferred = run(replace(config, teacher_baseline_timing="before_final_evaluation"), output)
    a = torch.load(tmp_path / "immediate/checkpoint.pt", weights_only=True)
    b = torch.load(output / "checkpoint.pt", weights_only=True)
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name]), name
    assert a["handoff"] == b["handoff"]
    assert a["validation_history"] == b["validation_history"]
    assert all(e["behavior"] == "student" for e in b["replay"])
    assert immediate["updates"] == deferred["updates"] == 6
    assert [(stage, actor) for stage, actor, _ in evaluation_calls[:4]] == [
        ("student_baseline", "student"),
        ("student_validation", "student"),
        ("student_validation", "student"),
        ("student_validation", "student"),
    ]
    assert evaluation_calls[4] == ("teacher_baseline", "teacher", 6)
    assert validations == [
        (batch["successes"], len(batch["episode_ids"]), batch["policy_version"])
        for v in b["validation_history"] for batch in v["batches"]
    ]


def test_deferred_finalization_survives_evaluation_failure_and_resume(tmp_path, monkeypatch):
    from ssr_opd import experiment
    from ssr_opd.handoff import HandoffConfig

    config = Config(
        iterations=2, labels_per_iteration=3, updates_per_iteration=2,
        batch_size=3, max_steps=2, eval_episodes=2, hidden=8,
        handoff=HandoffConfig(min_validation_episodes=2),
        teacher_baseline_timing="before_final_evaluation",
    )
    real_evaluate = experiment.evaluate
    baseline_calls = []
    fail_handoff = True

    def evaluate_recorded(*args, **kwargs):
        status = json.loads((tmp_path / "progress.json").read_text())
        if status["stage"] == "teacher_baseline":
            baseline_calls.append(status["training_updates"])
        if kwargs.get("actor") == "handoff" and fail_handoff:
            raise RuntimeError("handoff evaluation interrupted")
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(experiment, "evaluate", evaluate_recorded)
    with pytest.raises(RuntimeError, match="handoff evaluation interrupted"):
        run(config, tmp_path)
    state = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert state["updates"] == 4
    assert state["handoff"]["last_version"] == 2
    assert len(state["validation_history"]) == 2
    assert state["baselines"]["teacher_baseline_pending"] is False
    assert (tmp_path / "evaluation/student.json").is_file()
    assert (tmp_path / "evaluation/teacher.json").is_file()
    assert not (tmp_path / "evaluation/handoff.json").exists()
    assert not (tmp_path / "results.json").exists()
    fail_handoff = False
    resumed = run(config, tmp_path, str(tmp_path / "checkpoint.pt"))
    assert resumed["updates"] == 4
    assert resumed["controller"]["last_version"] == 2
    assert baseline_calls == [4]


def test_deferred_baseline_failure_retains_trainable_checkpoint(tmp_path, monkeypatch):
    from ssr_opd import experiment
    from ssr_opd.handoff import HandoffConfig

    config = Config(
        iterations=1, labels_per_iteration=3, updates_per_iteration=2,
        batch_size=3, max_steps=2, eval_episodes=2, hidden=8,
        handoff=HandoffConfig(min_validation_episodes=2),
        teacher_baseline_timing="before_final_evaluation",
    )
    real_evaluate = experiment.evaluate

    def fail_baseline(*args, **kwargs):
        if kwargs.get("actor") == "teacher":
            raise RuntimeError("baseline unavailable")
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(experiment, "evaluate", fail_baseline)
    with pytest.raises(RuntimeError, match="baseline unavailable"):
        run(config, tmp_path)
    state = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert state["updates"] == 2
    assert state["handoff"] is None
    assert len(state["validation_history"]) == 1
    monkeypatch.setattr(experiment, "evaluate", real_evaluate)
    result = run(config, tmp_path, str(tmp_path / "checkpoint.pt"))
    assert result["updates"] == 2
    assert result["controller"]["validations"] == 1
    assert result["labels"] == 3


def test_collection_and_episode_progress_reports_completed_work():
    config = Config(labels_per_iteration=5, max_steps=2, max_pending=1)
    student = Student(11, 6)
    replay = ReplayBuffer(100)
    label_progress = []
    collect(
        PickPlace(), GridTeacher(), student, replay, config, 1, 0,
        np.random.default_rng(0), None, SupportMonitor(),
        progress_callback=lambda **details: label_progress.append(details),
    )
    assert [p["completed_new_labels"] for p in label_progress] == [1, 2, 3, 4, 5]
    assert label_progress[-1]["pending_labels"] == 0
    assert all(p["target_new_labels"] == 5 for p in label_progress)
    episode_progress = []
    result = evaluate(
        PickPlace(), GridTeacher(), student, [100, 101], config,
        progress_callback=lambda **details: episode_progress.append(details),
    )
    assert [p["completed_episodes"] for p in episode_progress] == [1, 2]
    assert all(p["total_episodes"] == 2 for p in episode_progress)
    assert all(p["teacher_queries"] == 0 for p in episode_progress)
    assert all(
        e["termination_reason"] in ("success", "environment_done", "macro_step_limit")
        for e in result["episode_records"]
    )


def robotics_validation_fixture(config, successes):
    episodes = [
        dict(seed=seed, success=success, completed=True, steps=3, native_steps=220,
             native_step_limit=220, termination_reason="success" if success else "environment_done")
        for seed, success in zip(config.validation_trials, successes, strict=True)
    ]
    return dict(
        actor="student", successes=sum(successes), episodes=len(episodes),
        episode_records=episodes, teacher_queries=0, teacher_executed_moves=0,
        step_records=[dict(seed=e["seed"], step=0, actor="student") for e in episodes],
    )


def test_handoff_batches_qualify_one_checkpoint_without_inheriting_old_success():
    from ssr_opd.handoff import HandoffConfig, Phase

    config = Config(
        environment="pear_libero", pear_root="unused", simulator_python="unused",
        train_trials=list(range(10)), validation_trials=list(range(10, 40)),
        test_trials=list(range(40, 50)),
        handoff=HandoffConfig(
            min_validation_episodes=10, promote_success=0.7,
            teacher_margin=0.3, demote_success=0.5,
        ),
    )
    evaluation = robotics_validation_fixture(config, [True] * 30)
    record = validation_record(config, evaluation, policy_version=1)
    assert [len(batch["episode_ids"]) for batch in record["batches"]] == [10, 10, 10]
    ids = [episode for batch in record["batches"] for episode in batch["episode_ids"]]
    assert len(set(ids)) == 30
    assert set(ids) == {f"pear_libero:libero_spatial:task-0:start-{seed}" for seed in range(10, 40)}
    controller = HandoffController(config.handoff, teacher_success=1.0)
    qualify_validation(controller, record)
    assert controller.phase == Phase.PRIMARY
    assert controller.last_version == 1
    assert controller.validations == 3
    assert controller.config.promote_success == 0.7
    next_evaluation = robotics_validation_fixture(config, [False] * 30)
    next_record = validation_record(config, next_evaluation, policy_version=2)
    qualify_validation(controller, next_record)
    assert controller.last_version == 2
    assert controller.phase == Phase.STARTUP
    assert controller.validations == 3
    assert controller.good == 0
    assert controller.validation_batches == [
        "policy-2:validation-0", "policy-2:validation-1", "policy-2:validation-2",
    ]
    with pytest.raises(ValueError, match="Repeated batch"):
        qualify_validation(controller, next_record)


def test_validation_evidence_rejects_assistance_wrong_starts_and_aggregate_only_history():
    from copy import deepcopy

    from ssr_opd.handoff import HandoffConfig

    config = Config(
        environment="pear_libero", pear_root="unused", simulator_python="unused",
        handoff=HandoffConfig(min_validation_episodes=10),
    )
    evaluation = robotics_validation_fixture(config, [True] * 10)
    assisted = deepcopy(evaluation)
    assisted["teacher_executed_moves"] = 1
    with pytest.raises(ValueError, match="student-only"):
        validation_record(config, assisted, 1)
    wrong_start = deepcopy(evaluation)
    wrong_start["episode_records"][0]["seed"] = config.test_trials[0]
    with pytest.raises(ValueError, match="held-out starts"):
        validation_record(config, wrong_start, 1)
    controller = HandoffController(config.handoff, 1.0)
    with pytest.raises(ValueError, match="provenance"):
        qualify_validation(controller, dict(policy_version=1, successes=10, count=10))


@pytest.mark.parametrize("teacher_fails", [False, True])
def test_robot_evaluation_dispatches_only_controller_approved_actions(teacher_fails):
    from ssr_opd.handoff import HandoffConfig
    from ssr_opd.types import Observation, TeacherTarget

    class PausedRobot:
        def __init__(self):
            self.actions = []
            self.current_steps = 0

        def observation(self):
            return Observation(
                np.zeros(3, dtype=np.float32),
                dict(native_steps=self.current_steps, native_step_limit=1),
            )

        def reset(self, seed):
            self.current_steps = 0
            return self.observation()

        def step(self, action):
            self.actions.append(action)
            self.current_steps += 1
            return self.observation(), True, True

    robot = PausedRobot()

    class Teacher:
        def label(self, observation):
            assert controller.owner == "hold"
            assert robot.current_steps == 0
            if teacher_fails:
                raise RuntimeError("teacher unavailable")
            return TeacherTarget("samples", np.full((2, 7), .25))

    config = Config(
        environment="pear_libero", pear_root="unused", simulator_python="unused",
        max_steps=220, handoff=HandoffConfig(min_validation_episodes=10),
    )
    controller = HandoffController(config.handoff, 1.0)
    controller.activate_policy(1)
    progress = []
    result = evaluate(
        robot, Teacher(), Student(3, 7, "samples"), [40, 41], config,
        actor="handoff", controller=controller,
        progress_callback=lambda **details: progress.append(details),
    )
    assert result["teacher_queries"] == 2
    assert result["student_executed_moves"] == 0
    assert result["hold_decisions"] == (4 if teacher_fails else 2)
    assert result["aborted_episodes"] == (2 if teacher_fails else 0)
    assert progress[-1]["processed_episodes"] == 2
    if teacher_fails:
        assert robot.actions == []
        assert result["teacher_executed_moves"] == 0
        assert result["controller_metrics"]["teacher_failures"] == 2
        assert result["completed_episodes"] == progress[-1]["completed_episodes"] == 0
        assert all(e["steps"] == e["native_steps"] == 0 for e in result["episode_records"])
        assert all(e["termination_reason"] == "handoff_hold" for e in result["episode_records"])
        assert all(e["hold_reason"] == "teacher_failed" for e in result["episode_records"])
    else:
        assert robot.actions == [(.25,) * 7, (.25,) * 7]
        assert result["teacher_executed_moves"] == result["successes"] == 2
        assert result["controller_metrics"]["teacher_actions"] == 2
        assert result["completed_episodes"] == progress[-1]["completed_episodes"] == 2


@pytest.mark.parametrize("actor", ["student", "handoff"])
def test_robot_macro_cap_is_truncated_and_cannot_qualify_student(actor):
    from ssr_opd.types import Observation

    class Robot:
        def reset(self, seed):
            self.native_steps = 0
            return self.observation()

        def observation(self):
            return Observation(np.zeros(3, np.float32), dict(
                native_steps=self.native_steps, native_step_limit=220,
            ))

        def step(self, action):
            self.native_steps += 1
            return self.observation(), False, False

    class Teacher:
        def act(self, observation):
            assert actor == "handoff", "Student-only evaluation queried teacher"
            return np.zeros(7, np.float32)

    config = Config(environment="pear_libero", pear_root="unused", simulator_python="unused",
                    max_steps=2, handoff={"min_validation_episodes": 10})
    controller = HandoffController(config.handoff, 1.) if actor == "handoff" else None
    if controller is not None:
        controller.activate_policy(1)
    progress = []
    result = evaluate(Robot(), Teacher(), Student(3, 7, "samples"), config.validation_trials,
                      config, actor=actor, controller=controller,
                      progress_callback=lambda **details: progress.append(details))
    assert result["completed_episodes"] == result["aborted_episodes"] == 0
    assert result["truncated_episodes"] == len(config.validation_trials)
    assert progress[-1]["truncated_episodes"] == result["truncated_episodes"]
    for episode in result["episode_records"]:
        assert episode["native_steps"] == 2 < episode["native_step_limit"]
        assert episode["truncated"] and not episode["completed"] and not episode["aborted"]
        assert episode["termination_reason"] == "macro_step_limit"
        assert episode["hold_reason"] is None
    if actor == "student":
        with pytest.raises(ValueError, match="student-only validation"):
            validation_record(config, result, policy_version=1)
    else:
        assert controller.failures == 0
        episodes = [event for event in controller.events if event["kind"] == "episode"]
        assert len(episodes) == len(config.validation_trials)
        assert all(not event["completed"] for event in episodes)
        repeated = evaluate(Robot(), Teacher(), Student(3, 7, "samples"),
                            config.validation_trials, config, actor=actor, controller=controller)
        assert repeated["truncated_episodes"] == len(config.validation_trials)
        ids = [event["episode_id"] for event in controller.events if event["kind"] == "episode"]
        assert len(ids) == len(set(ids)) == 2 * len(config.validation_trials)
        assert controller.failures == 0
