"""Synthetic control-loop regressions, explicitly not native robot evidence."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from ssr_opd.handoff import Phase
from ssr_opd.policy import Student
from ssr_opd.simple_handoff_eval import SimpleHandoffEvalConfig, evaluate_simple_handoff
from ssr_opd.types import Observation

TASK = "libero_object:cream_cheese:lift"
CHECKPOINT = "a" * 64


class TestStudent(torch.nn.Module):
    __test__ = False

    def __init__(self, action=0., mutate=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(action))
        self.mutate = mutate

    def act(self, features, deterministic=False):
        assert deterministic
        if self.mutate:
            with torch.no_grad():
                self.weight.add_(.01)
        return np.full(7, self.weight.detach().item()), .95 if features[0] == 9 else .1


class Teacher:
    def __init__(self, action=1.):
        self.action = action

    def act(self, obs):
        return np.full(7, self.action)

    def distribution(self, obs):
        pytest.fail("Evaluation must not query distributional training targets")


class TestEnv:
    __test__ = False
    backend = "unit_test"
    action_dim = feature_dim = 7

    def __init__(self, starts, *, challenge=False, defect=None, success_rule=None):
        self.starts = starts
        self.challenge, self.defect, self.success_rule = challenge, defect, success_rule
        self.closed = False

    def observation(self):
        features = np.zeros(7)
        if self.challenge and self.native == 1:
            features[0] = 9
        return Observation(features, dict(task_id=TASK, native_steps=self.native,
                                          native_step_limit=2))

    def reset(self, trial):
        self.starts.append(trial)
        self.native = 0
        return self.observation()

    def step(self, action):
        if self.defect == "raise":
            raise RuntimeError("simulator failed after dispatch")
        self.native += 1
        obs = self.observation()
        done = self.native == 2
        success = done and (self.success_rule(action) if self.success_rule else True)
        if self.defect == "no_progress":
            obs.context["native_steps"] = 0
        elif self.defect == "overflow":
            obs.context["native_steps"] = 3
        elif self.defect == "changed_limit":
            obs.context["native_step_limit"] = 3
        elif self.defect == "early_failure":
            done, success = True, False
        elif self.defect == "success_without_done":
            done, success = False, True
        elif self.defect == "nonboolean":
            done = 1
        elif self.defect == "wrong_task":
            obs.context["task_id"] = "another-task"
        return obs, done, success

    def close(self):
        self.closed = True


def evaluate(student=None, teacher=None, config=None, **env_options):
    starts, envs = [], []

    def factory():
        env = TestEnv(starts, **env_options)
        envs.append(env)
        return env

    result = evaluate_simple_handoff(
        factory, student if student is not None else TestStudent(), teacher or Teacher(),
        checkpoint_sha256=CHECKPOINT, task_id=TASK, config=config,
    )
    assert all(env.closed for env in envs)
    return result, starts


def test_matched_starts_and_disjoint_batches_qualify_only_one_frozen_model():
    student = TestStudent()
    result, starts = evaluate(student=student)
    assert result["native_robotics_evidence"] is False
    assert result["checkpoint_sha256"] == CHECKPOINT and result["policy_version"] == 1
    assert len(result["evaluated_student_sha256"]) == 64 and student.training
    qualification = result["qualification"]
    assert qualification["student_primary"] and qualification["teacher_baseline_ready"]
    assert [batch["phase_after"] for batch in qualification["batches"]] == [
        Phase.TRIAL, Phase.TRIAL, Phase.PRIMARY,
    ]
    assert [batch["trial_ids"] for batch in qualification["batches"]] == [
        list(range(10, 20)), list(range(20, 30)), list(range(30, 40)),
    ]
    assert result["startup_demonstration"]["teacher_executed_moves"] == 2
    assert result["startup_demonstration"]["student_executed_moves"] == 0
    assert result["student_validation"]["teacher_queries"] == 0
    for actor, stage in result["nominal"].items():
        assert [row["trial_id"] for row in stage["episode_records"]] == list(range(40, 50))
        assert stage["attempts"] == stage["successes"] == 10
        assert stage["teacher_executed_moves"] + stage["student_executed_moves"] == 20
        assert stage["unverified_dispatches"] == 0
        if actor == "student":
            assert stage["teacher_queries"] == 0
    assert starts == list(range(10, 40)) + [0] + list(range(10, 40)) + list(range(40, 50)) * 3
    assert result["challenge"] is None


def test_failed_student_is_not_forced_to_primary_and_assistance_is_not_student_success():
    result, _ = evaluate(success_rule=lambda action: bool(action[0] > .5),
                         config=SimpleHandoffEvalConfig(evaluate_tests_when_unqualified=True))
    assert result["student_validation"]["successes"] == 0
    assert result["qualification"]["student_primary"] is False
    assert result["nominal"]["student"]["successes"] == 0
    assisted = result["nominal"]["handoff"]
    assert assisted["successes"] == 10 and assisted["student_executed_moves"] == 0
    assert assisted["teacher_executed_moves"] == 20
    assert result["qualification"]["controller_state"]["phase"] == Phase.STARTUP
    assert result["test_evaluation_reason"] == "explicit_unqualified_opt_in"


def test_failed_teacher_cannot_qualify_a_good_student_for_handoff():
    result, _ = evaluate(student=TestStudent(1.), teacher=Teacher(0.),
                         success_rule=lambda action: bool(action[0] > .5))
    assert result["student_validation"]["successes"] == 30
    assert result["qualification"]["teacher_baseline_ready"] is False
    assert result["qualification"]["student_primary"] is False
    assert all(not batch["submitted"] for batch in result["qualification"]["batches"])


def test_macro_cutoffs_remain_in_denominators_and_cannot_qualify():
    result, _ = evaluate(config=SimpleHandoffEvalConfig(
        max_macros=1, evaluate_tests_when_unqualified=True,
    ))
    assert result["qualification"]["student_primary"] is False
    for stage in result["nominal"].values():
        assert stage["attempts"] == stage["truncated_episodes"] == 10
        assert stage["completed_episodes"] == stage["aborted_episodes"] == 0
        assert stage["success_rate"] == 0


@pytest.mark.parametrize("defect", ["no_progress", "overflow", "changed_limit", "early_failure",
                                    "success_without_done", "nonboolean", "wrong_task", "raise"])
def test_invalid_native_results_are_unverified_aborts_not_executed_success(defect):
    result, _ = evaluate(defect=defect, config=SimpleHandoffEvalConfig(
        evaluate_tests_when_unqualified=True,
    ))
    assert result["qualification"]["student_primary"] is False
    for stage in result["nominal"].values():
        assert stage["attempts"] == stage["aborted_episodes"] == 10
        assert stage["unverified_dispatches"] == 10
        assert stage["teacher_executed_moves"] == stage["student_executed_moves"] == 0
        assert stage["successes"] == stage["completed_episodes"] == 0
        assert all(row["error"] for row in stage["episode_records"])


@pytest.mark.parametrize("failure", ["teacher", "student", "cutoff"])
def test_failed_qualification_preserves_all_final_starts_and_challenge(failure):
    starts = []
    config = SimpleHandoffEvalConfig(max_macros=1 if failure == "cutoff" else 220)

    def forbidden_challenge():
        pytest.fail("Unqualified checkpoint must not consume challenge test starts")

    result = evaluate_simple_handoff(
        lambda: TestEnv(starts, success_rule=lambda action: bool(action[0] > .5)),
        TestStudent(0. if failure == "student" else 1.),
        Teacher(0. if failure == "teacher" else 1.),
        checkpoint_sha256=CHECKPOINT, task_id=TASK, config=config,
        challenge_factory=forbidden_challenge,
        challenge_description="Predeclared challenge must remain untouched",
    )
    assert result["qualification"]["student_primary"] is False
    assert result["test_evaluation_performed"] is False
    assert result["test_evaluation_reason"] == "qualification_failed_test_starts_preserved"
    assert result["nominal"] is result["challenge"] is None
    assert starts == list(range(10, 40)) + [0] + list(range(10, 40))
    assert set(starts).isdisjoint(config.test_trials)


def test_predeclared_challenge_uses_matched_starts_without_changing_qualification():
    nominal_starts, challenge_starts = [], []
    result = evaluate_simple_handoff(
        lambda: TestEnv(nominal_starts), TestStudent(), Teacher(),
        checkpoint_sha256=CHECKPOINT, task_id=TASK,
        challenge_factory=lambda: TestEnv(challenge_starts, challenge=True),
        challenge_description="Synthetic test-only high-risk observation after first action",
    )
    assert challenge_starts == list(range(40, 50)) * 3
    handoff = result["challenge"]["handoff"]
    assert handoff["teacher_executed_moves"] > 0 and handoff["student_executed_moves"] > 0
    assert handoff["controller_dispatch_metrics"]["intervention_episodes"] > 0
    assert result["qualification"]["controller_state"]["metrics"]["episodes"] == 1
    assert result["qualification"]["controller_state"]["phase"] == Phase.PRIMARY


def test_mutating_student_invalidates_evidence_and_restores_training_mode_and_rng():
    student = TestStudent(mutate=True)
    state = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="Student changed"):
        evaluate(student=student)
    assert student.training and torch.equal(torch.get_rng_state(), state)


def test_existing_hybrid_student_api_is_supported_without_training_or_sampling():
    student = Student(7, 7, kind="samples", components=1, hidden=8,
                      gripper_mode="categorical", mean_initialization="zero")
    before = {name: value.clone() for name, value in student.state_dict().items()}
    result, _ = evaluate(student=student)
    assert result["qualification"]["student_primary"]
    assert all(torch.equal(value, before[name]) for name, value in student.state_dict().items())


@pytest.mark.parametrize("change", [dict(test_trials=(10,)), dict(startup_trials=(40,)),
                                    dict(validation_trials=tuple(range(10, 29))),
                                    dict(validation_batch_size=5), dict(seed=True)])
def test_invalid_or_overlapping_evidence_plan_rejected_before_execution(change):
    with pytest.raises(ValueError):
        replace(SimpleHandoffEvalConfig(), **change)


def test_checkpoint_and_challenge_declarations_are_required_before_environment_creation():
    def forbidden():
        pytest.fail("Invalid protocol must not create a simulator")

    with pytest.raises(ValueError, match="checkpoint SHA256"):
        evaluate_simple_handoff(forbidden, TestStudent(), Teacher(),
                                checkpoint_sha256="latest", task_id=TASK)
    with pytest.raises(ValueError, match="challenge"):
        evaluate_simple_handoff(forbidden, TestStudent(), Teacher(),
                                checkpoint_sha256=CHECKPOINT, task_id=TASK,
                                challenge_factory=forbidden)
