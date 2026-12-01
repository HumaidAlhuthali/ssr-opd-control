"""Synthetic qualification/drill tests; no native episodes or policy training."""

import copy

import numpy as np
import pytest
import torch

from ssr_opd.pear import encode_action
from ssr_opd.simple_handoff_demo import qualified_controller, run_injected_risk_demo
from ssr_opd.simple_handoff_eval import evaluate_simple_handoff
from ssr_opd.types import Observation

TASK = "unit-test-task"
CHECKPOINT = "d" * 64


class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.1))

    def act(self, features, deterministic=False):
        assert deterministic
        return np.full(7, self.weight.detach().item()), .1


class Teacher:
    def act(self, observation):
        return np.full(7, .2)


class Environment:
    backend = "unit_test"
    feature_dim = action_dim = 7

    def __init__(self, length=2, defect=None):
        self.length, self.defect = length, defect
        self.closed = False
        self.trials, self.actions = [], []

    def observation(self, **extra):
        return Observation(np.zeros(7), dict(task_id=TASK, native_steps=self.native,
                                             native_step_limit=20, **extra))

    def reset(self, trial):
        self.trials.append(trial)
        self.native = 0
        return self.observation()

    def step_with_actor(self, action, *, actor):
        assert self.native < self.length, "No commands after task termination"
        macro = self.native
        self.actions.append((actor, action.copy()))
        self.native += 1
        observation = self.observation(executed_actor=actor, executed_command=encode_action(action))
        if self.defect == "failed_return" and macro == 5:
            observation.context["executed_actor"] = "teacher"
        if self.defect == "failed_takeover" and macro == 2:
            raise RuntimeError("Teacher command RPC failed")
        if self.defect == "counter" and macro == 2:
            observation.context["native_steps"] = 1
        done = self.native == self.length
        return observation, done, done

    def close(self):
        self.closed = True


@pytest.fixture
def qualified():
    student, teacher = Student(), Teacher()
    report = evaluate_simple_handoff(Environment, student, teacher,
                                     checkpoint_sha256=CHECKPOINT, task_id=TASK)
    assert report["qualification"]["student_primary"]
    return student, teacher, report


def run(qualified, env, **options):
    student, teacher, report = qualified
    return run_injected_risk_demo(lambda: env, student, teacher, report,
                                  checkpoint_sha256=CHECKPOINT, task_id=TASK, **options)


def test_real_controller_takeover_and_return_without_modified_actions_or_thresholds(qualified):
    student, _, report = qualified
    before = copy.deepcopy(report)
    torch_rng = torch.get_rng_state().clone()
    env = Environment(length=8)
    result = run(qualified, env)
    assert env.closed and env.trials == [0]
    assert result["exercise_status"] == "takeover_and_return_observed"
    assert result["native_robotics_evidence"] is False
    assert result["teacher_executed_moves"] == 3
    assert result["teacher_actions_during_injected_intervention"] == 3
    assert result["student_executed_moves"] == 5 and result["resumed_student"]
    assert [row["actor"] for row in result["step_records"]] == [
        "student", "student", "teacher", "teacher", "teacher", "student", "student", "student",
    ]
    assert [row["macro"] for row in result["step_records"] if row["injected_risk"]] == [2]
    assert all(row["measured_unfamiliar"] is False for row in result["step_records"])
    assert all(row["measured_uncertainty"] == .1 for row in result["step_records"])
    assert result["initial_controller_state"]["config"] == report["config"]["handoff"]
    assert result["thresholds_changed"] is False
    assert report == before and student.training
    assert torch.equal(torch.get_rng_state(), torch_rng)
    for row, (actor, action) in zip(result["step_records"], env.actions, strict=True):
        assert row["actor"] == actor
        np.testing.assert_array_equal(row["action"], action)


def test_early_terminal_episode_reports_not_exercised_and_never_advances_again(qualified):
    env = Environment(length=2)
    result = run(qualified, env)
    assert result["success"] and result["completed"] and len(env.actions) == 2
    assert result["exercise_status"] == "not_exercised"
    assert result["not_exercised_reason"] == "episode_ended_before_injected_macro"
    assert result["injection_reached"] is False and result["teacher_queries"] == 0
    assert result["resumed_student"] is False


def test_terminal_teacher_action_is_not_falsely_reported_as_student_return(qualified):
    result = run(qualified, Environment(length=3))
    assert result["success"] and result["injection_triggered_takeover"]
    assert result["exercise_status"] == "intervention_without_student_return"
    assert result["resumed_student"] is False


def test_failed_execution_acknowledgment_does_not_count_as_a_return(qualified):
    result = run(qualified, Environment(length=8, defect="failed_return"))
    assert result["aborted"] and not result["success"]
    assert result["unverified_dispatches"] == 1 and not result["resumed_student"]
    assert result["controller_dispatch_metrics"]["intervention_returns"] == 1
    assert result["exercise_status"] == "intervention_without_student_return"


@pytest.mark.parametrize("defect", ["failed_takeover", "counter"])
def test_failed_takeover_is_not_a_verified_teacher_intervention(qualified, defect):
    result = run(qualified, Environment(length=8, defect=defect))
    assert result["aborted"] and result["unverified_dispatches"] == 1
    assert result["teacher_executed_moves"] == 0
    assert result["injection_triggered_takeover"] is False
    assert result["exercise_status"] == "not_exercised"


def test_macro_cap_is_incomplete_and_does_not_manufacture_a_success(qualified):
    result = run(qualified, Environment(length=8), max_macros=6)
    assert result["truncated"] and not result["completed"] and not result["success"]
    assert result["resumed_student"]  # observed control return, explicitly not task success


@pytest.mark.parametrize("change", ["checkpoint", "student", "task", "unqualified", "assisted",
                                    "teacher_incomplete", "overlap", "manufactured_primary"])
def test_invalid_qualification_fails_before_environment_creation(qualified, change):
    student, teacher, report = qualified
    report = copy.deepcopy(report)
    if change == "checkpoint":
        report["checkpoint_sha256"] = "a" * 64
    elif change == "student":
        with torch.no_grad():
            student.weight.add_(1)
    elif change == "task":
        report["task_id"] = "different-task"
    elif change == "unqualified":
        report["qualification"]["student_primary"] = False
    elif change == "assisted":
        report["student_validation"]["teacher_queries"] = 1
    elif change == "teacher_incomplete":
        report["teacher_validation"]["episode_records"][0]["completed"] = False
    elif change == "overlap":
        report["qualification"]["batches"][1]["trial_ids"] = list(range(10, 20))
    else:
        stage = report["student_validation"]
        for row in stage["episode_records"]:
            row["success"] = False
        stage.update(successes=0, success_rate=0.)

    def forbidden():
        pytest.fail("Unqualified or mismatched evidence cannot start a simulator")

    with pytest.raises(ValueError):
        run_injected_risk_demo(forbidden, student, teacher, report,
                               checkpoint_sha256=CHECKPOINT, task_id=TASK)


def test_original_qualified_controller_is_cloned_without_requalification_mutation(qualified):
    student, _, report = qualified
    before = copy.deepcopy(report)
    controller = qualified_controller(report, student, checkpoint_sha256=CHECKPOINT, task_id=TASK)
    controller.observe_episode(False)
    assert report == before and controller.failures == 1


def test_cleanup_failure_still_restores_student_mode_and_rng(qualified):
    class BrokenCleanup(Environment):
        def close(self):
            torch.rand(1)
            raise RuntimeError("cleanup failed")

    student, _, _ = qualified
    before = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="cleanup failed"):
        run(qualified, BrokenCleanup())
    assert student.training and torch.equal(torch.get_rng_state(), before)
