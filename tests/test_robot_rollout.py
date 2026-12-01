import numpy as np
import pytest
import torch

from ssr_opd.config import Config
from ssr_opd.handoff import HandoffConfig, HandoffController
from ssr_opd.pear import encode_action
from ssr_opd.policy import Student
from ssr_opd.types import Observation


def test_robot_trace_distinguishes_proposal_from_executed_command_and_keeps_teacher_metadata(
    tmp_path, monkeypatch
):
    from ssr_opd import robot_rollout

    manifest = {"id": "pear", "metadata": {"quantization": "nf4", "reasoning_effort": "low"}}
    proposed = np.full(7, 3.0, dtype=np.float32)
    teacher_options = []

    class Teacher:
        def __init__(self, *args, **kwargs):
            self.manifest = None
            teacher_options.append(kwargs)

        def healthcheck(self):
            self.manifest = manifest

        def act(self, observation):
            return proposed.copy()

        def label(self, observation):
            raise AssertionError("Control-only rollout must request one action")

        def close(self):
            pass

    class Environment:
        def __init__(self, *args, **kwargs):
            pass

        def reset(self, trial):
            return Observation(np.zeros(7), {"instruction": "lift bowl", "state": {}})

        def step(self, action):
            np.testing.assert_array_equal(action, proposed)
            return self.reset(0), True, True

        def close(self):
            pass

    monkeypatch.setattr(robot_rollout, "PearTeacher", Teacher)
    monkeypatch.setattr(robot_rollout, "PearLibero", Environment)
    config = Config(
        environment="pear_libero",
        pear_root="unused",
        simulator_python="unused",
        max_steps=1,
        teacher_reasoning_effort="medium",
        teacher_control_contract=True,
        handoff=HandoffConfig(min_validation_episodes=1),
    )
    student = Student(7, 7, "samples")
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "config": config.to_dict(),
            "model_spec": student.spec,
            "model": student.state_dict(),
            "handoff": None,
            "replay": [],
            "total_labels": 1,
        },
        checkpoint,
    )
    result = robot_rollout.record_robot_rollout(checkpoint, tmp_path / "video", actor="teacher")
    assert result["teacher_manifest"] == manifest
    assert teacher_options[0]["reasoning_effort"] == "medium"
    assert teacher_options[0]["control_contract"] is True
    assert result["steps"][0]["proposed_action_normalized"] == proposed.tolist()
    assert result["steps"][0]["executed_command"] == encode_action(proposed)
    assert result["steps"][0]["executed_command"]["arm"]["x"] == 20
    assert result["completed"] and not result["truncated"]
    assert result["teacher_queries"] == 1


@pytest.fixture
def robot_recording(tmp_path, monkeypatch):
    from ssr_opd import robot_rollout

    environments, teachers = [], []

    class Environment:
        feature_dim = 7

        def __init__(self, *args, **kwargs):
            self.actions, self.closed = [], False
            environments.append(self)

        def reset(self, trial):
            return Observation(np.zeros(7), dict(
                instruction="lift bowl", state={"step": len(self.actions)},
                native_steps=len(self.actions), native_step_limit=220,
            ))

        def step(self, action):
            self.actions.append(np.asarray(action).copy())
            return self.reset(0), False, False

        def close(self):
            self.closed = True

    class Teacher:
        calls = 0

        def __init__(self, *args, **kwargs):
            teachers.append(self)

        def healthcheck(self):
            pass

        def act(self, observation):
            self.calls += 1
            return np.full(7, .25)

        def label(self, observation):
            pytest.fail("Recording must use the teacher's single-action API")

        def close(self):
            pass

    monkeypatch.setattr(robot_rollout, "PearLibero", Environment)
    monkeypatch.setattr(robot_rollout, "PearTeacher", Teacher)
    monkeypatch.setattr(Student, "act", lambda *args, **kwargs: (np.zeros(7), .1))
    config = Config(
        environment="pear_libero", max_steps=1, pear_root="unused", simulator_python="unused",
        handoff=HandoffConfig(min_validation_episodes=1),
    )
    student = Student(7, 7, "samples")
    controller = HandoffController(config.handoff, 1.)
    controller.activate_policy(1)
    state = dict(
        config=config.to_dict(), model_spec=student.spec, model=student.state_dict(),
        handoff=controller.state_dict(), replay=[{"features": torch.zeros(7)}], total_labels=1,
        iteration=1,
    )
    checkpoint = tmp_path / "checkpoint.pt"

    def record(actor="handoff"):
        torch.save(state, checkpoint)
        return robot_rollout.record_robot_rollout(checkpoint, tmp_path / "video", actor=actor)

    return record, state, environments, teachers, Teacher


def test_robot_handoff_recording_uses_accepted_runtime_and_closes_censored_episode(robot_recording):
    record, _, environments, teachers, _ = robot_recording
    result = record()
    assert teachers[0].calls == 1
    assert len(environments[0].actions) == 1 and environments[0].closed
    np.testing.assert_array_equal(environments[0].actions[0], [.25] * 7)
    assert result["teacher_queries"] == result["hold_decisions"] == 1
    assert result["handoff"]["metrics"]["teacher_actions"] == 1
    assert result["handoff"]["active_episode"] is None
    assert result["handoff"]["failures"] == 0  # A macro cap is not a task failure.
    assert result["truncated"] and not result["completed"] and not result["aborted"]
    assert result["termination_reason"] == "macro_step_limit"
    assert result["steps"][0]["executed"]


def test_robot_handoff_recording_rejects_late_teacher_without_advancing_physics(
    robot_recording, monkeypatch,
):
    from ssr_opd import robot_rollout
    from ssr_opd.handoff_runtime import resolve_robot_handoff

    record, _, environments, _, teacher_type = robot_recording
    now = [10.]

    def late(self, observation):
        now[0] += 5.
        return np.ones(7)

    monkeypatch.setattr(teacher_type, "act", late)
    monkeypatch.setattr(robot_rollout, "resolve_robot_handoff", lambda *args, **kwargs:
                        resolve_robot_handoff(*args, **kwargs, clock=lambda: now[0]))
    result = record()
    assert environments[0].actions == [] and environments[0].closed
    assert result["aborted"] and not result["completed"] and not result["truncated"]
    assert result["termination_reason"] == "handoff_hold"
    assert result["teacher_queries"] == 1 and result["hold_decisions"] == 2
    step = result["steps"][0]
    assert step["reason"] == "teacher_timeout" and step["actor"] == "hold"
    assert not step["executed"] and step["executed_command"] is None
    assert step["proposed_action_normalized"] is None
    assert result["handoff"]["active_episode"] is None
    assert result["handoff"]["failures"] == 0


def test_student_recording_does_not_require_handoff_or_replay(robot_recording):
    record, state, environments, teachers, _ = robot_recording
    state["handoff"], state["replay"] = None, []
    result = record("student")
    assert result["truncated"] and not result["completed"]
    assert result["handoff"] is None and result["teacher_queries"] == 0
    assert not teachers and len(environments[0].actions) == 1


def test_recording_activates_unqualified_controller_only_from_checkpoint_iteration(robot_recording):
    record, state, _, teachers, _ = robot_recording
    config = Config(**state["config"])
    state["handoff"] = HandoffController(config.handoff, 1.).state_dict()
    state["iteration"] = 3
    result = record()
    assert teachers[0].calls == 1
    assert result["handoff"]["last_version"] == 3
    assert result["handoff"]["validations"] == 0
    assert result["handoff"]["phase"] == "teacher_startup"


def test_recording_rejects_unactivated_controller_without_policy_iteration(robot_recording):
    record, state, environments, teachers, _ = robot_recording
    config = Config(**state["config"])
    state["handoff"] = HandoffController(config.handoff, 1.).state_dict()
    del state["iteration"]
    with pytest.raises(ValueError, match="requires its policy iteration"):
        record()
    assert not environments and not teachers


def test_recording_rejects_handoff_evidence_from_another_checkpoint(robot_recording):
    record, state, environments, teachers, _ = robot_recording
    assert state["handoff"]["last_version"] == 1
    state["iteration"] = 2
    with pytest.raises(ValueError, match="another policy iteration"):
        record()
    assert not environments and not teachers


def test_recording_rejects_changed_encoder_contract_before_loading_live_models(
    robot_recording,
):
    from ssr_opd.vlm import encoder_preprocessing_manifest

    record, state, environments, teachers, _ = robot_recording
    state["config"]["student_encoder"] = "smolvlm"
    student = Student(10, 7, "samples")
    state["model_spec"], state["model"] = student.spec, student.state_dict()
    state["encoder_manifest"] = encoder_preprocessing_manifest(
        state["config"]["vlm_model"], "wrong-revision", 3,
    )
    with pytest.raises(ValueError, match="manifest disagrees.*revision"):
        record("student")
    assert not environments and not teachers


def test_recording_rejects_wrong_live_feature_dimensions_before_reset(robot_recording):
    record, state, environments, _, _ = robot_recording
    student = Student(8, 7, "samples")
    state["model_spec"], state["model"] = student.spec, student.state_dict()
    with pytest.raises(ValueError, match="Live observation dimensions"):
        record("student")
    assert environments[0].closed and not environments[0].actions
