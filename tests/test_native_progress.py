from types import SimpleNamespace

import numpy as np
import pytest

from ssr_opd.native_progress import NativeProgress
from ssr_opd.pear import PearLibero


def test_native_lift_requires_sustained_contact_and_first_close_is_preserved():
    positions = np.array([[0., 0., 0.], [.2, 0., 0.]])
    grasp = [False]
    env = SimpleNamespace(obj_of_interest=["box", "basket_1"], objects_dict={"box": object()},
        obj_body_id={"box": 0, "basket_1": 1}, sim=SimpleNamespace(
            data=SimpleNamespace(body_xpos=positions)), robots=[SimpleNamespace(gripper=object())],
        _check_grasp=lambda *_: grasp[0])
    obs = {"robot0_eef_pos": np.array([.01, 0, .03])}
    metrics = NativeProgress(env, "task_object", obs)
    positions[0, 2] = .04
    for _ in range(6):
        metrics.record(obs)
    assert not metrics.summary()["sustained_lift_achieved"]  # Knocked, not grasped.
    grasp[0] = True
    for _ in range(4):
        metrics.record(obs)
    assert not metrics.summary()["sustained_lift_achieved"]
    metrics.record(obs)
    metrics.close_boundary({"gripper": {"width": -1}}, 0, 6)
    metrics.close_boundary({"gripper": {"width": -1}}, 6, 11)
    result = metrics.summary()
    assert result["sustained_lift_achieved"]
    assert result["longest_lifted_grasp_steps"] == 5
    assert result["first_close"]["before_native_step"] == 0
    assert result["first_close"]["before_xy_gap_cm"] == pytest.approx(1)


def test_evaluation_side_channel_never_enters_observation():
    env = object.__new__(PearLibero)
    env.image_side = 4
    env.teacher_context_mode = "one_transition"
    env.action_contract = "upstream"
    env._robot_episode_id, env._robot_observation_id = "test", 0
    env._pending_transition = None
    env._execution_history = SimpleNamespace(snapshot=lambda: [])
    result = dict(images=None, state={"arm":dict.fromkeys(
        ("x", "y", "z", "roll", "pitch", "yaw"), 0), "gripper":{"width":8}},
        instruction="pick", native_steps=0, native_step_limit=280, gripper_command=1,
        evaluation_metrics={"secret_object_pose": [1, 2, 3]})
    observation = env._observe(result)
    assert env.evaluation_metrics == result["evaluation_metrics"]
    assert "evaluation_metrics" not in observation.context
    assert "secret_object_pose" not in repr(observation.context)
