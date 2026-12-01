from copy import deepcopy

import numpy as np
import pytest

from ssr_opd.simple_libero import (
    FEATURE_FIELDS,
    FEATURE_SCHEMA,
    TASKS,
    SimpleLibero,
    SimpleTeacher,
    encode_features,
)
from ssr_opd.types import Observation


def observation(task="cream_cheese", **changes):
    state = dict(
        eef_position=[.6, 0., .2], eef_rpy=[np.pi, 0., 0.],
        object_position=[.6, 0., .009], goal_position=[.6, .3, 0.],
        initial_object_z=.009, grasped=False, object_quaternion=[0., 0., 0., 1.],
        gripper_width_cm=8., gripper_command=1.,
    )
    state.update(changes)
    context = dict(task=task, task_id=task, native_steps=0, native_step_limit=280,
                   privileged_state=state)
    return Observation(encode_features(context), context)


def test_all_tasks_share_explicit_fixed_schema_and_identity():
    for index, task in enumerate(TASKS):
        obs = observation(task)
        assert obs.features.shape == (SimpleLibero.feature_dim,) == (len(FEATURE_FIELDS),)
        np.testing.assert_array_equal(obs.features[:len(TASKS)], np.eye(len(TASKS))[index])
    assert TASKS["cream_cheese"]["native_task"]
    assert TASKS["butter"]["native_task"]
    assert TASKS["plate_push"]["native_task"]
    assert not TASKS["reach_cream_cheese"]["native_task"]
    assert SimpleLibero.feature_dim == 33
    assert FEATURE_SCHEMA == "privileged-libero-state-v2"
    assert "native_budget_fraction" not in FEATURE_FIELDS


def test_teacher_depends_on_actual_target_relative_state_without_hidden_stage():
    teacher = SimpleTeacher()
    left = observation("reach_cream_cheese", goal_position=[.5, 0., .2])
    right = observation("reach_cream_cheese", goal_position=[.7, 0., .2])
    left_before = teacher.act(left)
    assert teacher.act(right)[0] > 0 > left_before[0]
    np.testing.assert_array_equal(teacher.act(left), left_before)
    mean, std, probs = teacher.label(left)
    assert mean.shape == std.shape == (6,) and probs.shape == (3,)
    assert (std > 0).all() and np.isfinite(std).all()
    np.testing.assert_array_equal(probs, [0., 0., 1.])
    np.testing.assert_array_equal(left_before[:6], mean)


def test_grasp_transport_release_use_measured_state_and_exact_gripper_modes():
    teacher = SimpleTeacher()
    approaching = observation()
    ready = observation(eef_position=[.6, 0., .013])
    carrying = observation(eef_position=[.6, 0., .17], object_position=[.6, 0., .166],
                           grasped=True, gripper_command=-1., gripper_width_cm=4.2)
    above_basket = observation(eef_position=[.6, .3, .17], object_position=[.6, .3, .166],
                              grasped=True, gripper_command=-1., gripper_width_cm=4.2)
    assert teacher.act(approaching)[-1] == 1
    assert teacher.act(ready)[-1] == -1
    assert teacher.act(carrying)[-1] == 0
    assert teacher.act(carrying)[1] > 0
    assert teacher.act(above_basket)[-1] == 1


@pytest.mark.parametrize("field,new_value", [
    ("eef_position", [.7, 0., .2]), ("object_position", [.7, 0., .009]),
    ("goal_position", [.7, .3, 0.]), ("eef_rpy", [3., .2, 0.]),
    ("initial_object_z", .02), ("grasped", True),
    ("gripper_width_cm", 4.), ("gripper_command", -1.),
])
def test_teacher_rejects_context_state_not_exposed_to_student(field, new_value):
    obs = observation()
    obs.context["privileged_state"][field] = new_value
    with pytest.raises(ValueError, match="state and student features disagree"):
        SimpleTeacher().distribution(obs)
    obs.features = encode_features(obs.context)
    assert np.isfinite(SimpleTeacher().act(obs)).all()


def test_non_observation_metadata_cannot_change_teacher_action():
    original = observation()
    changed = deepcopy(original)
    changed.context.update(images=["not read", "not read"], success=True, instruction="irrelevant")
    np.testing.assert_array_equal(SimpleTeacher().act(original), SimpleTeacher().act(changed))


def test_orientation_feedback_recovers_small_rotational_disturbance():
    obs = observation(eef_rpy=[np.pi - .03, .06, -.04])
    mean, std, _ = SimpleTeacher().distribution(obs)
    np.testing.assert_allclose(mean[3:] * np.pi, [.03, -.06, .04], rtol=1e-6)
    assert (std[3:] * np.pi < .02).all()


def test_smooth_approach_has_no_height_jump_at_old_xy_switch():
    teacher = SimpleTeacher()
    actions = []
    for error in (.0099, .0100, .0101):
        obs = observation(eef_position=[.6 + error, 0., .059])
        action = teacher.act(obs)
        assert action[-1] == 1 and action[2] < 0
        actions.append(action)
    # A 0.2 mm planar difference changes target height by 0.6 mm, not 15.6 cm.
    assert float((actions[-1][2] - actions[0][2]) * .20) == pytest.approx(.0006, abs=1e-8)
    np.testing.assert_allclose(actions[1], (actions[0] + actions[2]) / 2, atol=1e-7)
    assert teacher.manifest["controller_variant"] == "smooth-approach-carry-v3"


def test_smooth_approach_clearance_is_bounded_and_aligns_before_closing():
    teacher = SimpleTeacher()
    for error in (0., .006, .0101, .03, .06):
        obs = observation(eef_position=[.6 + error, 0., .10])
        action = teacher.act(obs)
        target_z = .10 + action[2] * .20
        expected_z = .009 + .004 + min(.156, 3 * max(error - .006, 0))
        assert target_z == pytest.approx(expected_z, abs=1e-8)
        assert action[-1] == 1
    assert teacher.act(observation(eef_position=[.6, 0., .013]))[-1] == -1


def test_clock_changes_neither_student_features_nor_teacher_targets():
    teacher = SimpleTeacher()
    first = observation()
    later = deepcopy(first)
    later.context["native_steps"] = 100
    later.context["native_step_limit"] = 300
    later.features = encode_features(later.context)
    np.testing.assert_array_equal(first.features, later.features)
    for before, after in zip(teacher.distribution(first), teacher.distribution(later), strict=True):
        np.testing.assert_array_equal(before, after)


def test_carry_transport_is_continuous_across_previous_height_switch():
    teacher = SimpleTeacher()
    actions = []
    for height in (.1609, .1610, .1611):
        obs = observation(eef_position=[.6, 0., height],
                          object_position=[.6, 0., height - .004],
                          grasped=True, gripper_command=-1., gripper_width_cm=4.2)
        actions.append(teacher.act(obs))
    # Below/above the previous safe_height-.008 gate both request full transport.
    assert all(action[1] == .75 and action[-1] == 0 for action in actions)
    assert abs(float(actions[-1][2] - actions[0][2]) * .20) == pytest.approx(.0002, abs=1e-8)
    np.testing.assert_allclose(actions[1], (actions[0] + actions[2]) / 2, atol=1e-7)


def test_carry_blend_preserves_initial_vertical_clearance_without_hidden_stage():
    teacher = SimpleTeacher()
    actions = []
    for lift in (.02, .04, .08, .12):
        obs = observation(eef_position=[.6, 0., .013 + lift],
                          object_position=[.6, 0., .009 + lift],
                          goal_position=[.6, .12, 0.], grasped=True,
                          gripper_command=-1., gripper_width_cm=4.2)
        actions.append(teacher.act(obs))
    np.testing.assert_allclose([action[1] for action in actions], [0., 0., .3, .6], atol=1e-7)
    assert all(action[-1] == 0 and action[2] > 0 for action in actions)


@pytest.mark.parametrize("trial", [-1, 50, True, 1.5])
def test_invalid_trial_is_rejected_before_worker_request(trial):
    env = SimpleLibero.__new__(SimpleLibero)
    env._rpc = lambda *args: pytest.fail("Invalid trial must not reach physics")
    with pytest.raises(ValueError, match="trial must be an integer"):
        env.reset(trial)


def test_environment_applies_shared_macro_codec_and_stops_after_terminal():
    from ssr_opd.pear import encode_action

    env = SimpleLibero.__new__(SimpleLibero)
    env._reset = True
    raw = observation().context
    raw.update(native_steps=1, done=True, success=True)
    requests = []

    def rpc(request):
        requests.append(request)
        return raw

    env._rpc = rpc
    action = np.array([3., -.5, 0., 0., 0., 0., -1.])
    _, done, success = env.step_with_actor(action, actor="student")
    assert done and success
    assert requests == [dict(command="step", action=encode_action(action), actor="student")]
    with pytest.raises(RuntimeError, match="Reset before stepping"):
        env.step(action)
