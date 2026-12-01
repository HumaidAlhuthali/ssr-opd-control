"""Source-bound regressions for the isolated smooth plate teacher candidate."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ssr_opd.types import Observation

BASE = Path(__file__).parents[1] / "runs/tonight-20261130"


def load_variant(name):
    path = BASE / name / "src/ssr_opd/simple_libero.py"
    if not path.exists():
        pytest.skip("Isolated plate teacher bundles are not present")
    spec = importlib.util.spec_from_file_location("ssr_opd._smooth_plate_test_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def teacher_source():
    return load_variant("simple-plate-source-v2")


def observation(module, position, task="plate_push"):
    context = dict(task=task, task_id=task, privileged_state=dict(
        eef_position=position, eef_rpy=[np.pi, 0., np.pi / 2],
        object_position=[.6, 0., 0.], goal_position=[.6, .3, 0.],
        initial_object_z=0., gripper_width_cm=.1, gripper_command=-1.,
        grasped=False, object_quaternion=[1., 0., 0., 0.],
    ))
    return Observation(module.encode_features(context), context)


def test_setup_height_has_no_jump_at_former_twelve_millimeter_alignment_gate(teacher_source):
    teacher = teacher_source.SimpleTeacher()
    targets = []
    for lateral in (.0119, .012, .0121):
        position = np.array([.6 + lateral, -.05, .06])
        action = teacher.act(observation(teacher_source, position.tolist()))
        targets.append(position + action[:3] * .2)
        assert action[-1] == -1
    assert targets[-1][2] - targets[0][2] == pytest.approx(.0008, abs=1e-8)
    np.testing.assert_allclose(targets[1], (targets[0] + targets[-1]) / 2, atol=1e-8)


def test_push_onset_blends_continuously_with_measured_height(teacher_source):
    teacher = teacher_source.SimpleTeacher()
    actions = []
    for height in (.0149, .015, .0151):
        actions.append(teacher.act(observation(teacher_source, [.6, -.05, height])))
    # At low_z+.012 the push blend is zero; 0.1mm lower introduces 1% of
    # the 15cm push, not a sudden full command.
    assert actions[0][1] * .2 == pytest.approx(.0015, abs=1e-8)
    assert actions[1][1] == pytest.approx(0, abs=1e-8)
    assert actions[2][1] == pytest.approx(0, abs=1e-8)
    assert all(action[-1] == -1 for action in actions)


def test_natural_rear_contact_does_not_trigger_clearance_or_retreat(teacher_source):
    teacher = teacher_source.SimpleTeacher()
    position = np.array([.6, -.035, .008])
    action = teacher.act(observation(teacher_source, position.tolist()))
    target = position + action[:3] * .2
    assert target[2] == pytest.approx(.003, abs=1e-8)
    assert action[1] > 0


def test_far_misalignment_cannot_trigger_a_low_push(teacher_source):
    teacher = teacher_source.SimpleTeacher()
    position = np.array([.7, -.05, .003])
    action = teacher.act(observation(teacher_source, position.tolist()))
    assert action[0] < 0 and action[2] > 0
    assert action[1] == pytest.approx(0, abs=1e-8)


@pytest.mark.parametrize("task", ["butter", "cream_cheese", "reach_cream_cheese"])
def test_other_task_outputs_remain_bitwise_unchanged(teacher_source, task):
    parent = load_variant("simple-plate-source-v1")
    for position in ([.6, -.05, .2], [.6, 0., .004], [.6, .3, .16]):
        old = parent.SimpleTeacher().distribution(observation(parent, position, task))
        new = teacher_source.SimpleTeacher().distribution(
            observation(teacher_source, position, task),
        )
        for first, second in zip(old, new, strict=True):
            np.testing.assert_array_equal(first, second)
