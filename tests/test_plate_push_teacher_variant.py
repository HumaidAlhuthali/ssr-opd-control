"""Regressions for the isolated plate candidate; no native or heldout execution.

These source-bound checks intentionally skip when the local diagnostic bundles
are absent. They do not substitute for the separate native teacher pilot.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ssr_opd.types import Observation

ROOT = Path(__file__).parents[1]
BASE = ROOT / "runs/tonight-20261130"


def load_teacher_source(directory, module_name):
    path = directory / "src/ssr_opd/simple_libero.py"
    if not path.exists():
        pytest.skip("Isolated native teacher candidate bundle is not present")
    spec = importlib.util.spec_from_file_location(f"ssr_opd.{module_name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def candidate():
    return load_teacher_source(BASE / "simple-plate-source-v1", "_plate_candidate_tests")


@pytest.fixture(scope="module")
def original():
    return load_teacher_source(BASE / "simple-continuation-source-v4", "_plate_parent_tests")


def observation(module, task="plate_push", **changes):
    state = dict(eef_position=[.70, -.15, .20], eef_rpy=[np.pi, 0., 0.],
                 object_position=[.712, -.028, -.010], goal_position=[.610, .210, -.017],
                 initial_object_z=-.010, gripper_width_cm=.1, gripper_command=-1.,
                 grasped=False, object_quaternion=[1., 0., 0., 0.])
    state.update(changes)
    context = dict(task=task, task_id=task, privileged_state=state,
                   native_steps=0, native_step_limit=300)
    return Observation(module.encode_features(context), context)


def test_candidate_explicitly_versions_geometry_and_preserves_task_contract(candidate, original):
    manifest = candidate.SimpleTeacher().manifest
    assert manifest["controller_variant"] == "smooth-approach-carry-v3-push-clearance-v1"
    assert manifest["push"] == dict(yaw_target_radians=np.pi / 2, behind_distance_m=.05,
                                     contact_height_offset_m=.003)
    assert candidate.FEATURE_SCHEMA == original.FEATURE_SCHEMA
    assert candidate.FEATURE_FIELDS == original.FEATURE_FIELDS
    assert candidate.TASKS == original.TASKS
    assert candidate.TASKS["plate_push"]["native_task"] is True
    preparation = json.loads((BASE / "simple-plate-source-v1/preparation.json").read_text())
    assert preparation["changed_files"] == ["src/ssr_opd/simple_libero.py"]


def test_closed_push_approach_uses_five_centimeter_offset(candidate):
    obs = observation(candidate)
    action = candidate.SimpleTeacher().act(obs)
    state = obs.context["privileged_state"]
    obj, goal, eef = (np.asarray(state[name]) for name in
                      ("object_position", "goal_position", "eef_position"))
    direction = goal[:2] - obj[:2]
    direction /= np.linalg.norm(direction)
    target = eef[:2] + action[:2] * .2
    np.testing.assert_allclose(target, obj[:2] - direction * .050, atol=1e-8)
    assert action[-1] == -1 and action[2] == 0
    assert action[5] == .25  # Bounded first step toward the 90-degree wrist target.


@pytest.mark.parametrize("yaw", [1.4, np.pi / 2, 1.8, -3.13])
def test_push_yaw_feedback_uses_shortest_bounded_rotation(candidate, yaw):
    obs = observation(candidate, eef_rpy=[np.pi, 0., yaw])
    action = candidate.SimpleTeacher().act(obs)
    expected = np.clip(np.arctan2(np.sin(np.pi / 2 - yaw),
                                  np.cos(np.pi / 2 - yaw)) / np.pi, -.25, .25)
    assert float(action[5]) == pytest.approx(expected, abs=1e-8)
    assert np.isfinite(action).all()


@pytest.mark.parametrize("task", ["butter", "cream_cheese", "reach_cream_cheese"])
@pytest.mark.parametrize("changes", [
    {},
    dict(eef_position=[.6, 0., .013], object_position=[.6, 0., .009],
         gripper_width_cm=8., gripper_command=1., initial_object_z=.009),
    dict(eef_position=[.6, 0., .17], object_position=[.6, 0., .166],
         initial_object_z=.009, grasped=True, gripper_width_cm=4.2),
    dict(eef_rpy=[-2.8, .07, -3.13]),
])
def test_non_push_teacher_outputs_are_bitwise_unchanged(candidate, original, task, changes):
    new = candidate.SimpleTeacher().distribution(observation(candidate, task, **changes))
    old = original.SimpleTeacher().distribution(observation(original, task, **changes))
    for first, second in zip(new, old, strict=True):
        np.testing.assert_array_equal(first, second)
