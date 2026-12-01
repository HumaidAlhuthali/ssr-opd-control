import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
from PIL import Image

SPEC = importlib.util.spec_from_file_location(
    "action_clipping_diagnostic", Path(__file__).parents[1] / "scripts/diagnose_action_clipping.py"
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def macro(z=0):
    return {"arm": dict(x=0., y=0., z=z, roll=0., pitch=0., yaw=0.),
            "gripper": {"width": 0.}}


def action_archive():
    actions = [{"requested_macro": macro(), "executed_macro": macro(),
                "clipped_component_indices": [], "action_executed": True,
                "execution_status": "confirmed"} for _ in range(5)]
    actions[2].update(requested_macro=macro(-24.5), executed_macro=macro(-20),
                      clipped_component_indices=[2])
    return actions


def observation(z=0, roll=0, step=0):
    state = macro(z)
    state["arm"]["roll"] = roll
    return {"state": state, "gripper_command": 1., "native_steps": step,
            "native_step_limit": 220, "instruction": "test", "outcome": "reached",
            "success": False, "done": False, "executed": 1,
            "images": [Image.new("RGB", (2, 2), "red"), Image.new("RGB", (2, 2), "blue")]}


def physics(x=0):
    return {"qpos": [x], "qvel": [0.], "objects_of_interest": ["bowl"],
            "objects": {"bowl": {"position_m": [x, 0., 0.],
                                  "quaternion_wxyz": [1., 0., 0., 0.]}}}


def test_intervention_changes_exactly_one_coordinate_without_mutating_archive():
    actions = action_archive()
    original = copy.deepcopy(actions)
    plans = probe.make_plans(actions)
    differences = [(i, j) for i in range(5)
                   for j, (a, b) in enumerate(zip(probe.macro_vector(plans["baseline"][i]),
                                                  probe.macro_vector(plans["requested_descent"][i]),
                                                  strict=True)) if a != b]
    assert differences == [(2, 2)]
    assert actions == original
    assert plans["requested_descent"][2]["arm"]["z"] == -24.5


@pytest.mark.parametrize("mutation", ["unconfirmed", "extra_clip", "different_descent", "nan"])
def test_invalid_archived_plan_rejected(mutation):
    actions = action_archive()
    if mutation == "unconfirmed":
        actions[0]["execution_status"] = "pending"
    elif mutation == "extra_clip":
        actions[0]["clipped_component_indices"] = [1]
    elif mutation == "different_descent":
        actions[2]["requested_macro"]["arm"]["z"] = -25
    else:
        actions[1]["executed_macro"]["arm"]["x"] = math.nan
    with pytest.raises(ValueError):
        probe.make_plans(actions)


def test_pose_tolerances_handle_angle_wrap_and_fail_large_position_error():
    reference = observation(roll=-3.14)
    actual = observation(z=.1, roll=3.14)
    assert probe.state_difference(actual, reference)["passed"]
    actual["state"]["arm"]["z"] = .2
    assert not probe.state_difference(actual, reference)["passed"]
    actual = observation(roll=-3.14)
    actual["gripper_command"] = -1
    assert not probe.state_difference(actual, reference)["passed"]


def test_identical_physics_reset_and_quaternion_sign_are_accepted():
    left, right = physics(), physics()
    right["objects"]["bowl"]["quaternion_wxyz"] = [-1., 0., 0., 0.]
    assert probe.reset_difference(left, right)["passed"]
    right["objects"]["bowl"]["position_m"][0] = 1e-5
    assert not probe.reset_difference(left, right)["passed"]


@pytest.mark.parametrize("failure", [None, "baseline", "reset"])
def test_pair_budget_raw_camera_archive_and_fail_closed_gates(tmp_path, monkeypatch, failure):
    instances = []

    class FakeSimulation:
        def __init__(self, suite, task, trial, video):
            assert (suite, task, trial) == ("libero_spatial", 0, 0)
            self.index = len(instances)
            self.actions = []
            self.closed = False
            instances.append(self)

        def result(self):
            return observation(step=len(self.actions))

        def step(self, action):
            self.actions.append(action)
            result = self.result()
            if failure == "baseline" and self.index == 0:
                result["state"]["arm"]["x"] = .2
            return result

        def close(self):
            self.closed = True

    monkeypatch.setattr(probe, "physics_snapshot", lambda sim: physics(
        .1 if failure == "reset" and sim.index == 1 else 0))
    prepared = {"configuration": {"suite": "libero_spatial", "task_id": 0},
                "plans": probe.make_plans(action_archive()),
                "archived_states": [observation(step=i) for i in range(6)],
                "kind": "test", "limitations": []}
    report = probe.run_pair(prepared, tmp_path, FakeSimulation)
    assert all(sim.closed for sim in instances)
    assert report["teacher_queries"] == report["student_updates"] == 0
    assert len(instances) <= 2 and sum(len(sim.actions) for sim in instances) <= 10
    if failure is None:
        assert report["comparison_valid"]
        assert [len(sim.actions) for sim in instances] == [5, 5]
        assert instances[0].actions[2]["arm"]["z"] == -20
        assert instances[1].actions[2]["arm"]["z"] == -24.5
        assert len(list(tmp_path.glob("*/state-*/*.png"))) == 24
    elif failure == "baseline":
        assert not report["comparison_valid"]
        assert len(instances) == 1
        assert len(instances[0].actions) == 1
    else:
        assert not report["comparison_valid"]
        assert [len(sim.actions) for sim in instances] == [5, 0]
    public = json.loads((tmp_path / "report.json").read_text())
    assert "qpos" not in json.dumps(public) and "position_m" not in json.dumps(public)
    privileged = json.loads((tmp_path / "diagnostic-only/physics.json").read_text())
    assert privileged["branches"]["baseline"][0]["objects"]["bowl"]["position_m"] == [0., 0., 0.]


def test_archived_image_checksum_is_verified(tmp_path):
    value = observation()
    path = tmp_path / "camera.png"
    value["images"][0].save(path)
    value["images"] = [{"path": path.name, "sha256": probe.digest(path)}] * 2
    probe.write(tmp_path / "obs.json", value)
    assert probe.checked_observation(tmp_path, tmp_path / "obs.json")["images"] == value["images"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        probe.checked_observation(tmp_path, tmp_path / "obs.json")
