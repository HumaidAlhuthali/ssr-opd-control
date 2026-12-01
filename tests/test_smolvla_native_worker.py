"""Verify native actions/observations without starting MuJoCo or a model."""

import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

SPEC = importlib.util.spec_from_file_location(
    "smolvla_native_worker", Path(__file__).parents[1] / "scripts/smolvla_native_worker.py"
)
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)
CAMERAS = worker.CAMERAS
NativeSimulation = worker.NativeSimulation
native_actions = worker.native_actions
raw_images = worker.raw_images
raw_state = worker.raw_state
validate_reset = worker.validate_reset


def observation(step=0):
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[0, 0] = [11, 22, 33]
    image[-1, -1] = [44, 55, 66]
    wrist = image.copy()
    wrist[0, 0] = [77, 88, 99]
    return {
        CAMERAS[0]: image, CAMERAS[1]: wrist,
        "robot0_eef_pos": np.array([0.123456789 + step * .001, -.2, .9]),
        "robot0_eef_quat": np.array([0., 0., 0., 1.]),
        "robot0_gripper_qpos": np.array([.0211234567, -.0211234567]),
        "privileged_object_pose": np.arange(9),
    }


class FakeEnvironment:
    MAX_STEP_N_BY_SUITE = {"libero_object": 280, "libero_goal": 300}
    STABILIZATION_STEP_N = 10
    STABILIZATION_ACTION = np.array([0, 0, 0, 0, 0, 0, -1])
    success_at = None

    def __init__(self, suite, task_id, trial_id):
        self.suite, self.task_id, self.trial_id = suite, task_id, trial_id
        self.scene = self
        self.actions = []
        self.closed = False

    def _open_scene(self):
        assert self.FRAME_SIZE == 256
        return observation()

    def _benchmark(self):
        return SimpleNamespace(get_task=lambda _: SimpleNamespace(language="move left"))

    def check_success(self):
        return self.success_at is not None and len(self.actions) >= self.success_at

    def step(self, action):
        self.actions.append(action.copy())
        return observation(len(self.actions)), float(self.check_success()), False, {}

    def _close_scene(self):
        self.closed = True


@pytest.mark.parametrize("values", [[], [0] * 7, [[0] * 6], [[0] * 7] * 11,
                                   [[float("nan")] * 7], [[float("inf")] * 7]])
def test_reject_malformed_native_chunk(values):
    with pytest.raises(ValueError):
        native_actions(values)


@pytest.mark.parametrize("suite,task,trial", [
    ("libero_object", 1, 10), ("libero_goal", 0, 1), ("libero_goal", 2, 0),
    ("libero_object", True, 0), ("libero_object", 1, False), ("libero_90", 0, 0),
])
def test_worker_cannot_touch_validation_or_unplanned_tasks(suite, task, trial):
    with pytest.raises(ValueError):
        validate_reset(suite, task, trial)


def test_raw_state_preserves_world_units_precision_signed_fingers_and_no_object_pose():
    obs = observation()
    result = raw_state(obs)
    assert set(result) == {"eef_pos", "eef_quat", "gripper_qpos"}
    assert result["eef_pos"] == obs["robot0_eef_pos"].tolist()
    assert result["gripper_qpos"] == [.0211234567, -.0211234567]
    assert result["eef_quat"] == [0., 0., 0., 1.]


@pytest.mark.parametrize("key,value", [
    ("robot0_eef_pos", [0, 0]), ("robot0_eef_pos", [0, 0, float("nan")]),
    ("robot0_eef_quat", [0, 0, 0, 0]), ("robot0_gripper_qpos", [.02]),
])
def test_invalid_proprioception_stops_before_inference(key, value):
    obs = observation()
    obs[key] = value
    with pytest.raises(ValueError):
        raw_state(obs)


def test_camera_orientation_order_and_dtype_are_preserved():
    obs = observation()
    images = raw_images(obs)
    assert images[0][0, 0].tolist() == [11, 22, 33]
    assert images[1][0, 0].tolist() == [77, 88, 99]
    assert images[0][-1, -1].tolist() == [44, 55, 66]
    obs[CAMERAS[0]] = obs[CAMERAS[0]].astype(float)
    with pytest.raises(ValueError):
        raw_images(obs)


def test_actual_native_commands_are_not_clipped_scaled_or_converted_to_macro():
    sim = NativeSimulation("libero_object", 1, 0, environment_factory=FakeEnvironment)
    actions = [[1.25, -.125, .75, .01, -.02, .03, 1.],
               [-.125, 0, 0, 0, 0, 0, -1.], [0, 0, 0, 0, 0, 0, 0]]
    result = sim.step(actions)
    assert np.array_equal(sim.env.actions, actions)
    assert [x["requested_native_action"] for x in result["actions_executed"]] == actions
    assert result["native_steps"] == 3  # Reset settling is outside the task budget.
    assert result["instruction"] == "move left"  # No PEAR left/right rewrite.
    assert result["task"] == dict(suite="libero_object", task_id=1, trial_id=0)
    assert result["raw_state"]["eef_pos"][0] == observation(3)["robot0_eef_pos"][0]
    sim.close()
    assert sim.env.closed


def test_stop_mid_chunk_on_native_success_and_refuse_post_terminal_commands():
    class SuccessEnvironment(FakeEnvironment):
        success_at = 2

    sim = NativeSimulation("libero_object", 1, 1, environment_factory=SuccessEnvironment)
    result = sim.step([[0, 0, 0, 0, 0, 0, -1]] * 10)
    assert result["success"] and result["done"]
    assert result["native_steps"] == len(result["actions_executed"]) == 2
    assert result["termination_reason"] == "success"
    assert len(sim.env.actions) == 2
    assert result["actions_executed"][0]["after_state"] == (
        result["actions_executed"][1]["before_state"])
    with pytest.raises(RuntimeError, match="Episode finished"):
        sim.step([[0] * 7])
    sim.close()


def test_exact_native_horizon_stops_remaining_queued_actions():
    sim = NativeSimulation("libero_object", 1, 3, environment_factory=FakeEnvironment)
    sim.native_steps = 279
    result = sim.step([[0] * 7] * 10)
    assert result["done"] and not result["success"]
    assert result["native_steps"] == 280
    assert result["termination_reason"] == "native_horizon"
    assert len(sim.env.actions) == len(result["actions_executed"]) == 1
    sim.close()


def test_archive_every_native_frame_and_bind_before_after_observations(tmp_path):
    archive = tmp_path / "observations"
    sim = NativeSimulation("libero_object", 1, 0, archive_path=archive,
                           environment_factory=FakeEnvironment)
    first = sim.result()
    result = sim.step([[0] * 7] * 2)
    assert len(list(archive.glob("*/observation.json"))) == 3
    rows = result["actions_executed"]
    assert rows[0]["before_observation_record"] == first["observation_record"]
    assert rows[0]["after_observation_record"] == rows[1]["before_observation_record"]
    assert rows[-1]["after_observation_record"] == result["observation_record"]
    events = [json.loads(x) for x in (archive / "native-events.jsonl").read_text().splitlines()]
    assert [x["kind"] for x in events] == [
        "native_action_requested", "native_action_completed",
        "native_action_requested", "native_action_completed",
    ]
    assert events[1]["requested_native_action"] == rows[0]["requested_native_action"]
    for step in range(3):
        directory = archive / f"{step:06d}"
        data = json.loads((directory / "observation.json").read_text())
        for filename, digest in data["image_sha256"].items():
            assert hashlib.sha256((directory / filename).read_bytes()).hexdigest() == digest
        assert data["native_steps"] == step
        assert data["task"] == result["task"]
        assert data["raw_state"] == raw_state(observation(step))
    image = np.array(Image.open(io.BytesIO(base64.b64decode(result["images"][0]))))
    assert np.array_equal(image, observation(2)[CAMERAS[0]])
    sim.close()


def test_invalid_initial_observation_cleans_up_scene():
    created = []

    class InvalidEnvironment(FakeEnvironment):
        def __init__(self, *args):
            super().__init__(*args)
            created.append(self)

        def _open_scene(self):
            obs = observation()
            obs["robot0_eef_quat"] = np.zeros(4)
            return obs

    with pytest.raises(ValueError, match="unit xyzw"):
        NativeSimulation("libero_object", 1, 0, environment_factory=InvalidEnvironment)
    assert len(created) == 1 and created[0].closed


def test_failed_native_action_is_archived_as_attempt_not_completed_step(tmp_path):
    class FailedEnvironment(FakeEnvironment):
        def step(self, action):
            raise RuntimeError("native controller failed")

    archive = tmp_path / "observations"
    sim = NativeSimulation("libero_object", 1, 0, archive_path=archive,
                           environment_factory=FailedEnvironment)
    with pytest.raises(RuntimeError, match="native controller failed"):
        sim.step([[0] * 7])
    events = [json.loads(x) for x in (archive / "native-events.jsonl").read_text().splitlines()]
    assert len(events) == 1 and events[0]["kind"] == "native_action_requested"
    assert sim.native_steps == 0
    assert len(list(archive.glob("*/observation.json"))) == 1
    sim.close()
