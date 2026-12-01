"""Raw LIBERO RPC for the pretrained native-action baseline, without PEAR macros.

Run in the existing simulator interpreter. Stdout is line-delimited JSON only.
Camera rotation and state conversion belong to the separately pinned learner
adapter; this worker preserves raw simulator RGB and measured proprioception.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
HORIZONS = {"libero_object": 280, "libero_goal": 300}
TASKS = {"libero_object": {1}, "libero_goal": {0, 7, 5}}
TRAIN_TRIALS = {"libero_object": {0, 1, 3}, "libero_goal": {0}}


def validate_reset(suite, task_id, trial_id):
    if (suite not in TASKS or type(task_id) is not int or type(trial_id) is not int
            or task_id not in TASKS[suite] or trial_id not in TRAIN_TRIALS[suite]):
        raise ValueError("Use the predeclared native-baseline tasks and TRAIN starts")


def native_actions(values):
    """Do not clip or reinterpret native OSC commands as centimeter macros."""
    actions = np.asarray(values, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 7 or not 1 <= len(actions) <= 10:
        raise ValueError("Expected one to ten seven-dimensional native actions")
    if not np.isfinite(actions).all():
        raise ValueError("Native actions must be finite")
    return actions


def raw_state(observation):
    result = {}
    for source, target, length in (
        ("robot0_eef_pos", "eef_pos", 3),
        ("robot0_eef_quat", "eef_quat", 4),
        ("robot0_gripper_qpos", "gripper_qpos", 2),
    ):
        value = np.asarray(observation[source], dtype=np.float64)
        if value.shape != (length,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid measured proprioception: {source}")
        result[target] = value.tolist()
    if not np.isclose(np.linalg.norm(result["eef_quat"]), 1.0, atol=1e-4, rtol=0):
        raise ValueError("Expected a unit xyzw end-effector quaternion")
    return result


def raw_images(observation):
    images = []
    for key in CAMERAS:
        value = np.asarray(observation[key])
        if value.shape != (256, 256, 3) or value.dtype != np.uint8:
            raise ValueError(f"Expected raw 256x256 HWC uint8 RGB: {key}")
        images.append(np.ascontiguousarray(value))
    return images


def encode_png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class NativeSimulation:
    def __init__(self, suite, task_id, trial_id, *, record_path=None, archive_path=None,
                 environment_factory=None):
        validate_reset(suite, task_id, trial_id)
        if environment_factory is None:
            from ssr_opd.robot_sim import environment_class

            environment_factory = environment_class()
        self.env = environment_factory(suite, task_id, trial_id)
        self.task = dict(suite=suite, task_id=task_id, trial_id=trial_id)
        self.writer = None
        self.archive = None
        self.native_steps = 0
        self.horizon = HORIZONS[suite]
        self.done = False
        self.success = False
        self.observation_record = None
        self.encoded_images = []
        try:
            if self.env.MAX_STEP_N_BY_SUITE[suite] != self.horizon:
                raise ValueError("Native environment horizon differs from baseline contract")
            if self.env.STABILIZATION_STEP_N != 10:
                raise ValueError("Expected ten native settling actions before the task budget")
            if not np.array_equal(self.env.STABILIZATION_ACTION, [0, 0, 0, 0, 0, 0, -1]):
                raise ValueError("Reset settling action differs")
            self.env.FRAME_SIZE = 256
            self.observation = self.env._open_scene()
            self.instruction = str(self.env._benchmark().get_task(task_id).language)
            if archive_path:
                self.archive = Path(archive_path)
                self.archive.mkdir(parents=True, exist_ok=False)
            if record_path:
                import imageio.v2 as imageio

                path = Path(record_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise FileExistsError("Native baseline video already exists")
                self.writer = imageio.get_writer(str(path), fps=20, codec="libx264", quality=7)
            self.success = bool(self.env.scene.check_success())
            self.done = self.success
            self._capture()
        except BaseException:
            self.close()
            raise

    def _capture(self):
        state = raw_state(self.observation)
        images = raw_images(self.observation)
        encoded = [encode_png(image) for image in images]
        self.encoded_images = [base64.b64encode(value).decode("ascii") for value in encoded]
        if self.writer is not None:
            # Display convention only. The wire/archive images remain unrotated.
            self.writer.append_data(np.concatenate([x[::-1, ::-1] for x in images], axis=1))
        if self.archive is not None:
            directory = self.archive / f"{self.native_steps:06d}"
            directory.mkdir()
            hashes = {}
            for camera, value in zip(CAMERAS, encoded, strict=True):
                name = camera + ".png"
                (directory / name).write_bytes(value)
                hashes[name] = hashlib.sha256(value).hexdigest()
            record = dict(task=self.task, raw_state=state, native_steps=self.native_steps,
                          instruction=self.instruction, image_sha256=hashes,
                          image_orientation="raw simulator; no rotation",
                          success=self.success, done=self.done)
            path = directory / "observation.json"
            write_json(path, record)
            self.observation_record = dict(
                path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def result(self, trace=None):
        reason = ("success" if self.success else "native_horizon"
                  if self.native_steps >= self.horizon else "scene_done" if self.done else None)
        return dict(task=self.task, images=self.encoded_images,
                    raw_state=raw_state(self.observation),
                    instruction=self.instruction, native_steps=self.native_steps,
                    native_step_limit=self.horizon, success=self.success, done=self.done,
                    actions_executed=trace or [], observation_record=self.observation_record,
                    reset_stabilization_steps=10, action_space="native_relative_OSC_POSE",
                    termination_reason=reason)

    def _event(self, value):
        if self.archive is not None:
            with (self.archive / "native-events.jsonl").open("a") as stream:
                stream.write(json.dumps(value, allow_nan=False) + "\n")

    def step(self, values):
        actions = native_actions(values)
        if self.done:
            raise RuntimeError("Episode finished; reset before native stepping")
        trace = []
        for action in actions:
            before = raw_state(self.observation)
            before_record = self.observation_record
            self._event(dict(kind="native_action_requested", native_step=self.native_steps + 1,
                             requested_native_action=action.tolist(),
                             before_observation_record=before_record))
            observation, reward, scene_done, _ = self.env.scene.step(action)
            self.observation = observation
            self.native_steps += 1
            self.success = bool(self.env.scene.check_success())
            self.done = bool(self.success or scene_done or self.native_steps >= self.horizon)
            self._capture()
            entry = dict(
                native_step=self.native_steps, requested_native_action=action.tolist(),
                before_state=before, after_state=raw_state(self.observation),
                before_observation_record=before_record,
                after_observation_record=self.observation_record,
                reward=float(reward), scene_done=bool(scene_done),
                success=self.success, done=self.done,
            )
            trace.append(entry)
            self._event(dict(kind="native_action_completed", **entry))
            if self.done:
                break
        return self.result(trace)

    def close(self):
        try:
            if self.writer is not None:
                self.writer.close()
                self.writer = None
        finally:
            self.env._close_scene()


def main():
    wire = sys.stdout
    environment = None
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                closing = request.get("command") == "close"
                with redirect_stdout(sys.stderr):
                    if closing:
                        if environment is not None:
                            environment.close()
                            environment = None
                        result = {"closed": True}
                    elif request.get("command") == "reset":
                        if environment is not None:
                            environment.close()
                            environment = None
                        environment = NativeSimulation(
                            request["suite"], request["task_id"], request["trial_id"],
                            record_path=request.get("record_path"),
                            archive_path=request.get("archive_path"),
                        )
                        result = environment.result()
                    elif request.get("command") == "step" and environment is not None:
                        result = environment.step(request["actions"])
                    else:
                        raise ValueError("Reset before native stepping; unknown command")
                wire.write(json.dumps(result, allow_nan=False) + "\n")
                wire.flush()
                if closing:
                    break
            except BaseException as exc:
                traceback.print_exc(file=sys.stderr)
                wire.write(json.dumps({"error": type(exc).__name__, "message": str(exc)}) + "\n")
                wire.flush()
                break  # Fail closed after an invalid RPC or native failure.
    finally:
        if environment is not None:
            with redirect_stdout(sys.stderr):
                environment.close()


if __name__ == "__main__":
    main()
