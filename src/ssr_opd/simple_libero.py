"""Explicit privileged-state LIBERO baseline, separate from PEAR/VLM experiments.

The numerical teacher and student receive the same measured simulator state.
This is a controlled OPD baseline, not a claim about image-based PEAR transfer.
Full tasks retain LIBERO's own success predicate; the reach task is a named subtask.
"""

from __future__ import annotations

import json
import math
import os
import platform
import selectors
import subprocess
from pathlib import Path

import numpy as np

from .types import Observation

TASKS = {
    "cream_cheese": dict(suite="libero_object", task_id=1, object="cream_cheese_1",
                         goal="basket_1", native_task=True, kind="pick_place"),
    "butter": dict(suite="libero_object", task_id=6, object="butter_1",
                   goal="basket_1", native_task=True, kind="pick_place"),
    "plate_push": dict(suite="libero_goal", task_id=5, object="plate_1",
                       goal="main_table_stove_front_region", native_task=True, kind="push"),
    "reach_cream_cheese": dict(suite="libero_object", task_id=1, object="cream_cheese_1",
                               goal="14cm_above_object", native_task=False, kind="reach"),
}
FEATURE_FIELDS = (
    tuple(f"task_{task}" for task in TASKS)
    + tuple(f"eef_{axis}_m" for axis in "xyz")
    + tuple(f"sin_{axis}" for axis in ("roll", "pitch", "yaw"))
    + tuple(f"cos_{axis}" for axis in ("roll", "pitch", "yaw"))
    + ("gripper_width_div_8", "gripper_command")
    + tuple(f"object_{axis}_m" for axis in "xyz")
    + tuple(f"goal_{axis}_m" for axis in "xyz")
    + tuple(f"object_minus_eef_{axis}_m" for axis in "xyz")
    + tuple(f"goal_minus_object_{axis}_m" for axis in "xyz")
    + ("initial_object_z_m", "measured_grasp_contact")
    + tuple(f"object_quaternion_{axis}" for axis in "wxyz")
)
FEATURE_SCHEMA = "privileged-libero-state-v2"


def encode_features(context):
    """Fixed schema; no expert action, hidden phase, or reward is included."""
    task = context["task"]
    if task not in TASKS:
        raise ValueError("Unknown simple LIBERO task")
    state = context["privileged_state"]
    eef, obj, goal = (np.asarray(state[name], dtype=np.float64)
                      for name in ("eef_position", "object_position", "goal_position"))
    rpy = np.asarray(state["eef_rpy"], dtype=np.float64)
    features = np.concatenate((
        [float(task == name) for name in TASKS], eef, np.sin(rpy), np.cos(rpy),
        [state["gripper_width_cm"] / 8., state["gripper_command"]], obj, goal,
        obj - eef, goal - obj, [state["initial_object_z"], float(state["grasped"])],
        state["object_quaternion"],
    )).astype(np.float32)
    if features.shape != (len(FEATURE_FIELDS),) or not np.isfinite(features).all():
        raise ValueError("Invalid privileged LIBERO observation")
    return features


class SimpleTeacher:
    """Memoryless numerical controller with an exact conditional action density.

    ``distribution`` and ``label`` return (mean6, std6, gripper_probs3), in
    normalized command units and close/hold/open order. Continuous noise is
    nonzero; gripper mass is exact. ``act`` uses the mean and modal gripper.
    Every decision uses fields represented in the student's feature vector.
    """

    def __init__(self, arm_std=(.01, .01, .01, .002, .002, .002)):
        self.arm_std = np.asarray(arm_std, dtype=np.float32)
        if self.arm_std.shape != (6,) or not np.isfinite(self.arm_std).all() or (
            self.arm_std <= 0
        ).any():
            raise ValueError("arm_std must contain six positive finite scales")
        self.manifest = dict(
            kind="privileged_state_numerical_teacher", feature_schema=FEATURE_SCHEMA,
            controller_variant="smooth-approach-carry-v3",
            exact_distribution="independent_6d_gaussian_times_ternary_gripper",
            arm_std=self.arm_std.tolist(), gripper_order=["close", "hold", "open"],
            history="none", pear=False,
            approach=dict(grasp_height_m=.004, planar_deadzone_m=.006,
                          height_per_planar_meter=3., max_height_offset_m=.156),
            carry=dict(vertical_only_lift_m=.04, horizontal_blend_height_m=.08),
        )

    def distribution(self, observation):
        context = observation.context
        # Enforce the stated shared-information contract at the teacher boundary.
        expected = encode_features(context)
        if not np.array_equal(expected, observation.features):
            raise ValueError("Teacher state and student features disagree")
        task, state = TASKS[context["task"]], context["privileged_state"]
        eef, obj, goal = (np.asarray(state[name], dtype=np.float64)
                          for name in ("eef_position", "object_position", "goal_position"))
        rpy = np.asarray(state["eef_rpy"], dtype=np.float64)
        command, gap = state["gripper_command"], state["gripper_width_cm"] / 100
        target, grip = eef.copy(), 0
        if task["kind"] == "reach":
            target, grip = goal, 1
        elif task["kind"] == "pick_place":
            xy_error = np.linalg.norm((obj - eef)[:2])
            over_goal = np.linalg.norm((goal - obj)[:2]) < .025
            carrying = state["grasped"] or (
                command < 0 and gap > .015 and np.linalg.norm(obj - eef) < .035
            )
            safe_height = max(state["initial_object_z"] + .16, goal[2] + .16)
            if carrying:
                if over_goal and obj[2] > goal[2] + .10:
                    grip = 1  # Drop into the native basket, then let physics decide success.
                else:
                    # First clear the support surface vertically, then smoothly
                    # introduce transport. A hard safe-height switch made nearby
                    # held-object states alternate between zero and full XY.
                    lift = obj[2] - state["initial_object_z"]
                    transport = np.clip((lift - .04) / .08, 0., 1.)
                    target = np.r_[eef[:2] + transport * (goal[:2] - eef[:2]), safe_height]
            elif over_goal and obj[2] > goal[2] + .03:
                grip = 1  # A released object may still be falling; do not chase it.
            elif command < 0 or gap < .065:
                grip = 1
            elif xy_error > .010 or eef[2] > obj[2] + .009:
                # Nearby OPEN approach states must have nearby arm targets.
                # The previous hard XY switch moved the Z target by 15.6 cm
                # at 1 cm error, making small alignment errors reverse descent.
                clearance = min(.156, 3. * max(xy_error - .006, 0.))
                target = obj + np.array([0., 0., .004 + clearance])
                grip = 1
            else:
                grip = -1
        else:
            # Contact pushing: align behind the plate, descend, then push toward
            # the BDDL goal region. Target geometry is recomputed from actual state.
            direction = goal[:2] - obj[:2]
            distance = np.linalg.norm(direction)
            direction = direction / max(distance, 1e-9)
            behind = obj[:2] - direction * .075
            low_z = state["initial_object_z"] + .003
            lateral = np.linalg.norm(eef[:2] - behind)
            along = float(np.dot(eef[:2] - obj[:2], direction))
            cross = abs(float(np.cross(direction, eef[:2] - obj[:2])))
            grip = -1
            if gap > .015:
                target[2] = max(eef[2], low_z + .10)
            elif eef[2] > low_z + .012 and lateral > .012:
                target = np.r_[behind, max(eef[2], low_z + .10)]
            elif eef[2] > low_z + .012:
                target = np.r_[behind, low_z]
            elif cross > .025 or along > -.015:
                target[2] = low_z + .12
            else:
                target = np.r_[eef[:2] + direction * min(.15, distance + .04), low_z]
        delta = np.clip((target - eef) / .20, -.75, .75)
        # Preserve downward roll and zero yaw; compensate the measured pitch.
        roll_delta = math.atan2(math.sin(math.pi - rpy[0]), math.cos(math.pi - rpy[0]))
        rotation = np.clip(np.array([roll_delta, -rpy[1], -rpy[2]]) / np.pi, -.25, .25)
        mean = np.r_[delta, rotation].astype(np.float32)
        probabilities = np.zeros(3, dtype=np.float32)
        probabilities[grip + 1] = 1.
        return mean, self.arm_std.copy(), probabilities

    def label(self, observation):
        return self.distribution(observation)

    def act(self, observation):
        mean, _, probabilities = self.distribution(observation)
        return np.r_[mean, np.float32(probabilities.argmax() - 1)].astype(np.float32)

    def close(self):
        pass


class SimpleLibero:
    """Native persistent LIBERO physics with explicit privileged-state inputs."""

    feature_dim, action_dim, action_kind = len(FEATURE_FIELDS), 7, "samples"
    backend = "native_libero"

    def __init__(self, pear_root, simulator_python, task="cream_cheese", timeout=180,
                 record_dir=None, include_images=False):
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r}; choose from {list(TASKS)}")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Simulator timeout must be finite and positive")
        if type(include_images) is not bool:
            raise ValueError("include_images must be boolean")
        self.task, self.timeout = task, timeout
        self.record_dir, self.include_images = record_dir, include_images
        self._reset = False
        self.manifest = dict(
            kind="privileged_state_libero_baseline", backend=self.backend,
            task=task, task_contract=dict(TASKS[task]), feature_schema=FEATURE_SCHEMA,
            feature_fields=list(FEATURE_FIELDS), feature_dim=self.feature_dim,
            action_contract="PEAR base-frame cm/radian macro commands; sign gripper",
            student_observation="privileged object/goal poses, robot proprioception and contact",
        )
        env = dict(os.environ)
        prefix = Path(simulator_python).absolute().parent.parent
        env.setdefault("LIBERO_CONFIG_PATH", str(prefix / "etc/libero"))
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("XDG_RUNTIME_DIR", f"/tmp/ssr-opd-xdg-{os.getuid()}")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS"):
            env[name] = "1"
        if platform.system() != "Darwin":
            mesa = Path(env.get("LIBERO_MESA_DIR", str(prefix.parent / "mesa")))
            env["LD_LIBRARY_PATH"] = str(mesa / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(
                mesa / "share/glvnd/egl_vendor.d/50_mesa.json"
            )
            env["LIBGL_DRIVERS_PATH"] = str(mesa / "lib/dri")
            env.update(GALLIUM_DRIVER="llvmpipe", LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="4")
        env["PYTHONPATH"] = os.pathsep.join((str(Path(pear_root).resolve()),
            str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")))
        self.process = subprocess.Popen(
            [simulator_python, "-m", "ssr_opd.simple_libero_worker"],
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )

    def _rpc(self, request):
        if self.process.poll() is not None:
            raise RuntimeError("Simple LIBERO simulator has stopped")
        self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
        self.process.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(self.timeout):
                self.close()
                raise TimeoutError("Simple LIBERO request timed out")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Simple LIBERO simulator closed its output")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError("Simple LIBERO simulator: " + result["error"])
        return result

    def reset(self, trial):
        if type(trial) is not int or not 0 <= trial < 50:
            raise ValueError("LIBERO trial must be an integer in [0, 50)")
        result = self._rpc(dict(command="reset", task=self.task, trial=trial,
                                record_path=(str(Path(self.record_dir) / f"{self.task}-{trial}.mp4")
                                             if self.record_dir else None),
                                include_images=self.include_images))
        self._reset = True
        return Observation(encode_features(result), result)

    def step(self, action):
        return self.step_with_actor(action, actor="unknown")

    def step_with_actor(self, action, *, actor):
        from .pear import encode_action

        if not self._reset:
            raise RuntimeError("Reset before stepping")
        if actor not in ("student", "teacher", "unknown"):
            raise ValueError("Unknown action owner")
        result = self._rpc(dict(command="step", action=encode_action(action), actor=actor))
        self._reset = not result["done"]
        return Observation(encode_features(result), result), result["done"], result["success"]

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        for stream in (self.process.stdin, self.process.stdout):
            if stream:
                stream.close()
