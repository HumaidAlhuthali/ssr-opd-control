"""Local stateful LIBERO with either native actions or PEAR's waypoint controller."""

import math
import re
import time
from importlib import import_module

from eval_runner import Decision, InvalidPolicyOutput, Transition


class Simulation:
    def __init__(self, suite, task, seed, backend, horizon, pace_native=False):
        from libero.libero.benchmark import get_benchmark_dict
        from libero.libero.envs import OffScreenRenderEnv

        benchmark = get_benchmark_dict()[suite]()
        self.starts = benchmark.get_task_init_states(task)
        self.instruction = benchmark.get_task(task).language
        self.seed, self.horizon = seed, horizon
        self.pace_native = pace_native
        self.controller = None
        resolution = 128
        if backend == "pear_waypoint":
            from pear.envs.libero.controller import MotionController

            self.controller = MotionController
            resolution = 512
            self.instruction = re.sub(
                r"\b(left|right)\b",
                lambda m: {"left": "right", "right": "left"}[m[0]],
                self.instruction,
            )
        elif backend != "native_libero":
            raise ValueError(f"unknown backend {backend}")
        self.env = OffScreenRenderEnv(
            bddl_file_name=benchmark.get_task_bddl_file_path(task),
            camera_heights=resolution,
            camera_widths=resolution,
        )

    def reset(self, start):
        if not 0 <= start < len(self.starts):
            raise ValueError(f"unknown starting position {start}")
        self.env.seed(self.seed)
        self.env.reset()
        self.env.set_init_state(self.starts[start])
        for _ in range(10):
            self.obs, _, _, _ = self.env.step([0.0] * 6 + [-1.0])
        self.steps = 0
        return self.obs

    def view(self, obs):
        if self.controller is None:
            return obs
        return {
            "instruction": self.instruction,
            "agentview": obs["agentview_image"][::-1, ::-1].copy(),
            "wrist": obs["robot0_eye_in_hand_image"][::-1, ::-1].copy(),
            "state": self.controller.state(self.env, obs),
        }

    def prepare(self, result):
        return prepare_command(
            result, "pear_waypoint" if self.controller else "native_libero"
        )

    def step(self, command):
        issued = time.perf_counter()
        if self.controller is None:
            self.obs, _, done, _ = self.env.step(command)
            count = 1
        else:
            controller = self.controller(self.env, self.obs, command)
            self.obs, actions, _, done, _ = controller.move(self.horizon - self.steps)
            count = len(actions)
        if self.pace_native:
            remaining = count / 20 - (time.perf_counter() - issued)
            if remaining > 0:
                time.sleep(remaining)
        self.steps += count
        success = bool(self.env.check_success())
        done = bool(done or success or self.steps >= self.horizon)
        return Transition(
            None if done else self.obs,
            success,
            done,
            count,
            "native_limit" if self.steps >= self.horizon else None,
        )

    def close(self):
        self.env.close()


def prepare_command(result, backend):
    try:
        return _prepare_command(result, backend)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise InvalidPolicyOutput(str(exc)) from exc


def _prepare_command(result, backend):
    if backend == "native_libero":
        command = [float(x) for x in result.command]
        if len(command) != 7 or not all(map(math.isfinite, command)):
            raise ValueError("native LIBERO needs seven finite controls")
    else:
        command = {}
        for part, fields in {
            "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
            "gripper": ("width",),
        }.items():
            command[part] = {key: float(result.command[part][key]) for key in fields}
            if not all(map(math.isfinite, command[part].values())):
                raise ValueError("waypoint must contain only finite numbers")
    return Decision(
        command,
        result.executed_by,
        result.policies_invoked,
        result.teacher_label_requested,
        getattr(result, "teacher_query_count", None),
    )


def make_policy(condition, instruction, backend, interval_ms=None):
    if condition["policy"] == "noop":
        command = [0.0] * 6 + [-1.0]
        if backend == "pear_waypoint":
            command = {
                "arm": dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), 0.0),
                "gripper": {"width": 0.0},
            }
        return lambda obs: Decision(command, "noop", (), False)
    module, name = condition["policy"].split(":")
    policy = getattr(import_module(module), name)(
        instruction, **condition.get("args", {})
    )
    if condition.get("role") == "scheduler":
        try:
            if interval_ms is None:
                raise ValueError("scheduler needs a frozen inference interval")
            policy.configure_evaluation(
                interval_ms=interval_ms,
                handoff_threshold=condition["handoff_threshold"],
                limits=dict(condition["limits"]),
            )
        except BaseException:
            close_policy(policy)
            raise
    return policy


def counters(policy):
    """Adapter returns cumulative counters, synchronizing its outstanding work."""
    raw = getattr(policy, "accounting", lambda: {})()
    result = {}
    for name in ("teacher_queries", "training_gpu_seconds"):
        if name in raw:
            value = raw[name]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid accounting value for {name}")
            if name == "teacher_queries" and int(value) != value:
                raise ValueError("teacher_queries must be an integer")
            result[name] = value
    return result


def accounting_delta(before, after):
    if before.keys() != after.keys() or any(after[k] < v for k, v in before.items()):
        raise ValueError("adapter counters changed keys or decreased during run")
    return {k: after[k] - v for k, v in before.items()}


def close_policy(policy):
    close = getattr(policy, "close", None)
    if close:
        close()
