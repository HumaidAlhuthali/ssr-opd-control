"""Actual LIBERO scenes and PEAR's motion controller, in the simulator process.

Keep this module independent of the learner's optional Transformers dependencies.
"""

import platform
import re
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image


def environment_class():
    from pear.envs.libero.env import LiberoEnv

    if platform.system() != "Darwin":
        return LiberoEnv

    class MacLiberoEnv(LiberoEnv):
        def _bind_rendering(self):
            import os

            # Upstream forces Linux EGL. macOS uses its native OpenGL context.
            os.environ["MUJOCO_GL"] = "cgl"
            os.environ.pop("PYOPENGL_PLATFORM", None)
            from libero.libero.envs import OffScreenRenderEnv

            return OffScreenRenderEnv

    return MacLiberoEnv


# ---- extra starting layouts ------------------------------------------------------------------
# LIBERO ships 50 fixed starting layouts per task (starts 0-49). Starts FRESH_BASE+k use layout k of a
# file made by scripts/make_fresh_starts.py: object placements sampled by LIBERO itself, from the same
# regions as the shipped 50. Only practice and teacher demos use them; gate/report stay on 10-49.
FRESH_BASE = 1000
_FRESH = {"path": None, "cache": {}, "patched": False, "orig_trials": None}


def _fresh_states(path):
    if path not in _FRESH["cache"]:
        _FRESH["cache"][path] = np.load(path)
    return _FRESH["cache"][path]


def use_fresh_starts(path):
    """Starts >= FRESH_BASE read their layout from `path`; None restores LIBERO's own lookup exactly.

    Works by wrapping LIBERO's Benchmark.get_task_init_states, which is how PEAR's LiberoEnv gets a start's
    layout. scripts/make_fresh_starts.py --check confirms that on the machine before a run uses it.
    """
    from libero.libero.benchmark import Benchmark

    if not _FRESH["patched"]:
        original = Benchmark.get_task_init_states

        def get_task_init_states(self, i):
            states = original(self, i)
            if not _FRESH["path"]:
                return states
            extra = _fresh_states(_FRESH["path"])
            base = np.asarray(states)
            if extra.ndim != 2 or extra.shape[1] != base.shape[1]:
                raise ValueError(f"fresh layouts have shape {extra.shape}; LIBERO's are {base.shape}")
            out = np.full((FRESH_BASE + len(extra), base.shape[1]), np.nan, dtype=base.dtype)
            out[:len(base)], out[FRESH_BASE:] = base, extra       # 50..999 stay NaN: never valid starts
            return out

        Benchmark.get_task_init_states = get_task_init_states
        _FRESH["patched"] = True
    _FRESH["path"] = str(path) if path else None
    try:
        from pear.envs.libero.env import LiberoEnv
    except ImportError:
        return
    if _FRESH.get("orig_trials") is None:
        _FRESH["orig_trials"] = LiberoEnv.TRIALS_PER_TASK
    LiberoEnv.TRIALS_PER_TASK = (
        FRESH_BASE + len(_fresh_states(_FRESH["path"])) if _FRESH["path"] else _FRESH["orig_trials"]
    )


def sim_state(env):
    """Flattened MuJoCo state of an open PEAR LiberoEnv scene."""
    scene = env.scene
    if hasattr(scene, "get_sim_state"):
        return np.asarray(scene.get_sim_state(), dtype=float)
    sim = scene.sim if hasattr(scene, "sim") else scene.env.sim
    return np.asarray(sim.get_state().flatten(), dtype=float)


def make_fresh_starts(suite, task_id, seeds):
    """New starting layouts for one task: LIBERO's own reset-time placement sampling, one seed each."""
    import os

    from libero.libero import benchmark, get_libero_path

    probe = environment_class()(suite, task_id, 0)
    render_env = probe._bind_rendering()
    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = render_env(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
    states = []
    try:
        for seed in seeds:
            np.random.seed(seed)
            env.seed(seed)
            env.reset()
            states.append(np.asarray(env.get_sim_state(), dtype=np.float64))
    finally:
        env.close()
    return np.stack(states)


class RobotSimulation:
    """Persistent scene; each macro command advances the real MuJoCo physics."""

    def __init__(self, suite, task_id, trial_id, record_path=None, progress_target=None, native_step_limit=None):
        self.env = environment_class()(suite, task_id, trial_id)
        if native_step_limit:                  # longer teacher demos only; student episodes keep the suite's limit
            self.env.MAX_STEP_N_BY_SUITE = {**type(self.env).MAX_STEP_N_BY_SUITE, suite: int(native_step_limit)}
        self.writer = None
        self.native_steps = 0
        self.done = False
        self.progress = None
        try:
            self.observation = self.env._open_scene()
            if progress_target:
                from .native_progress import NativeProgress

                self.progress = NativeProgress(
                    self.env.scene.env, progress_target, self.observation)
            if record_path:
                import imageio.v2 as imageio

                path = Path(record_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                self.writer = imageio.get_writer(str(path), fps=20, codec="libx264", quality=7)
                self._record(self.observation)
            if self.writer or self.progress:
                original_step = self.env.scene.step

                def recorded_step(action):
                    result = original_step(action)
                    if self.writer:
                        self._record(result[0])
                    if self.progress:
                        self.progress.record(result[0])
                    return result

                self.env.scene.step = recorded_step
        except Exception:
            self.close()
            raise

    def _record(self, observation):
        # Side-by-side actual agentview and wrist pixels, rotated as in PEAR.
        frames = [
            np.ascontiguousarray(observation[key][::-1, ::-1], dtype=np.uint8)
            for key in self.env.OBSERVATION_KEY_BY_CAMERA.values()
        ]
        self.writer.append_data(np.concatenate(frames, axis=1))

    def result(self, actions=None, rewards=None, outcome=None):
        from pear.envs.libero.controller import MotionController

        obs = self.env.scene.env._get_observations(force_update=True)
        self.observation = obs
        images = [
            Image.fromarray(np.ascontiguousarray(obs[key][::-1, ::-1], dtype=np.uint8))
            for key in self.env.OBSERVATION_KEY_BY_CAMERA.values()
        ]
        instruction = str(self.env._benchmark().get_task(self.env.task_id).language)
        instruction = re.sub(
            r"\b(left|right)\b", lambda m: self.env.MIRRORED_SIDE_BY_SIDE[m.group(1)], instruction
        )
        success = bool(self.env.scene.check_success())
        result = dict(
            images=images,
            state=MotionController.state(self.env.scene, obs),
            instruction=instruction,
            actions=actions or [],
            rewards=rewards or [],
            done=bool(self.done or success),
            success=success,
            outcome=outcome,
            executed=len(actions or []),
            native_steps=self.native_steps,
            native_step_limit=self.env.MAX_STEP_N_BY_SUITE[self.env.suite],
            gripper_command=float(self.env.scene.robots[0].gripper.current_action[0]),
        )
        if self.progress:
            result["evaluation_metrics"] = self.progress.summary()
        return result

    def step(self, action):
        from pear.agent_loop.protocol import JsonBlockProtocol
        from pear.envs.libero.controller import MotionController

        if self.done:
            raise RuntimeError("Episode finished; reset before stepping")
        JsonBlockProtocol.check_action(action, MotionController.SCHEMA)
        remaining = self.env.MAX_STEP_N_BY_SUITE[self.env.suite] - self.native_steps
        with nullcontext() if self.writer else self.env._no_render():
            self.observation, actions, rewards, self.done, outcome = MotionController(
                self.env.scene, self.observation, action
            ).move(remaining)
        if self.progress:
            self.progress.close_boundary(
                action, self.native_steps, self.native_steps + len(actions))
        self.native_steps += len(actions)
        # Reaching a macro target on the very last allowed native step can make
        # MotionController return "reached" instead of "budget". The episode
        # horizon still ends here; it must not require an extra zero-step call.
        self.done = self.done or self.native_steps >= self.env.MAX_STEP_N_BY_SUITE[self.env.suite]
        result = self.result(actions, rewards, outcome)
        self.done = result["done"]
        return result

    def close(self):
        if self.writer:
            self.writer.close()
            self.writer = None
        self.env._close_scene()
