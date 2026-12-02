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


class RobotSimulation:
    """Persistent scene; each macro command advances the real MuJoCo physics."""

    def __init__(self, suite, task_id, trial_id, record_path=None, progress_target=None):
        self.env = environment_class()(suite, task_id, trial_id)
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
