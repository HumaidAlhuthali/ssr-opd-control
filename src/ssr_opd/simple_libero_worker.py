"""Isolated simulator worker for the explicitly privileged LIBERO baseline."""

import base64
import io
import json
import sys
import traceback
from contextlib import redirect_stdout

import numpy as np

from ssr_opd.robot_sim import RobotSimulation
from ssr_opd.simple_libero import TASKS


class SimpleSimulation(RobotSimulation):
    def __init__(self, task, trial, record_path=None, include_images=False):
        self.task, self.contract = task, TASKS[task]
        self.include_images = include_images
        super().__init__(self.contract["suite"], self.contract["task_id"], trial, record_path)
        self.trial = trial
        self.initial_object_z = self._positions()[1][2]

    def _positions(self):
        from pear.envs.libero.controller import MotionController

        scene = self.env.scene
        base, rotation = MotionController._base(scene)
        eef = rotation.T @ (self.observation["robot0_eef_pos"] - base)
        body = scene.env.obj_body_id[self.contract["object"]]
        obj = rotation.T @ (scene.sim.data.body_xpos[body] - base)
        if self.contract["kind"] == "reach":
            goal = obj + np.array([0., 0., .14])
        elif self.contract["kind"] == "push":
            site = scene.sim.model.site_name2id(self.contract["goal"])
            goal = rotation.T @ (scene.sim.data.site_xpos[site] - base)
        else:
            goal_body = scene.env.obj_body_id[self.contract["goal"]]
            goal = rotation.T @ (scene.sim.data.body_xpos[goal_body] - base)
        return eef, obj, goal, body

    def result(self, actions=None, rewards=None, outcome=None):
        from pear.envs.libero.controller import MotionController

        scene = self.env.scene
        eef, obj, goal, body = self._positions()
        state = MotionController.state(scene, self.observation)
        grasped = bool(scene.env._check_grasp(
            scene.robots[0].gripper, scene.env.get_object(self.contract["object"]),
        ))
        native_success = bool(scene.check_success())
        success = native_success if self.contract["native_task"] else (
            bool(np.linalg.norm(eef - goal) < .012)
        )
        images = None
        if self.include_images:
            from PIL import Image

            frames = scene.env._get_observations(force_update=True)
            images = []
            for camera in ("agentview", "wrist"):
                image = Image.fromarray(np.ascontiguousarray(
                    frames[self.env.OBSERVATION_KEY_BY_CAMERA[camera]][::-1, ::-1], dtype=np.uint8,
                ))
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                images.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
        instruction = (str(self.env._benchmark().get_task(self.env.task_id).language)
                       if self.contract["native_task"] else
                       "Reach 14 centimeters above the cream-cheese box (custom subtask)")
        return dict(
            task=self.task, task_id=self.task, native_task_id=self.env.task_id,
            suite=self.env.suite, trial_id=self.trial,
            backend="native_libero", native_task=self.contract["native_task"],
            instruction=instruction, state=state, images=images,
            privileged_state=dict(
                eef_position=eef.tolist(),
                eef_rpy=[state["arm"][k] for k in ("roll", "pitch", "yaw")],
                object_position=obj.tolist(), goal_position=goal.tolist(),
                initial_object_z=float(self.initial_object_z), grasped=grasped,
                object_quaternion=scene.sim.data.body_xquat[body].tolist(),
                gripper_width_cm=state["gripper"]["width"],
                gripper_command=float(scene.robots[0].gripper.current_action[0]),
            ),
            native_steps=self.native_steps,
            native_step_limit=self.env.MAX_STEP_N_BY_SUITE[self.env.suite],
            done=bool(self.done or success), success=bool(success), native_success=native_success,
            outcome=outcome, executed=len(actions or []),
        )


def main():
    wire, simulation = sys.stdout, None
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                with redirect_stdout(sys.stderr):
                    if request["command"] == "reset":
                        if simulation is not None:
                            simulation.close()
                            simulation = None
                        simulation = SimpleSimulation(
                            request["task"], request["trial"], request.get("record_path"),
                            request.get("include_images", False),
                        )
                        result = simulation.result()
                    elif request["command"] == "step" and simulation is not None:
                        result = simulation.step(request["action"])
                        result["executed_actor"] = request["actor"]
                        result["executed_command"] = request["action"]
                    else:
                        raise ValueError("Reset before stepping")
                wire.write(json.dumps(result, allow_nan=False) + "\n")
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                wire.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\n")
            wire.flush()
    finally:
        if simulation is not None:
            with redirect_stdout(sys.stderr):
                simulation.close()


if __name__ == "__main__":
    main()
