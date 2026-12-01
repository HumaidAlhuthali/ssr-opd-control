"""Real LIBERO grasp/place smoke check using scripted privileged-state waypoints.

This validates physics/controller/recording only. It is NOT a trained policy,
teacher distillation data, or a PEAR evaluation.
Run in the isolated simulator environment with src and PEAR on PYTHONPATH.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ssr_opd.robot_sim import RobotSimulation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/robotics-check")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--grasp-height", type=float, default=0.025)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sim = RobotSimulation("libero_spatial", 0, args.trial, str(output / "robot.mp4"))
    from pear.envs.libero.controller import MotionController

    records = []
    try:
        scene = sim.env.scene
        bodies = scene.env.obj_body_id
        bowl = scene.sim.data.body_xpos[bodies["akita_black_bowl_1"]].copy()
        plate = scene.sim.data.body_xpos[bodies["plate_1"]].copy()
        initial = sim.result()
        initial["images"][0].save(output / "initial.png")
        initial["images"][1].save(output / "wrist.png")
        print(
            "Bowl", bowl, "plate", plate, "gripper", sim.observation["robot0_eef_pos"], flush=True
        )

        def move(name, target=None, grip=0):
            state = MotionController.state(scene, sim.observation)
            delta = np.zeros(3)
            if target is not None:
                _, base_rotation = MotionController._base(scene)
                delta = base_rotation.T @ (target - sim.observation["robot0_eef_pos"]) * 100
            action = {
                "arm": dict(zip(("x", "y", "z"), map(float, delta))),
                "gripper": {"width": grip},
            }
            action["arm"].update(roll=0, pitch=-state["arm"]["pitch"], yaw=0)
            result = sim.step(action)
            records.append(
                dict(
                    phase=name,
                    action=action,
                    state=result["state"],
                    native_steps=result["native_steps"],
                    outcome=result["outcome"],
                    success=result["success"],
                    bowl_position=scene.sim.data.body_xpos[bodies["akita_black_bowl_1"]].tolist(),
                )
            )
            result["images"][0].save(output / f"{len(records):02}-{name}.png")
            print(json.dumps(records[-1]), flush=True)
            return result

        # These coordinates are available only to this simulator check, never to
        # the image/language student's observation or to OPD supervision.
        # The bowl is wider than the gripper's opening; pinch its near rim.
        rim = np.array([0, -0.045, 0])
        above = bowl + rim + [0, 0, 0.16]
        move("approach", above, 8)
        move("descend", bowl + rim + [0, 0, args.grasp_height], 8)
        move("grasp", grip=-8)
        move("lift", above)
        move("transfer", plate + rim + [0, 0, 0.17])
        result = move("place", plate + rim + [0, 0, args.grasp_height + 0.02])
        if not result["done"]:
            result = move("release", grip=8)
        summary = dict(
            kind="scripted_simulator_check_not_learned_policy",
            suite="libero_spatial",
            task_id=0,
            trial_id=args.trial,
            instruction=initial["instruction"],
            success=result["success"],
            native_steps=result["native_steps"],
            steps=records,
        )
        (output / "result.json").write_text(json.dumps(summary, indent=2))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
