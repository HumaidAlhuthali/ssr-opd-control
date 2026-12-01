#!/usr/bin/env python3
"""Measure native robot progress by replaying immutable, archived macro commands.

Simulator object state is evaluation-only: no policy or teacher is invoked.
Every available macro-boundary camera and measured state must reproduce exactly.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def longest_run(values):
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def summarize(frames, first_close, native_success):
    obj = np.asarray([f["object_position_m"] for f in frames])
    goal = np.asarray([f["basket_position_m"] for f in frames])
    eef = np.asarray([f["eef_position_m"] for f in frames])
    grasp = np.asarray([f["bilateral_contact"] for f in frames], dtype=bool)
    lift = obj[:, 2] - obj[0, 2]
    held_lift = grasp & (lift >= .02)
    distance = np.linalg.norm(obj[:, :2] - goal[:, :2], axis=1)
    report = dict(native_success=bool(native_success), native_steps=len(frames)-1,
        initial_object_basket_xy_cm=float(distance[0]*100),
        min_object_basket_xy_cm=float(distance.min()*100),
        final_object_basket_xy_cm=float(distance[-1]*100),
        max_object_lift_cm=float(lift.max()*100),
        bilateral_grasp_steps=int(grasp[1:].sum()),
        longest_bilateral_grasp_steps=longest_run(grasp[1:]),
        longest_lifted_grasp_steps=longest_run(held_lift[1:]),
        sustained_lift_achieved=longest_run(held_lift[1:]) >= 5,
        min_held_object_basket_xy_cm=float(distance[held_lift].min()*100)
        if held_lift.any() else None,
        held_transport_progress_cm=float((distance[0]-distance[held_lift].min())*100)
        if held_lift.any() else None,
        first_close=None,
        definitions=dict(lift_threshold_cm=2, sustained_native_steps=5,
            grasp="Both robot fingerpad groups contact the target object's contact geoms",
            target_reference="MuJoCo target-object body position",
            destination_reference="MuJoCo basket body position",
            privileged_state_use="Evaluation only; never supplied to student or PEAR"))
    if first_close is not None:
        start, end = first_close
        delta = eef[start:end+1]-obj[start:end+1]
        report["first_close"] = dict(before_native_step=start, after_native_step=end,
            before_xy_gap_cm=float(np.linalg.norm(delta[0, :2])*100),
            before_abs_z_gap_cm=float(abs(delta[0, 2])*100),
            min_xy_gap_during_close_cm=float(np.linalg.norm(delta[:, :2], axis=1).min()*100),
            min_abs_z_gap_during_close_cm=float(np.abs(delta[:, 2]).min()*100))
    return report


def source_turns(case):
    root = Path(case["episode"])
    if case["format"] == "modern":
        summary = json.loads((root/"summary.json").read_text())
        if not summary["complete"] or summary["teacher_macros"] != 0:
            raise ValueError("Expected complete student-only source episode")
        for turn in sorted(root.glob("turn-*")):
            before = json.loads((turn/"before.json").read_text())
            after = json.loads((turn/"after.json").read_text())
            action = json.loads((turn/"action.json").read_text())
            if action.get("owner", action.get("actor")) != "student":
                raise ValueError("Source contains nonstudent action")
            yield before, action["raw_macro"], after, root
    elif case["format"] == "historical":
        summary = json.loads((root/"result.json").read_text())
        if not summary["completed"] or summary["teacher_queries"] != 0:
            raise ValueError("Expected complete unassisted historical episode")
        for path in sorted(root.glob("turn-*.json")):
            row = json.loads(path.read_text())
            if row["actor"] != "student" or row["execution_status"] != "confirmed":
                raise ValueError("Unconfirmed historical command")
            command = row["after"]["previous_transition"]["executed_action"]
            yield row["before"], command, row["after"], root.parent
    else:
        raise ValueError("Unknown source format")


def compare_boundary(actual, expected, image_root):
    for key in ("state", "instruction", "native_steps", "native_step_limit", "gripper_command"):
        if actual[key] != expected[key]:
            raise ValueError(f"Native replay differs at {key}")
    if expected.get("images") is None:
        return 0
    for current, source in zip(actual["images"], expected["images"], strict=True):
        if isinstance(source, dict):
            path = image_root/source["path"]
            if sha(path) != source["sha256"]:
                raise ValueError("Historical camera bytes changed")
            raw = path.read_bytes()
        else:
            raw = base64.b64decode(source, validate=True)
        expected_pixels = np.asarray(Image.open(io.BytesIO(raw)))
        if not np.array_equal(np.asarray(current), expected_pixels):
            raise ValueError("Replay camera pixels differ from the archived episode")
    return 2


def replay(case, output, deadline):
    from ssr_opd.robot_sim import RobotSimulation

    simulation = RobotSimulation(case["suite"], case["task_id"], case["trial_id"],
                                 record_path=str(output/"replay.mp4"))
    frames, first_close, checked_cameras, macros = [], None, 0, 0
    try:
        env = simulation.env.scene.env
        target = case["target_object"]
        obj = env.objects_dict[target]
        if target not in env.obj_of_interest or "basket_1" not in env.obj_of_interest:
            raise ValueError("Metric target differs from the official task")

        def record(observation):
            frames.append(dict(native_step=len(frames),
                object_position_m=env.sim.data.body_xpos[env.obj_body_id[target]].copy().tolist(),
                basket_position_m=env.sim.data.body_xpos[env.obj_body_id["basket_1"]].copy().tolist(),
                eef_position_m=np.asarray(observation["robot0_eef_pos"]).tolist(),
                bilateral_contact=bool(env._check_grasp(env.robots[0].gripper, obj))))

        record(simulation.observation)
        original_step = simulation.env.scene.step

        def measured_step(action):
            result = original_step(action)
            record(result[0])
            return result

        simulation.env.scene.step = measured_step
        result = simulation.result()
        for before, command, after, image_root in source_turns(case):
            if time.time() >= deadline:
                raise TimeoutError("Bounded native metric replay expired")
            checked_cameras += compare_boundary(result, before, image_root)
            start = result["native_steps"]
            result = simulation.step(command)
            if len(frames)-1 != result["native_steps"]:
                raise ValueError("Native frame counter does not match controller execution")
            checked_cameras += compare_boundary(result, after, image_root)
            if first_close is None and command["gripper"]["width"] < 0:
                first_close = (start, result["native_steps"])
            macros += 1
        if not result["done"] or result["success"] != case["native_success"]:
            raise ValueError("Replay did not reproduce the complete native outcome")
        report = dict(case=case, metrics=summarize(frames, first_close, result["success"]),
            checked_macro_boundaries=2*macros, identical_camera_frames=checked_cameras,
            exact_physical_and_camera_replay=True, policy_or_teacher_calls=0,
            no_training_data_generated=True)
        save(output/"native-frames.json", frames)
        save(output/"summary.json", report)
        return report
    finally:
        simulation.close()


def configure_native_environment(repository, kernel):
    prefix = Path(sys.executable).absolute().parent.parent
    mesa = prefix.parent/"mesa"
    os.environ.update(LIBERO_CONFIG_PATH=str(prefix/"etc/libero"),
        LD_LIBRARY_PATH=str(mesa/"lib")+os.pathsep+os.environ.get("LD_LIBRARY_PATH", ""),
        __EGL_VENDOR_LIBRARY_FILENAMES=str(mesa/"share/glvnd/egl_vendor.d/50_mesa.json"),
        LIBGL_DRIVERS_PATH=str(mesa/"lib/dri"), GALLIUM_DRIVER="llvmpipe",
        LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="4", CUDA_VISIBLE_DEVICES="",
        XDG_RUNTIME_DIR=f"/tmp/ssr-opd-xdg-{os.getuid()}")
    thread_keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "NUMEXPR_NUM_THREADS")
    for key in thread_keys:
        os.environ[key] = "1"
    sys.path[:0] = [str(Path(repository)/"external/pear"), str(Path(kernel)/"src")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--native-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    if not 60 <= plan["wall_seconds"] <= 1800 or plan["runner_sha256"] != sha(__file__):
        raise ValueError("Pinned bounded metric replay required")
    for path, digest in plan["input_sha256"].items():
        if sha(path) != digest:
            raise ValueError("Replay input changed: "+path)
    configure_native_environment(plan["repository"], plan["kernel"])
    if not args.native_worker:
        # The dynamic loader reads LD_LIBRARY_PATH at process startup. Setting
        # it only before importing MuJoCo can still select the hardware driver.
        os.execv(sys.executable, [sys.executable, __file__, "--plan", args.plan,
                                 "--output", args.output, "--native-worker"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    save(output/"plan.json", plan)
    deadline = time.time()+plan["wall_seconds"]

    def stop(*_):
        raise TimeoutError("Metric replay stopped")

    signal.signal(signal.SIGTERM, stop)
    results = []
    try:
        for case in plan["cases"]:
            directory = output/case["name"]
            directory.mkdir()
            results.append(replay(case, directory, deadline))
            save(output/f"progress-{len(results):03d}.json", results)
        save(output/"summary.json", dict(results=results, completed_epoch=time.time(),
            teacher_queries=0, optimizer_updates=0, privileged_metrics_only=True))
    except BaseException as exc:
        save(output/"error.json", dict(type=type(exc).__name__, message=str(exc)))
        raise


if __name__ == "__main__":
    main()
