"""Paired five-macro physics diagnostic; no teacher, student, or training calls.

Replay the archived executed plan, then change ONLY turn 2's Z displacement to
the selected teacher's original request. Object poses stay in diagnostic-only/
and must never become observations, teacher context, or distillation targets.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARM = ("x", "y", "z", "roll", "pitch", "yaw")
MACROS = 5
HORIZON = 220
TOLERANCES = {
    "archived_xyz_cm": 0.15,
    "archived_width_cm": 0.15,
    "archived_angle_rad": 0.03,
    "gripper_command": 1e-6,
    "paired_initial_qpos": 1e-8,
    "paired_initial_qvel": 1e-8,
    "paired_initial_object_position_m": 1e-8,
    "paired_initial_object_quaternion": 1e-8,
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def macro_vector(action):
    if set(action) != {"arm", "gripper"} or set(action["arm"]) != set(ARM):
        raise ValueError("Unexpected macro fields")
    if set(action["gripper"]) != {"width"}:
        raise ValueError("Unexpected gripper fields")
    values = [action["arm"][name] for name in ARM] + [action["gripper"]["width"]]
    if any(isinstance(x, bool) or not isinstance(x, (float, int))
           or not math.isfinite(x) for x in values):
        raise ValueError("Macro values must be finite numbers")
    return values


def checked_observation(root, path):
    value = read(path)
    macro_vector(value["state"])
    if value["native_step_limit"] != HORIZON:
        raise ValueError("This diagnostic is restricted to the 220-native-step task")
    if len(value["images"]) != 2:
        raise ValueError("Exactly two archived camera images are required")
    for image in value["images"]:
        target = (root / image["path"]).resolve()
        if not target.is_relative_to(root.resolve()) or digest(target) != image["sha256"]:
            raise ValueError("Archived image path/checksum mismatch")
    return value


def state_difference(actual, expected):
    """Compare rounded sensor fields, treating Euler angles circularly."""
    left, right = macro_vector(actual["state"]), macro_vector(expected["state"])
    differences = [abs(x - y) for x, y in zip(left, right, strict=True)]
    for i in (3, 4, 5):
        differences[i] = abs(math.atan2(math.sin(left[i] - right[i]),
                                      math.cos(left[i] - right[i])))
    limits = ([TOLERANCES["archived_xyz_cm"]] * 3
              + [TOLERANCES["archived_angle_rad"]] * 3
              + [TOLERANCES["archived_width_cm"]])
    command_delta = abs(float(actual["gripper_command"]) - float(expected["gripper_command"]))
    return {
        "passed": all(x <= lim for x, lim in zip(differences, limits, strict=True))
        and command_delta <= TOLERANCES["gripper_command"],
        "absolute_differences_xyz_cm_rpy_rad_width_cm": differences,
        "gripper_command_difference": command_delta,
        "native_step_difference": actual["native_steps"] - expected["native_steps"],
    }


def make_plans(actions):
    if len(actions) != MACROS:
        raise ValueError("Exactly five confirmed archived macros required")
    baseline = [copy.deepcopy(a["executed_macro"]) for a in actions]
    for action in actions:
        if not action.get("action_executed") or action.get("execution_status") != "confirmed":
            raise ValueError("Unconfirmed archived execution")
        macro_vector(action["requested_macro"])
        macro_vector(action["executed_macro"])
    clipped = [i for i, a in enumerate(actions) if a["clipped_component_indices"]]
    if clipped != [2] or actions[2]["clipped_component_indices"] != [2]:
        raise ValueError("Expected exactly one clipped Z component at turn 2")
    if (abs(baseline[2]["arm"]["z"] + 20) > 1e-5
            or abs(actions[2]["requested_macro"]["arm"]["z"] + 24.5) > 1e-5):
        raise ValueError("Unexpected archived descent; this is a fixed predeclared test")
    counterfactual = copy.deepcopy(baseline)
    counterfactual[2]["arm"]["z"] = actions[2]["requested_macro"]["arm"]["z"]
    return {"baseline": baseline, "requested_descent": counterfactual}


def prepare(config, archive):
    archive = Path(archive).resolve()
    manifest = read(archive / "manifest.json")
    archived_config = manifest["configuration"]
    if (config["suite"], config["task_id"]) != ("libero_spatial", 0):
        raise ValueError("This fixed diagnostic is only for spatial task 0, training trial 0")
    if 0 not in config["train_trials"] or 0 in config["validation_trials"] + config["test_trials"]:
        raise ValueError("Trial 0 must be training-only")
    if any(config[k] != archived_config[k] for k in ("suite", "task_id", "seed")):
        raise ValueError("Local task/seed differs from the archived run")
    trial = archive / "trial-0"
    states = [checked_observation(archive, trial / "initial-observation.json")]
    actions, source_files = [], [archive / "manifest.json", trial / "initial-observation.json"]
    for index in range(MACROS):
        directory = trial / f"turn-{index:03d}"
        before = checked_observation(archive, directory / "observation-before.json")
        after = checked_observation(archive, directory / "observation-after.json")
        for field in ("state", "images", "native_steps", "gripper_command", "instruction"):
            if before[field] != states[-1][field]:
                raise ValueError(f"Archived observation chain breaks at turn {index}: {field}")
        action = read(directory / "action.json")
        response = read(directory / "response.txt")
        choice = response["choices"][action["selected_choice_position"]]
        if choice["index"] != action["selected_choice_index"] or choice["finish_reason"] != "stop":
            raise ValueError("Selected response choice provenance mismatch")
        matches = re.findall(r"```json\s*(.*?)\s*```", choice["message"]["content"], re.S)
        if len(matches) != 1:
            raise ValueError("Expected one selected action JSON block")
        parsed = macro_vector(json.loads(matches[0]))
        requested = macro_vector(action["requested_macro"])
        if max(abs(x - y) for x, y in zip(parsed, requested, strict=True)) > 1e-5:
            raise ValueError("Archived requested macro differs from selected teacher response")
        states.append(after)
        actions.append(action)
        source_files.extend(directory / name for name in
                            ("observation-before.json", "observation-after.json",
                             "action.json", "response.txt"))
    plans = make_plans(actions)
    code_paths = {
        "simulator": ROOT / "src/ssr_opd/robot_sim.py",
        "controller": Path(config["pear_root"]) / "pear/envs/libero/controller.py",
        "environment": Path(config["pear_root"]) / "pear/envs/libero/env.py",
    }
    for name, path in code_paths.items():
        if digest(path) != manifest["source_hashes"][name]["sha256"]:
            raise ValueError(f"Local {name} differs from the actual archived simulator code")
    code_paths["diagnostic"] = Path(__file__).resolve()
    return {
        "schema_version": 1, "kind": "paired_action_clipping_diagnostic",
        "archive": str(archive), "configuration": config,
        "trial_id": 0, "plans": plans, "archived_states": states,
        "source_files": {str(p): digest(p) for p in source_files},
        "source_code": {k: {"path": str(p), "sha256": digest(p)}
                        for k, p in code_paths.items()},
        "predeclared_tolerances": TOLERANCES,
        "budget": {"episodes": 2, "macros_per_episode": MACROS,
                   "native_steps_per_episode": HORIZON, "teacher_queries": 0,
                   "student_updates": 0},
        "intervention": "Only turn 2 Z: executed -20 cm to requested -24.5 cm; all else fixed",
        "baseline_gate": "Initial and all five poses must match archived rounded state tolerances",
        "reset_gate": "Both local fresh resets must match qpos/qvel/object pose tolerances",
        "limitations": [
            "A fixed open-loop plan counterfactual, not a reactive teacher-policy evaluation.",
            "One training trial; five macros do not evaluate complete-task competence.",
            "Cross-platform pixel equality is not required; raw camera PNGs are retained.",
            "Source archive lacks object poses; only local paired resets can compare them.",
            "Only this diagnostic bypasses adapter scaling; production is unchanged.",
            "Privileged physics measurements never become training inputs or targets.",
        ],
    }


def physics_snapshot(simulation):
    """Privileged quantities: returned only to the separate diagnostic files."""
    env = simulation.env.scene.env
    return {
        "qpos": env.sim.data.qpos.copy().tolist(),
        "qvel": env.sim.data.qvel.copy().tolist(),
        "objects": {name: {"position_m": env.sim.data.body_xpos[body].copy().tolist(),
                            "quaternion_wxyz": env.sim.data.body_xquat[body].copy().tolist()}
                    for name, body in sorted(env.obj_body_id.items())},
        "objects_of_interest": list(env.obj_of_interest),
    }


def reset_difference(left, right):
    if set(left["objects"]) != set(right["objects"]):
        return {"passed": False, "reason": "Object identities differ between resets"}

    def max_delta(a, b):
        if len(a) != len(b):
            return math.inf
        return max((abs(x - y) for x, y in zip(a, b, strict=True)), default=0.)

    differences = {"qpos": max_delta(left["qpos"], right["qpos"]),
                   "qvel": max_delta(left["qvel"], right["qvel"])}
    differences["object_position_m"] = max(
        max_delta(left["objects"][n]["position_m"], right["objects"][n]["position_m"])
        for n in left["objects"])
    differences["object_quaternion"] = max(
        min(max_delta(left["objects"][n]["quaternion_wxyz"],
                      right["objects"][n]["quaternion_wxyz"]),
            max_delta(left["objects"][n]["quaternion_wxyz"],
                      [-x for x in right["objects"][n]["quaternion_wxyz"]]))
        for n in left["objects"])
    return {"passed": all(v <= TOLERANCES["paired_initial_" + k]
                          for k, v in differences.items()), "maximum_differences": differences}


def save_observation(output, branch, index, result):
    directory = output / branch / f"state-{index:03d}"
    images = []
    for camera, image in zip(("agentview", "wrist"), result["images"], strict=True):
        path = directory / f"{camera}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        images.append({"path": str(path.relative_to(output)), "sha256": digest(path)})
    observation = {k: result[k] for k in
                   ("state", "instruction", "native_steps", "native_step_limit",
                    "gripper_command", "outcome", "done", "success", "executed")}
    observation["images"] = images
    write(directory / "observation.json", observation)
    return observation


def run_pair(prepared, output, simulation_class=None):
    if simulation_class is None:
        from ssr_opd.robot_sim import RobotSimulation
        simulation_class = RobotSimulation
    output = Path(output)
    config = prepared["configuration"]
    report = {"kind": prepared["kind"], "teacher_queries": 0, "student_updates": 0,
              "episodes_started": 0, "completed_macros": {}, "baseline_comparisons": [],
              "baseline_reproduced": False, "paired_reset_matched": False,
              "comparison_valid": False, "limitations": prepared["limitations"],
              "privileged_diagnostic_path": "diagnostic-only/physics.json"}
    physics = {"purpose": "Diagnostic only; forbidden as training or teacher inputs",
               "branches": {}}
    try:
        for branch in ("baseline", "requested_descent"):
            report["episodes_started"] += 1
            simulation = simulation_class(config["suite"], config["task_id"], 0,
                                          str(output / branch / "cameras.mp4"))
            physics["branches"][branch] = []
            report["completed_macros"][branch] = 0
            try:
                initial = simulation.result()
                if initial["native_steps"] != 0 or initial["native_step_limit"] != HORIZON:
                    raise ValueError("Unexpected simulator native horizon or initial step count")
                save_observation(output, branch, 0, initial)
                physics["branches"][branch].append(physics_snapshot(simulation))
                if branch == "baseline":
                    comparison = state_difference(initial, prepared["archived_states"][0])
                    report["baseline_comparisons"].append(comparison)
                    if not comparison["passed"]:
                        raise ValueError("Initial baseline state does not reproduce archive")
                else:
                    reset = reset_difference(physics["branches"]["baseline"][0],
                                             physics["branches"][branch][0])
                    physics["reset_comparison"] = reset
                    report["paired_reset_matched"] = reset["passed"]
                    if not reset["passed"]:
                        raise ValueError("Local paired resets differ; counterfactual not executed")
                for index, action in enumerate(prepared["plans"][branch]):
                    result = simulation.step(copy.deepcopy(action))
                    report["completed_macros"][branch] += 1
                    observation = save_observation(output, branch, index + 1, result)
                    write(output / branch / f"action-{index:03d}.json", action)
                    physics["branches"][branch].append(physics_snapshot(simulation))
                    if result["native_steps"] > HORIZON:
                        raise ValueError("Simulator exceeded fixed native budget")
                    if branch == "baseline":
                        comparison = state_difference(
                            result, prepared["archived_states"][index + 1])
                        report["baseline_comparisons"].append(comparison)
                        if not comparison["passed"]:
                            raise ValueError(f"Baseline differs from archive after macro {index}")
                    report.setdefault("final_observations", {})[branch] = observation
                    if result["done"] and index + 1 < MACROS:
                        raise ValueError("Episode ended before all five diagnostic macros")
                if branch == "baseline":
                    report["baseline_reproduced"] = True
            finally:
                simulation.close()
                write(output / "diagnostic-only/physics.json", physics)
        report["comparison_valid"] = True
        for branch, snapshots in physics["branches"].items():
            physics.setdefault("movement_measurements", {})[branch] = {
                name: {
                    "after_lift_minus_initial_xyz_cm": [100 * (x - y) for x, y in zip(
                        snapshots[5]["objects"][name]["position_m"],
                        snapshots[0]["objects"][name]["position_m"], strict=True)],
                    "after_lift_minus_before_lift_xyz_cm": [100 * (x - y) for x, y in zip(
                        snapshots[5]["objects"][name]["position_m"],
                        snapshots[4]["objects"][name]["position_m"], strict=True)],
                } for name in snapshots[0]["objects"]}
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        write(output / "diagnostic-only/physics.json", physics)
        write(output / "report.json", report)
    return report


def worker_environment(config):
    env = dict(os.environ)
    prefix = Path(config["simulator_python"]).absolute().parent.parent
    env.setdefault("LIBERO_CONFIG_PATH", str(prefix / "etc/libero"))
    env["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "LP_NUM_THREADS"):
        env[name] = "1"
    if platform.system() == "Darwin":
        for name in ("__EGL_VENDOR_LIBRARY_FILENAMES", "LIBGL_DRIVERS_PATH",
                     "LIBGL_ALWAYS_SOFTWARE", "GALLIUM_DRIVER"):
            env.pop(name, None)
    else:
        mesa = Path(env.get("LIBERO_MESA_DIR", str(prefix.parent / "mesa")))
        env["LD_LIBRARY_PATH"] = str(mesa / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(mesa / "share/glvnd/egl_vendor.d/50_mesa.json")
        env["LIBGL_DRIVERS_PATH"] = str(mesa / "lib/dri")
        env["GALLIUM_DRIVER"] = "llvmpipe"
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env.setdefault("XDG_RUNTIME_DIR", f"/tmp/ssr-opd-xdg-{os.getuid()}")
    env["PYTHONPATH"] = os.pathsep.join((config["pear_root"], str(ROOT / "src"),
                                        env.get("PYTHONPATH", "")))
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        prepared = read(args.worker)
        for entry in prepared["source_code"].values():
            if digest(entry["path"]) != entry["sha256"]:
                raise ValueError("Source changed after diagnostic preparation")
        report = run_pair(prepared, args.worker.parent)
        print(json.dumps({k: report[k] for k in
                          ("comparison_valid", "completed_macros", "teacher_queries",
                           "student_updates")}, indent=2))
        return 0 if report["comparison_valid"] else 1
    if not all((args.config, args.archive, args.output)):
        parser.error("--config, --archive and --output are required")
    prepared = prepare(read(args.config), args.archive)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output.resolve() / "manifest.json"
    write(manifest_path, prepared)
    if args.prepare_only:
        print(str(manifest_path))
        return 0
    with (args.output / "worker.log").open("w") as log:
        try:
            result = subprocess.run(
                [prepared["configuration"]["simulator_python"], str(Path(__file__).resolve()),
                 "--worker", str(manifest_path)],
                env=worker_environment(prepared["configuration"]), stdout=log,
                stderr=subprocess.STDOUT, timeout=900, check=False)
            return_code = result.returncode
        except subprocess.TimeoutExpired:
            write(args.output / "launch-error.json", {"error": "900-second worker timeout"})
            return_code = 1
    unchanged = all(digest(p) == h for p, h in prepared["source_files"].items())
    unchanged &= all(digest(v["path"]) == v["sha256"] for v in prepared["source_code"].values())
    write(args.output / "completion.json", {"return_code": return_code,
                                           "archive_and_source_unchanged": unchanged})
    print(str(args.output.resolve() / "report.json"))
    return return_code if unchanged else 1


if __name__ == "__main__":
    sys.exit(main())
