"""Record a frozen numerical-baseline student in native LIBERO physics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from ssr_opd.policy import Student
from ssr_opd.simple_libero import FEATURE_SCHEMA, TASKS, SimpleLibero


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pear-root", required=True)
    parser.add_argument("--simulator-python", required=True)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--trial", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.trial < 10:
        raise ValueError("Demonstrations use training starts; held-out evaluation is separate")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Use an empty recording directory")
    checkpoint = Path(args.checkpoint).resolve()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (state.get("kind") != "controlled_privileged_state_libero_opd"
            or state["config"].get("feature_schema") != FEATURE_SCHEMA
            or args.task not in state["config"]["tasks"]):
        raise ValueError("Checkpoint does not match this numerical baseline task/schema")
    torch.set_num_threads(1)
    student = Student(**state["model_spec"])
    student.load_state_dict(state["model"], strict=True)
    student.eval()
    records = []
    env = SimpleLibero(args.pear_root, args.simulator_python, task=args.task,
                       record_dir=str(output), include_images=True)
    try:
        observation = env.reset(args.trial)
        done = success = False
        for macro in range(220):
            action, uncertainty = student.act(observation.features, deterministic=True)
            native_before = observation.context["native_steps"]
            observation, done, success = env.step_with_actor(action, actor="student")
            if observation.context.get("executed_actor") != "student":
                raise ValueError("Recording dispatched an unexpected actor")
            records.append(dict(macro=macro, actor="student", action=action.tolist(),
                                uncertainty=uncertainty, native_before=native_before,
                                native_after=observation.context["native_steps"]))
            if done:
                break
        result = dict(kind="frozen_student_native_libero_demonstration",
                      task=args.task, task_contract=TASKS[args.task], trial=args.trial,
                      split="training_demo_not_qualification", teacher_queries=0,
                      teacher_executed_moves=0, student_executed_moves=len(records),
                      checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(
                          checkpoint.read_bytes()).hexdigest(),
                      updates=state["updates"], labels=state["labels"],
                      success=bool(success), completed=bool(done), truncated=not done,
                      native_success=observation.context["native_success"], steps=records)
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({key: value for key, value in result.items() if key != "steps"}))
    finally:
        env.close()


if __name__ == "__main__":
    main()
