"""Measure a corrected robot candidate before authorizing another training run.

This performs evaluation only. It never updates weights or substitutes scripted
task-solving actions. Native gripper contract commands test the actuator only.
All pilot trials must come from the training split; final test starts stay unseen.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from ssr_opd.config import Config
from ssr_opd.experiment import evaluate
from ssr_opd.pear import PearLibero, PearTeacher
from ssr_opd.policy import Student
from ssr_opd.robotics_preflight import (
    model_state_sha256,
    sha256_file,
    validate_candidate_evidence,
    validate_initial_checkpoint,
    validate_preflight,
)
from ssr_opd.teacher_protocol import (
    configured_manifest,
    context_kwargs,
    observed_model_identity,
    protocol_sha256,
    sampling_kwargs,
    verify_protocol,
)
from ssr_opd.vlm import FrozenVLMEncoder, VLMObservationEnvironment


def controller_contract(config, trial):
    env = PearLibero(
        config.pear_root, config.simulator_python, config.suite, config.task_id,
        **({"action_contract": config.robot_action_contract}
           if config.robot_action_contract != "bounded" else {}),
    )
    measurements = []
    try:
        observation = env.reset(trial)
        for phase, request in (
            ("open", 1), ("hold_after_open", 0), ("close", -1), ("hold_after_close", 0),
        ):
            before = observation.context["gripper_command"]
            native_before = observation.context["native_steps"]
            action = np.zeros(7, dtype=np.float32)
            action[-1] = request
            observation, done, _ = env.step(action)
            after = observation.context["gripper_command"]
            gap = observation.context["state"]["gripper"]["width"]
            native = observation.context["native_steps"] - native_before
            expected = 1 if phase in ("open", "hold_after_open") else -1
            if (
                done or native < 1 or after != expected
                or (request == 0 and before != after)
                or not np.isfinite(gap) or not (gap > 6 if expected == 1 else gap < 1)
            ):
                raise ValueError(f"Native gripper contract failed during {phase}")
            measurements.append(dict(
                phase=phase, requested_gripper=request, gap_cm=gap,
                command_before=before, command_after=after, native_steps=native,
            ))
    finally:
        env.close()
    return dict(
        controller="pear.envs.libero.controller.MotionController", backend="native_libero",
        trial_id=trial, measurements=measurements,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--initial-checkpoint", required=True,
                        help="Exact saved candidate initialization before its first update")
    parser.add_argument("--conditioning", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trials", nargs="+", type=int)
    args = parser.parse_args()
    config = Config.load(args.config)
    trials = args.trials if args.trials is not None else config.train_trials[:5]
    if (
        len(trials) != 5 or len(set(trials)) != len(trials)
        or not set(trials) <= set(config.train_trials)
    ):
        raise ValueError("Predeclare exactly five unique training trial IDs for the pilot")
    # Fails before any model download, robot rollout or teacher query if the
    # offline candidate still ignores observations or uses the broken action head.
    verified = validate_candidate_evidence(config, args.checkpoint, args.conditioning)
    candidate_payload = Path(args.checkpoint).read_bytes()
    if hashlib.sha256(candidate_payload).hexdigest() != verified["checkpoint_sha256"]:
        raise ValueError("Candidate changed after offline verification")
    state = torch.load(io.BytesIO(candidate_payload), map_location="cpu", weights_only=True)
    initial_payload = Path(args.initial_checkpoint).read_bytes()
    initial = validate_initial_checkpoint(
        initial_payload, state, json.loads(Path(args.conditioning).read_text()),
    )
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh pilot output directory")
    output.mkdir(parents=True, exist_ok=True)
    bindings = {key: verified[key] for key in (
        "schema_version", "architecture", "config_sha256", "checkpoint_sha256", "source_sha256",
    )}
    artifacts = {}

    def save(name, evidence):
        path = output / f"{name}.json"
        path.write_text(json.dumps({**bindings, **evidence}, indent=2, allow_nan=False) + "\n")
        artifacts[name] = dict(path=path.name, sha256=sha256_file(path))

    candidate = output / "candidate.pt"
    shutil.copy2(args.checkpoint, candidate)
    if sha256_file(candidate) != bindings["checkpoint_sha256"]:
        raise ValueError("Candidate changed while copying; rerun verification")
    artifacts["checkpoint"] = dict(path=candidate.name, sha256=sha256_file(candidate))
    conditioning = output / "conditioning.json"
    shutil.copy2(args.conditioning, conditioning)
    artifacts["conditioning"] = dict(path=conditioning.name, sha256=sha256_file(conditioning))
    initial_path = output / "initial.pt"
    initial_path.write_bytes(initial_payload)
    artifacts["initial_checkpoint"] = dict(path=initial_path.name, sha256=sha256_file(initial_path))
    # Write and hash the plan before the first controller or task episode. Every
    # later result repeats this exact digest; no trial selection follows outcomes.
    save("pilot_plan", dict(
        kind="pear-vision-five-start-preflight-v2", prepared_before_pilots=True,
        trial_ids=trials, minimum_successes=4, student_action_selection="deterministic",
        initial_checkpoint_sha256=sha256_file(initial_path), training_updates=0,
        initial_baseline_rule="strict_success_count_gain",
    ))
    plan_sha256 = artifacts["pilot_plan"]["sha256"]
    save("controller_contract", controller_contract(config, trials[0]))
    torch.set_num_threads(1)
    student = Student(**state["model_spec"]).to(config.device)
    student.load_state_dict(state["model"])
    student.eval()
    encoder = FrozenVLMEncoder(
        config.vlm_model, config.vlm_revision, config.device, config.vlm_cache_dir,
        spatial_side=config.vlm_spatial_side,
        state_encoding=config.vlm_state_encoding,
        history_mode=config.vlm_history_mode, action_contract=config.robot_action_contract,
        **({"history_mode": config.vlm_history_mode}
           if config.vlm_history_mode != "none" else {}),
        **({"action_contract": config.robot_action_contract}
           if config.robot_action_contract != "bounded" else {}),
    )
    teacher = PearTeacher(
        config.teacher_url, config.teacher_model, config.pear_root,
        samples=config.teacher_samples, temperature=config.teacher_temperature,
        timeout=config.teacher_timeout_seconds, max_tokens=config.teacher_max_tokens,
        history_turns=config.teacher_history_turns,
        reasoning_effort=config.teacher_reasoning_effort,
        control_contract=config.teacher_control_contract,
        **sampling_kwargs(config),
        **context_kwargs(config),
    )
    try:
        teacher.healthcheck()
        expected_protocol = configured_manifest(config, require_explicit=True)
        verify_protocol(teacher.request_manifest, expected_protocol)
        save("teacher_protocol", dict(
            request_manifest=teacher.request_manifest,
            request_contract_sha256=protocol_sha256(teacher.request_manifest),
            observed_model_identity=observed_model_identity(teacher.manifest),
            runtime_attestation="not_proven_by_models_response",
        ))
        for role in ("initial_student", "teacher", "student"):
            actor = "teacher" if role == "teacher" else "student"
            evaluated = initial if role == "initial_student" else state
            student.load_state_dict(evaluated["model"], strict=True)
            student.eval()
            frozen_before = model_state_sha256(student.state_dict())
            raw = PearLibero(
                config.pear_root, config.simulator_python, config.suite, config.task_id,
                record_dir=str(output / f"{role}-video"),
                teacher_context_mode=config.teacher_context_mode,
                action_contract=config.robot_action_contract,
                **({"action_contract": config.robot_action_contract}
                   if config.robot_action_contract != "bounded" else {}),
            )
            env = VLMObservationEnvironment(raw, encoder)
            try:
                result = evaluate(
                    env, teacher, student, trials, config, actor=actor,
                    progress_callback=lambda **details: print(json.dumps(
                        dict(evaluation_role=role, **details)), flush=True),
                )
                frozen_after = model_state_sha256(student.state_dict())
                if frozen_after != frozen_before:
                    raise ValueError("Pilot changed frozen student weights")
                result.update(
                    pilot_plan_sha256=plan_sha256,
                    evaluated_checkpoint_sha256=(sha256_file(initial_path)
                                                 if role == "initial_student"
                                                 else bindings["checkpoint_sha256"]),
                    weights_before_sha256=frozen_before, weights_after_sha256=frozen_after,
                    training_updates=0, action_selection="deterministic",
                )
                save(f"{role}_pilot", result)
            finally:
                env.close()
            if result["aborted_episodes"] or (
                role != "initial_student" and result["successes"] < 4
            ):
                raise ValueError(f"{role} pilot failed; no long run is authorized")
    finally:
        teacher.close()
    report = output / "preflight.json"
    report.write_text(json.dumps({**bindings, "artifacts": artifacts}, indent=2) + "\n")
    checked = validate_preflight(config, report)
    print(json.dumps({"verified_preflight": str(report), **checked["verified_pilots"]}), flush=True)


if __name__ == "__main__":
    main()
