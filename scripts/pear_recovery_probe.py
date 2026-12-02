#!/usr/bin/env python3
"""Continue an exactly replayed failing TRAIN prefix with real PEAR.

The first request has two draws; choice zero is always executed, without outcome
selection. Later teacher-visited states are diagnostics, never mislabeled OPD.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import signal
import time
from pathlib import Path

import numpy as np
from teacher_reasoning_quality import reasoning_quality
from tokenizers import Tokenizer

from ssr_opd.observation_archive import make_teacher_evidence, save_labeled_observation
from ssr_opd.pear import (
    PearLibero,
    PearTeacher,
    decode_action,
    decode_macro_action,
    extract_choice_action_text,
)
from ssr_opd.teacher_prompt_budget import ASSET_SHA256
from ssr_opd.teacher_protocol import protocol_sha256
from ssr_opd.transition_history import EPISODE_KEY
from ssr_opd.types import TeacherTarget


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def physical(context):
    return {k: context[k] for k in ("instruction", "images", "state", "native_steps",
                                   "native_step_limit", "gripper_command")}


def request(teacher, observation, n, directory, deadline, tokenizer, base, peer_guard,
            *, execute_first=True):
    payload = teacher.build_payload(observation, n)
    base.save(directory/"request.json", payload)
    seconds = min(600, base.remaining(deadline)-10)
    if seconds <= 0:
        raise TimeoutError("No request budget remains")
    teacher.client.timeout = seconds
    base.save(directory/"started.json", dict(started_epoch=time.time(), samples=n))
    signal.setitimer(signal.ITIMER_REAL, seconds)
    start = time.time()
    try:
        response = teacher.client.post("chat/completions", json=payload)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    (directory/"response.bin").write_bytes(response.content)
    http = dict(status_code=response.status_code, elapsed_seconds=time.time()-start)
    base.save(directory/"http.json", http)
    response.raise_for_status()
    body = response.json()
    choices = body.get("choices", [])
    if (body.get("model") != teacher.model or len(choices) != n
            or [c.get("index") for c in choices] != list(range(n))):
        raise ValueError("Teacher identity or sample count differs")
    quality = reasoning_quality(body, payload,
        lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids))
    try:
        actions = [decode_macro_action(extract_choice_action_text(c)[0]) for c in choices]
    except ValueError as exc:
        actions = []
        quality["eligible"] = False
        quality["flags"].append("invalid_or_incomplete_action: " + str(exc))
    if peer_guard is not None:
        quality["parallel_screen"] = peer_guard.check_teacher_response(
            body, thinking_token_budget=payload["thinking_token_budget"],
            require_gripper_sign_agreement=False)
        quality["eligible"] &= quality["parallel_screen"]["acceptable"]
    base.save(directory/"quality.json", quality)
    base.save(directory/"actions.json", dict(samples=actions,
        executed_index=0 if execute_first else None,
        choice_rule=("Choice zero proposed for execution, subject to quality gate"
                     if execute_first else "Labels only; student retains control")))
    return actions[0] if actions else None, payload, body, response.content, http, quality


def run_case(plan, directory, deadline, temperature, base, rounds, tokenizer, peer_guard):
    selection = plan["selection"]
    uid, source_obs, source_after, source_action, parent = rounds.verified_state(base, selection)
    if json.loads((Path(selection["turn_dir"]).parent/"summary.json").read_text())["success"]:
        raise ValueError("A genuinely failing source is required")
    env = PearLibero(pear_root=plan["pear_root"], simulator_python=plan["native_python"],
        suite="libero_object", task_id=1, timeout=120, teacher_context_mode="one_transition",
        action_contract="upstream", record_dir=str(directory))
    teacher = PearTeacher(base_url="http://127.0.0.1:8000/v1",
        model="pear-27b-nvfp4-550e58fc-low", pear_root=plan["pear_root"],
        samples=2, temperature=temperature, top_p=.95, top_k=-1, repetition_penalty=1.,
        timeout=600, max_tokens=7000, reasoning_effort="xhigh", control_contract=True,
        enable_thinking=True, preserve_thinking=True, thinking_token_budget=6000,
        context_mode="one_transition", student_history_mode="one_transition",
        action_contract="upstream", tokenizer_snapshot=plan["tokenizer_snapshot"],
        tokenizer_python=plan["tokenizer_python"], context_limit=10240)
    trace, done, success, prefix_count = [], False, False, 0
    try:
        teacher.healthcheck()
        base.save(directory/"teacher-protocol.json", teacher.request_manifest)
        current = env.reset(selection["trial_id"])
        source = Path(selection["turn_dir"])
        for turn in sorted(source.parent.glob("turn-*")):
            if turn.name >= source.name:
                break
            base.remaining(deadline)
            before = json.loads((turn/"before.json").read_text())
            action = json.loads((turn/"action.json").read_text())
            if physical(current.context) != physical(before):
                raise ValueError("Archived student prefix did not replay exactly")
            current, done, success = env.step_macro_with_actor(action["raw_macro"], actor="student")
            prefix_count += 1
            if done:
                raise ValueError("Prefix ended before the selected failure boundary")
        if physical(current.context) != physical(source_obs.context):
            raise ValueError("Teacher start differs from actual student failure state")
        base.save(directory/"prefix-proof.json", dict(exact_cameras_and_measured_state=True,
            source_selection=selection, prefix_student_actions=prefix_count,
            source_observation_sha256=base.sha(source/"before.json")))
        for index in range(plan["max_teacher_macros"]):
            base.remaining(deadline)
            turn = directory/f"teacher-{index:03d}"
            turn.mkdir()
            base.save(turn/"before.json", current.context)
            observation = source_obs if index == 0 else current
            if index == 0:
                actual = teacher.build_payload(current, 2)
                archived = teacher.build_payload(source_obs, 2)
                if actual["messages"] != archived["messages"]:
                    raise ValueError("Replayed teacher-visible input differs from archived input")
            command, payload, body, raw, http, quality = request(
                teacher, observation, 2 if index == 0 else 1, turn, deadline,
                tokenizer, base, peer_guard)
            if index == 0:
                eligible = quality["eligible"]
                base.save(turn/"training-eligibility.json", dict(eligible=eligible,
                    origin="student_visited_failure_boundary",
                    later_continuation_states_are_not_on_policy_labels=True))
                if eligible:
                    values = np.stack([decode_action(extract_choice_action_text(c)[0])
                                       for c in body["choices"]])
                    evidence = make_teacher_evidence(uid, source_obs, payload, raw, http,
                        teacher.request_manifest,
                        dict(system=teacher.template, environment=teacher.environment),
                        dict(variant="failure-boundary-recovery", temperature=temperature))
                    meta = dict(behavior="student", policy_version=parent["updates"],
                        iteration=1, episode_id=source_obs.context[EPISODE_KEY],
                        trial_id=selection["trial_id"], step=int(source.name.split("-")[-1]),
                        suite="libero_object", task_id=1, teacher_model=teacher.model,
                        teacher_samples=2, teacher_temperature=temperature,
                        teacher_context_mode="one_transition",
                        teacher_context_sha256=protocol_sha256(teacher.request_manifest),
                        robot_action_contract="upstream",
                        executed_action=source_action["normalized"],
                        action_selection="deterministic",
                        native_steps_after=source_after["native_steps"],
                        teacher_request_id=body.get("id"))
                    save_labeled_observation(directory/"initial-label", uid, source_obs,
                        TeacherTarget("samples", values), meta, teacher_evidence=evidence)
            # Capped actions may execute in this diagnostic, but are quarantined
            # from training. Native outcomes and quality eligibility stay separate.
            current, done, success = env.step_macro_with_actor(command, actor="teacher")
            base.save(turn/"after.json", current.context)
            trace.append(dict(index=index, action=command,
                native_steps=current.context["native_steps"],
                success=success, reasoning_eligible=quality["eligible"],
                request_seconds=http["elapsed_seconds"]))
            base.save(directory/f"progress-{index:03d}.json", trace)
            if done:
                break
        result = dict(temperature=temperature, source_selection=selection, success=success,
            complete=done, truncated=not done, native_steps=current.context["native_steps"],
            native_step_limit=280, teacher_macros=len(trace), student_prefix_macros=prefix_count,
            trace=trace, exact_native_prefix=True, optimizer_updates=0,
            teacher_continuation_is_not_student_only_success=True)
        base.save(directory/"summary.json", result)
        return result
    finally:
        teacher.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    base = module(Path(plan["base_code_root"])/"scripts/vlm_distillation_experiment.py", "_base")
    if (base.sha(__file__) != plan["runner_sha256"]
            or base.source_hashes() != plan["base_source_sha256"]
            or plan["temperatures"] != [.3, 1.0] or plan["max_teacher_macros"] != 24):
        raise ValueError("Pinned bounded temperature comparison required")
    base.verify_files(plan["input_sha256"])
    ready = json.loads(Path(plan["server_ready"]).read_text())
    deadline = min(time.time()+plan["wall_seconds"], ready["dispatch_deadline"]-15)
    tokenizer_path = Path(plan["tokenizer_snapshot"])/"tokenizer.json"
    if base.sha(tokenizer_path) != ASSET_SHA256["tokenizer.json"]:
        raise ValueError("Unpinned reasoning tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rounds = module(plan["round_runner"], "_rounds")
    peer_guard = module(plan["parallel_guard"], "_peer_guard")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    base.save(output/"plan.json", plan)

    def stop(*_):
        raise TimeoutError("Bounded teacher recovery stopped")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGALRM, stop)
    try:
        results = []
        for temperature in plan["temperatures"]:
            directory = output/f"temperature-{temperature:.1f}"
            directory.mkdir()
            results.append(run_case(plan, directory, deadline, temperature,
                                    base, rounds, tokenizer, peer_guard))
        base.save(output/"summary.json", dict(results=results, optimizer_updates=0,
            completion_epoch=time.time(), no_cloud=True))
    except BaseException as exc:
        base.save(output/"error.json", dict(type=type(exc).__name__, message=str(exc)))
        raise


if __name__ == "__main__":
    main()
