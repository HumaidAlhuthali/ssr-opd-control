#!/usr/bin/env python3
"""Small native PEAR trajectory collector; no student fitting or cloud calls.

Teacher rollout states are demonstrations. Only the first boundary after an
archived student prefix is student-visited data. Every requested draw is saved;
the first draw controls the robot, and a rejected pair stops the episode.
"""
from __future__ import annotations

import argparse
import json
import shutil
import signal
import time
from pathlib import Path

from pear_recovery_probe import module, physical, request
from teacher_reasoning_quality import reasoning_quality
from tokenizers import Tokenizer

from ssr_opd.pear import (
    ARM,
    PearLibero,
    PearTeacher,
    decode_macro_action,
    extract_choice_action_text,
)
from ssr_opd.transition_history import PRIOR_KEY


def history_entry(before, action, after):
    """Only measured robot state and actual executed commands, never object poses."""
    # Three decimals keep a full twelve-step ledger inside the exact prompt gate.
    # Original, unrounded commands and observations remain in the turn files.
    def vector(state):
        return [round(float(state["arm"][k]), 3) for k in ARM] + [
            round(float(state["gripper"]["width"]), 3)]
    return [before["native_steps"], vector(action), vector(after["state"]),
            after["gripper_command"]]


class HistoryTeacher(PearTeacher):
    def __init__(self, *args, ledger_turns=12, prior_reasoning_tokens=0,
                 orientation_reference=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.ledger_turns, self.ledger = ledger_turns, []
        self.prior_reasoning_tokens = prior_reasoning_tokens
        self.prior_reasoning = ""
        self.prior_reasoning_action = None
        self.orientation_reference = orientation_reference
        self.reasoning_tokenizer = (Tokenizer.from_file(
            str(Path(kwargs["tokenizer_snapshot"])/"tokenizer.json"))
            if prior_reasoning_tokens else None)

    def build_payload(self, observation, samples):
        payload = super().build_payload(observation, samples)
        if self.orientation_reference:
            payload["messages"][0]["content"] += (
                "\nRobot kinematic reference: the normal downward gripper pose has roll "
                "approximately +pi or -pi and pitch near zero. These two roll signs at pi "
                "represent the same orientation. Gripper gaps are measured in centimeters; "
                "the empty, fully closed limit is near zero centimeters.")
        if self.ledger and self.ledger_turns:
            text = ("\nConfirmed transitions, oldest first, rounded to 3 decimals. Each row: "
                    "[native_step_before, executed_action, measured_state_after, "
                    "actuator_command]. "
                    "Each action/state vector is [x,y,z,roll,pitch,yaw,gripper]; XYZ in cm, "
                    "angles in radians, state gripper in cm; action gripper is a signed command. "
                    "These measurements do not assert grasp or task success:\n"
                    + json.dumps(self.ledger[-self.ledger_turns:], separators=(",", ":")))
            payload["messages"][-1]["content"].append(dict(type="text", text=text))
        prior = observation.context.get(PRIOR_KEY) or {}
        if (self.prior_reasoning and self.prior_reasoning_tokens
                and prior.get("actor") == "teacher"
                and prior.get("executed_action") == self.prior_reasoning_action):
            tokens = self.reasoning_tokenizer.encode(
                self.prior_reasoning, add_special_tokens=False).ids
            excerpt = self.reasoning_tokenizer.decode(tokens[-self.prior_reasoning_tokens:])
            for message in payload["messages"]:
                if message["role"] == "assistant":
                    message["reasoning_content"] = (
                        "[Tail of prior PEAR reasoning; earlier text omitted.]\n" + excerpt)
        self.prompt_budget.validate(payload)
        return payload


def reuse_pair(source, teacher, current, turn, tokenizer, base):
    """Reuse both original draws only after exact input/settings verification."""
    source = Path(source)
    saved = json.loads((source/"before.json").read_text())
    payload = json.loads((source/"request.json").read_text())
    if (physical(current.context) != physical(saved)
            or teacher.build_payload(current, 2) != payload):
        raise ValueError("Saved pair does not match this exact teacher input/settings")
    body = json.loads((source/"response.bin").read_bytes())
    quality = reasoning_quality(body, payload,
        lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids))
    actions = [decode_macro_action(extract_choice_action_text(c)[0]) for c in body["choices"]]
    for name in ("request.json", "response.bin", "http.json", "actions.json"):
        shutil.copyfile(source/name, turn/name)
    base.save(turn/"quality.json", quality)
    base.save(turn/"reused-pair.json", dict(source=str(source), fresh_teacher_queries=0,
        reason="Exact cached teacher input and both original action draws reused"))
    return (actions[0], payload, body, (source/"response.bin").read_bytes(),
            dict(elapsed_seconds=0), quality)


def run_episode(plan, case, output, deadline, base, tokenizer, guard):
    deadline = min(deadline, time.time() + plan.get("episode_wall_seconds", 3600))
    env = PearLibero(pear_root=plan["pear_root"], simulator_python=plan["native_python"],
        suite="libero_object", task_id=case["task_id"], timeout=120,
        teacher_context_mode="one_transition", action_contract="upstream", record_dir=str(output),
        fresh_starts=plan.get("fresh_starts"), native_step_limit=plan.get("native_step_limit"))
    teacher = HistoryTeacher(base_url="http://127.0.0.1:8000/v1",
        model="pear-27b-nvfp4-550e58fc-low", pear_root=plan["pear_root"], samples=2,
        temperature=plan["temperature"], top_p=.95, top_k=-1, repetition_penalty=1.,
        timeout=600, max_tokens=plan.get("max_tokens", 7000),
        reasoning_effort=plan["reasoning_effort"],
        control_contract=True, enable_thinking=True, preserve_thinking=True,
        thinking_token_budget=plan.get("thinking_token_budget", 6000),
        context_mode="one_transition",
        student_history_mode="one_transition", action_contract="upstream",
        tokenizer_snapshot=plan["tokenizer_snapshot"], tokenizer_python=plan["tokenizer_python"],
        context_limit=plan.get("context_limit", 10240), ledger_turns=plan["ledger_turns"],
        prior_reasoning_tokens=plan.get("prior_reasoning_tokens", 0),
        orientation_reference=plan.get("orientation_reference", False))
    trace, prefix, success, done, reason = [], 0, False, False, "macro_limit"
    current = None
    try:
        teacher.healthcheck()
        current = env.reset(case["trial_id"])
        if case.get("student_prefix"):
            source = Path(case["student_prefix"])
            for turn in sorted(source.parent.glob("turn-*")):
                if turn.name >= source.name:
                    break
                before = json.loads((turn/"before.json").read_text())
                action = json.loads((turn/"action.json").read_text())["raw_macro"]
                if physical(current.context) != physical(before):
                    raise ValueError("Student prefix did not replay exactly")
                previous = current.context
                current, done, success = env.step_macro_with_actor(action, actor="student")
                teacher.ledger.append(history_entry(previous, action, current.context))
                prefix += 1
                if done:
                    raise ValueError("Student prefix ended before boundary")
            target = json.loads((source/"before.json").read_text())
            if physical(current.context) != physical(target):
                raise ValueError("Wrong student boundary")
            base.save(output/"prefix-proof.json", dict(
                exact_physical_state_and_cameras=True, source=str(source),
                source_checkpoint=case.get("source_checkpoint"), student_macros=prefix,
                teacher_actions_during_prefix=0))
        for i in range(plan["max_macros"]):
            base.remaining(deadline)
            turn = output/f"turn-{i:03d}"
            turn.mkdir()
            before = current.context
            base.save(turn/"before.json", before)
            cached = Path(case["reuse_episode"])/turn.name if case.get("reuse_episode") else None
            if cached and (cached/"response.bin").exists():
                command, payload, body, raw, http, quality = reuse_pair(
                    cached, teacher, current, turn, tokenizer, base)
            else:
                command, payload, body, raw, http, quality = request(
                    teacher, current, 2, turn, deadline, tokenizer, base, guard)
            origin = "student_boundary" if prefix and i == 0 else "teacher_rollout"
            if not quality["eligible"]:
                reason = "rejected_teacher_pair"
                trace.append(dict(turn=i, origin=origin, eligible=False,
                                  native_steps=before["native_steps"]))
                break
            current, done, success = env.step_macro_with_actor(command, actor="teacher")
            message = body["choices"][0]["message"]
            teacher.prior_reasoning = (message.get("reasoning")
                                       or message.get("reasoning_content", ""))
            teacher.prior_reasoning_action = command
            teacher.ledger.append(history_entry(before, command, current.context))
            base.save(turn/"after.json", current.context)
            trace.append(dict(turn=i, origin=origin, eligible=True,
                native_steps=current.context["native_steps"], success=success,
                reasoning_tokens=[c["retokenized_reasoning_tokens"] for c in quality["choices"]],
                seconds=http["elapsed_seconds"]))
            base.save(output/f"progress-{i:03d}.json", trace[-1])
            if done:
                reason = "native_success" if success else "native_horizon"
                break
    except Exception as exc:
        reason = ("episode_time_limit" if time.time() >= deadline - 10
                  else type(exc).__name__ + ": " + str(exc))
        base.save(output/"error.json", dict(error=reason))
    finally:
        teacher.close()
        env.close()
    result = dict(case=case, success=success, complete=done, stop_reason=reason,
                  clean=bool(trace) and all(t["eligible"] for t in trace),
                  native_steps=current.context["native_steps"] if current else None,
                  student_prefix_macros=prefix,
                  accepted_states=sum(t["eligible"] for t in trace), trace=trace)
    base.save(output/"summary.json", result)
    return result


def apply_continuation_request(plan, output):
    """Explicit optional sidecar resumes only the same clean, timed-out episode.

    Every cached action pair still passes reuse_pair's exact observation and
    full teacher-payload check. Successful or native-horizon episodes are never
    rewritten as continuations.
    """
    sidecar = Path(output).with_suffix(".continuation.json")
    if not sidecar.exists():
        return
    requested = json.loads(sidecar.read_text())
    known = {case["name"] for case in plan["cases"]}
    if set(requested) - known:
        raise ValueError("Continuation names do not match requested cases")
    for case in plan["cases"]:
        if case["name"] not in requested:
            continue
        source = Path(requested[case["name"]])
        saved = json.loads((source/"summary.json").read_text())
        if (not saved["clean"] or saved["complete"] or saved["success"]
                or saved["stop_reason"] != "episode_time_limit"):
            raise ValueError("Only clean time-limited episodes may resume")
        for key in ("task_id", "trial_id", "student_prefix", "source_checkpoint"):
            if not case.get(key) == saved["case"].get(key):
                raise ValueError("Continuation changed source: " + key)
        if not case.get("source_checkpoint") or saved["student_prefix_macros"] < 2:
            raise ValueError("Continuation requires a verified student prefix")
        case["reuse_episode"] = str(source)
        case["continued_after_wall_limit"] = True
    plan["continuation_request"] = str(sidecar)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    apply_continuation_request(plan, args.output)
    base = module(Path(plan["base_code_root"])/"scripts/vlm_distillation_experiment.py", "_base")
    ready = json.loads(Path(plan["server_ready"]).read_text())
    deadline = min(time.time()+plan["wall_seconds"], ready["dispatch_deadline"]-15)
    tokenizer = Tokenizer.from_file(str(Path(plan["tokenizer_snapshot"])/"tokenizer.json"))
    # The current per-choice guard also accepts complete numeric action lists.
    # The parallel punctuation-only screen can flag those as false cutoffs.
    guard = None
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    base.save(output/"plan.json", plan)

    def stop(*_):
        raise TimeoutError("Bounded collection stopped")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGALRM, stop)
    results = []
    for case in plan["cases"]:
        directory = output/case["name"]
        directory.mkdir()
        result = run_episode(plan, case, directory, deadline, base, tokenizer, guard)
        results.append(result)
        if len(results) == 1 and plan.get("first_case_is_pilot") and not result["success"]:
            break
        if result["stop_reason"] not in (
                "native_success", "native_horizon", "macro_limit", "rejected_teacher_pair",
                "episode_time_limit"):
            break
    base.save(output/"summary.json", dict(results=results, optimizer_updates=0,
        teacher_profile={k:plan[k] for k in ("temperature", "reasoning_effort", "ledger_turns")},
        completed_epoch=time.time()))


if __name__ == "__main__":
    main()
