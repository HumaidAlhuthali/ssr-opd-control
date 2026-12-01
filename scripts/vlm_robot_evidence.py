#!/usr/bin/env python3
"""Small transfer checks and an explicitly requested actor-switching experiment.

The transfer tasks receive no training data. The handoff drill uses CPU student
inference while PEAR owns the4090; its own student-only control run is recorded
separately. It demonstrates dispatch mechanics, not calibrated recovery/admission.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

from ssr_opd.macro_handoff import MacroActionHandoff
from ssr_opd.pear import (
    PearLibero,
    PearTeacher,
    decode_macro_action,
    encode_action,
    extract_choice_action_text,
)
from ssr_opd.vlm import FrozenVLMEncoder

KIND = "base-vlm-transfer-and-controlled-handoff-v1"


def helpers(plan):
    path = Path(plan["base_code_root"]) / "scripts/vlm_distillation_experiment.py"
    spec = importlib.util.spec_from_file_location("_evidence_base", path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    return base


def check(plan):
    base = helpers(plan)
    if plan.get("kind") != KIND or plan.get("authorized") is not True:
        raise ValueError("Expected explicit bounded evidence plan")
    if plan["phase"] not in ("transfer", "handoff") or not 120 <= plan["wall_seconds"] <= 1800:
        raise ValueError("Unknown evidence phase/wall bound")
    if (base.sha(__file__) != plan["runner_sha256"]
            or base.source_hashes() != plan["base_source_sha256"]):
        raise ValueError("Evidence/source kernel changed")
    base.verify_files(plan["input_sha256"])
    for size, model in plan["models"].items():
        if (model["model_id"], model["revision"]) != base.MODELS[size]:
            raise ValueError("Unexpected base VLM")
        base.verify_files(model["asset_sha256"])
    return base


def make_encoder(plan, size, device, base):
    if device == "cuda":
        return base.encoder_for(plan["models"][size])
    model = plan["models"][size]
    encoder = FrozenVLMEncoder(model_id=model["path"], revision=model["revision"],
        device="cpu", spatial_side=16, state_encoding="continuous",
        history_mode="one_transition", action_contract="upstream")
    encoder.manifest["model_id"] = model["model_id"]
    return encoder


def episode(plan, output, deadline, base, encoder, head, checkpoint, *, suite, task, trial,
            teacher=None, intervene=False):
    horizon = 280 if suite == "libero_object" else 300
    env = PearLibero(pear_root=plan["pear_root"], simulator_python=plan["native_python"],
        suite=suite, task_id=task, timeout=min(120, base.remaining(deadline)),
        teacher_context_mode="one_transition", action_contract="upstream", record_dir=str(output))
    trace, success, done, handoff = [], False, False, None
    try:
        observation = env.reset(trial)
        if observation.context["native_step_limit"] != horizon:
            raise ValueError("Unexpected official native horizon")
        handoff = MacroActionHandoff(env, observation, initial_owner="student")
        for step in range(horizon):  # Each confirmed macro advances >=1 native step.
            base.remaining(deadline)
            boundary = plan.get("intervention_step", 2)
            if intervene and step in (boundary, boundary + 1):
                handoff.select_owner("teacher" if step == boundary else "student",
                    reason="prespecified TRAIN mechanism drill; not a learned risk trigger")
            actor = handoff.owner
            identity = base.sha(checkpoint) if actor == "student" else plan["teacher_identity"]
            ticket, current = handoff.issue_ticket(actor, policy_id=identity)
            turn = output / f"turn-{step:03d}"
            turn.mkdir()
            base.save(turn / "before.json", current.context)
            start = time.perf_counter()
            if actor == "student":
                feature = encoder.encode(current)
                with torch.inference_mode():
                    action = head.deterministic_action_tensor(torch.from_numpy(feature)[None])[0]
                command = encode_action(action.numpy(), clip=False)
                base.save_torch(turn / "features.pt", torch.from_numpy(feature))
            else:
                if teacher is None:
                    raise RuntimeError("Teacher authority selected without a teacher")
                payload = teacher.build_payload(current, 1)
                base.save(turn / "teacher-request.json", payload)
                teacher.client.timeout = min(580, base.remaining(deadline))
                response = teacher.client.post("chat/completions", json=payload)
                (turn / "teacher-response.bin").write_bytes(response.content)
                response.raise_for_status()
                body = response.json()
                choices = body.get("choices", [])
                if (body.get("model") != teacher.model or len(choices) != 1
                        or choices[0].get("index") != 0):
                    raise ValueError("Teacher handoff response identity/count mismatch")
                command = decode_macro_action(extract_choice_action_text(choices[0])[0])
            elapsed = time.perf_counter() - start
            base.save(turn / "action.json", dict(owner=actor, policy_id=identity,
                raw_macro=command, inference_seconds=elapsed,
                observation_sha256=ticket.observation_sha256))
            env.timeout = min(120, base.remaining(deadline))
            observation, done, success = handoff.dispatch(ticket, command)
            base.save(turn / "after.json", observation.context)
            trace.append(dict(step=step, owner=actor,
                              native_steps=observation.context["native_steps"],
                              success=success, inference_seconds=elapsed))
            if done:
                break
        if not done or (not success and observation.context["native_steps"] != horizon):
            raise RuntimeError("Incomplete episode, not a clean native-horizon failure")
        result = dict(suite=suite, task_id=task, trial_id=trial, success=success, complete=True,
            native_steps=observation.context["native_steps"], native_step_limit=horizon,
            macros=len(trace), student_macros=sum(r["owner"] == "student" for r in trace),
            teacher_macros=sum(r["owner"] == "teacher" for r in trace), trace=trace,
            intervention_prespecified=intervene, learned_trigger=False, qualified_for_handoff=False,
            checkpoint_sha256=base.sha(checkpoint))
        base.save(output / "summary.json", result)
        return result
    finally:
        if handoff is not None:
            base.save(output / "dispatch-events.json", handoff.events)
        env.close()


def transfer(plan, output, deadline, base):
    if plan["conditions"] != [["libero_goal", 0, 0], ["libero_goal", 7, 0]]:
        raise ValueError("Only the predeclared two zero-shot Goal tasks are allowed")
    base.gpu_idle()
    results = []
    for size, candidates in plan["checkpoints"].items():
        encoder = make_encoder(plan, size, "cuda", base)
        for objective, checkpoint in candidates.items():
            head, state = base.load_head(checkpoint, encoder)
            for suite, task, trial in plan["conditions"]:
                directory = output / f"{size}-{objective}-{suite}-{task}-trial{trial}"
                directory.mkdir()
                row = episode(plan, directory, deadline, base, encoder, head, checkpoint,
                              suite=suite, task=task, trial=trial)
                results.append(dict(size=size, objective=objective, **row))
        del encoder
        torch.cuda.empty_cache()
    return dict(phase="transfer", results=results, zero_shot_tasks=True,
                training_task="libero_object1 only", teacher_queries=0, optimizer_updates=0,
                task_count=2, starts_per_task=1, qualification_evidence=False)


def handoff(plan, output, deadline, base):
    if plan.get("trial_id") != 0 or plan.get("intervention_step") not in (2, 3):
        raise ValueError("Controlled handoff is TRAIN0 at explicit macro boundary2 or3")
    ready = json.loads(Path(plan["server_ready"]).read_text())
    deadline = min(deadline, ready["dispatch_deadline"])
    size, checkpoint = plan["size"], plan["checkpoint"]
    encoder = make_encoder(plan, size, "cpu", base)
    head, state = base.load_head(checkpoint, encoder)
    base.save(output / "runtime.json", dict(encoder_device="cpu", head_device="cpu",
        encoder_dtype=str(next(encoder.model.parameters()).dtype),
        cuda_initialized=torch.cuda.is_initialized(), differs_from_GPU_comparison=True,
        policy_parameters=(encoder.manifest["parameters"]
                           + sum(p.numel() for p in head.parameters())),
        source_sha256=base.source_hashes()))
    teacher = PearTeacher(base_url="http://127.0.0.1:8000/v1", model="pear-27b-nvfp4-550e58fc-low",
        pear_root=plan["pear_root"], samples=2, temperature=1., top_p=.95, top_k=-1,
        repetition_penalty=1., timeout=580, max_tokens=7000, reasoning_effort="xhigh",
        control_contract=True, enable_thinking=True, preserve_thinking=True,
        context_mode="one_transition", action_contract="upstream", thinking_token_budget=6000,
        tokenizer_snapshot=plan["tokenizer_snapshot"], tokenizer_python=plan["tokenizer_python"],
        context_limit=10240)
    results = []
    try:
        teacher.healthcheck()
        for intervene in (False, True):
            directory = output / ("controlled-handoff" if intervene else "cpu-student-control")
            directory.mkdir()
            results.append(episode(plan, directory, deadline, base, encoder, head, checkpoint,
                                   suite="libero_object", task=1, trial=0,
                                   teacher=teacher, intervene=intervene))
    finally:
        teacher.close()
    return dict(phase="handoff", results=results, qualification_evidence=False,
                learned_risk_trigger=False, scheduler_implemented=False, optimizer_updates=0,
                teacher_query_budget=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    base = check(plan)
    output = Path(args.output).absolute()
    if args.worker:
        torch.set_num_threads(1)
        torch.manual_seed(7)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        try:
            summary = globals()[plan["phase"]](plan, output, args.deadline, base)
            check(plan)
            base.save(output / "summary.json", dict(kind=KIND, **summary,
                      completed_epoch=time.time(), no_cloud=True))
        except BaseException as exc:
            base.save(output / "error.json", dict(type=type(exc).__name__, message=str(exc)))
            raise
        return
    output.mkdir(parents=True, exist_ok=False)
    base.save(output / "plan.json", plan)
    start = time.time()
    deadline = start + plan["wall_seconds"]
    process, error = None, None

    def stop(*_):
        raise InterruptedError("Evidence supervisor stopped")

    signal.signal(signal.SIGTERM, stop)
    try:
        with (output / "worker.log").open("xb") as log:
            process = subprocess.Popen([sys.executable, __file__, "--plan",
                str(output / "plan.json"), "--output", str(output), "--worker",
                "--deadline", str(deadline - 20)], stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        base.save(output / "started.json", dict(started_epoch=start, deadline_epoch=deadline,
                  supervisor_pid=os.getpid(), worker_pid=process.pid))
        process.wait(timeout=max(1, deadline - time.time() - 5))
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        if process is not None:
            for sig, wait in ((signal.SIGTERM, 3), (signal.SIGKILL, 2)):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=wait)
                except subprocess.TimeoutExpired:
                    pass
        base.save(output / "closed.json", dict(closed_epoch=time.time(), error=error,
                  worker_exit=process.returncode if process else None, deadline_epoch=deadline))
    if error or process.returncode:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
