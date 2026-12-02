#!/usr/bin/env python3
"""One bounded no-thinking PEAR episode; diagnostic only, no training labels."""
import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
from collect_pear_trajectories import HistoryTeacher, history_entry
from pear_recovery_probe import physical
from simple_vlm_experiment import save

from ssr_opd.pear import PearLibero, decode_macro_action, extract_choice_action_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan, out = json.loads(Path(args.plan).read_text()), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "plan.json", plan)
    ready = json.loads(Path(plan["server_ready"]).read_text())
    started = time.time()
    deadline = min(started + 180, ready["dispatch_deadline"] - 15)

    def stop(*_):
        raise TimeoutError("Three-minute no-thinking diagnostic limit")

    signal.signal(signal.SIGALRM, stop)
    signal.signal(signal.SIGTERM, stop)
    signal.setitimer(signal.ITIMER_REAL, max(.01, deadline - time.time()))
    env, teacher, current = None, None, None
    trace, requests, done, success, error = [], [], False, False, None
    try:
        env = PearLibero(pear_root=plan["pear_root"], simulator_python=plan["native_python"],
            suite="libero_object", task_id=0, timeout=60, teacher_context_mode="one_transition",
            action_contract="upstream", record_dir=str(out))
        teacher = HistoryTeacher(base_url="http://127.0.0.1:8000/v1",
            model="pear-27b-nvfp4-550e58fc-low", pear_root=plan["pear_root"], samples=2,
            temperature=.3, top_p=.95, top_k=-1, repetition_penalty=1., timeout=60,
            max_tokens=6400, reasoning_effort="medium", control_contract=True,
            enable_thinking=False, preserve_thinking=False, thinking_token_budget=None,
            context_mode="one_transition", student_history_mode="one_transition",
            action_contract="upstream", tokenizer_snapshot=plan["tokenizer_snapshot"],
            tokenizer_python=plan["tokenizer_python"], context_limit=12288,
            ledger_turns=12, prior_reasoning_tokens=0)
        current = env.reset(0)
        reference = json.loads(Path(plan["reference_initial_observation"]).read_text())
        if physical(current.context) != physical(reference):
            raise ValueError("Initial native state/cameras differ from the medium demonstration")
        for index in range(280):
            turn = out / f"turn-{index:03d}"
            turn.mkdir()
            before = current.context
            save(turn / "before.json", before)
            payload = teacher.build_payload(current, 1)
            save(turn / "request.json", payload)
            teacher.client.timeout = max(.01, min(60, deadline - time.time() - 3))
            start = time.perf_counter()
            response = teacher.client.post("chat/completions", json=payload)
            elapsed = time.perf_counter() - start
            (turn / "response.bin").write_bytes(response.content)
            requests.append(dict(turn=index, seconds=elapsed, status_code=response.status_code))
            response.raise_for_status()
            body = response.json()
            if body.get("model") != teacher.model or len(body.get("choices", [])) != 1:
                raise ValueError("Unexpected teacher response identity/count")
            choice = body["choices"][0]
            message = choice["message"]
            reported = (body.get("usage", {}).get("completion_tokens_details") or {}).get(
                "reasoning_tokens")
            requests[-1]["reasoning_tokens"] = reported
            content = message.get("content") or ""
            if (choice.get("finish_reason") != "stop"
                    or message.get("reasoning") or message.get("reasoning_content")
                    or reported not in (0, None) or "<think>" in content or "</think>" in content):
                raise ValueError("No-thinking request returned reasoning or an incomplete action")
            action = decode_macro_action(extract_choice_action_text(choice)[0])
            save(turn / "action.json", dict(owner="teacher", raw_macro=action))
            current, done, success = env.step_macro_with_actor(action, actor="teacher")
            teacher.ledger.append(history_entry(before, action, current.context))
            save(turn / "after.json", current.context)
            trace.append(dict(turn=index, native_steps=current.context["native_steps"],
                success=success, request_seconds=elapsed, reasoning_tokens=reported,
                reasoning_text_present=False, completion_tokens=body.get("usage", {}).get(
                    "completion_tokens")))
            save(out / f"progress-{index:03d}.json", trace[-1])
            if done:
                break
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if teacher is not None:
            teacher.close()
        if env is not None:
            env.close()
    times = [x["seconds"] for x in requests]
    result = dict(task="Object0", trial_id=0, enable_thinking=False, temperature=.3,
        ledger_turns=12, samples_per_request=1, native_horizon=280, success=success,
        complete=done, native_steps=current.context["native_steps"] if current else 0,
        error=error, optimizer_updates=0, training_labels_generated=0, trace=trace,
        completed_requests=requests,
        all_reported_zero_reasoning=bool(requests) and all(
            x.get("reasoning_tokens") == 0 for x in requests),
        elapsed_seconds=time.time()-started,
        median_request_seconds=float(np.median(times)) if times else None,
        total_request_seconds=sum(times),
        interpretation=("One diagnostic episode; a timeout is not a completed native failure. "
            "Existing reasoning runs differ in sample count and other settings, "
            "so this is not a controlled four-way benchmark."))
    save(out / "summary.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "trace"}), flush=True)


if __name__ == "__main__":
    main()
