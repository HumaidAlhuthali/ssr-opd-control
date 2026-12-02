#!/usr/bin/env python3
"""Short native student / adaptive PEAR checks and genuine student-state labeling."""
from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

import torch
from collect_pear_trajectories import HistoryTeacher, history_entry
from pear_recovery_probe import module, request
from simple_handoff import SimpleAdaptiveHandoff, SimpleHandoffConfig
from simple_opd_train import load_portable_checkpoint
from simple_vlm_experiment import encoder_for, save
from tokenizers import Tokenizer

from ssr_opd.pear import PearLibero, encode_action
from ssr_opd.vlm_comparison import ConditionalMacroHead


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan, output = json.loads(Path(args.plan).read_text()), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    save(output/"plan.json", plan)
    base = module(Path(plan["base_code_root"])/"scripts/vlm_distillation_experiment.py", "_base")
    tokenizer = Tokenizer.from_file(str(Path(plan["tokenizer_snapshot"])/"tokenizer.json"))
    encoder = encoder_for(plan)
    save(output/"encoder.json", encoder.manifest)
    checkpoint = torch.load(plan["checkpoint"], map_location="cpu", weights_only=True)
    if checkpoint.get("kind") == "simple-base-vlm-opd-checkpoint-v1":
        head, checkpoint = load_portable_checkpoint(Path(plan["checkpoint"]))
    else:
        head = ConditionalMacroHead(**checkpoint["spec"])
        head.load_state_dict(checkpoint["model"], strict=True)
        head.eval()
    if encoder.manifest != checkpoint["encoder_manifest"]:
        raise ValueError("Student encoder differs from checkpoint")
    data = torch.load(plan["training_features"], map_location="cpu", weights_only=True)
    reference = data["features"][plan["training_indices"]]
    ready = json.loads(Path(plan["server_ready"]).read_text())
    deadline = min(time.time()+plan["wall_seconds"], ready["dispatch_deadline"]-15)

    def stop(*_):
        raise TimeoutError("Bounded live check stopped")

    signal.signal(signal.SIGALRM, stop)
    signal.signal(signal.SIGTERM, stop)
    results = []
    for case in plan["cases"]:
        episode_deadline = min(deadline, time.time()+plan.get("episode_wall_seconds", 1200))
        directory = output/case["name"]
        directory.mkdir()
        config = SimpleHandoffConfig(**{**plan["handoff"], "mode":case["mode"]})
        gate = SimpleAdaptiveHandoff(head, reference, config)
        env = PearLibero(pear_root=plan["pear_root"], simulator_python=plan["native_python"],
            suite="libero_object", task_id=case["task_id"], timeout=120,
            teacher_context_mode="one_transition", action_contract="upstream",
            record_dir=str(directory))
        teacher = HistoryTeacher(base_url="http://127.0.0.1:8000/v1",
            model="pear-27b-nvfp4-550e58fc-low", pear_root=plan["pear_root"], samples=2,
            temperature=.3, top_p=.95, top_k=-1, repetition_penalty=1., timeout=600,
            max_tokens=plan.get("max_tokens", 7000),
            reasoning_effort=plan.get("reasoning_effort", "low"), control_contract=True,
            enable_thinking=True, preserve_thinking=True,
            thinking_token_budget=plan.get("thinking_token_budget", 6000),
            context_mode="one_transition", student_history_mode="one_transition",
            action_contract="upstream", tokenizer_snapshot=plan["tokenizer_snapshot"],
            tokenizer_python=plan["tokenizer_python"],
            context_limit=plan.get("context_limit", 10240), ledger_turns=12,
            prior_reasoning_tokens=plan.get("prior_reasoning_tokens", 0),
            orientation_reference=plan.get("orientation_reference", False))
        success, done, clean, labels, failure = False, False, True, 0, None
        current = None
        try:
            current = env.reset(case["trial_id"])
            for index in range(280):
                base.remaining(episode_deadline)
                turn = directory/f"turn-{index:03d}"
                turn.mkdir()
                before = current.context
                save(turn/"before.json", before)
                start = time.perf_counter()
                features = torch.from_numpy(encoder.encode(current))
                encoder_ms = (time.perf_counter()-start)*1000
                torch.save(features, turn/"features.pt")
                owner, reason, proposal, unc, ood, student_ms = gate.choose_actor(features, before)
                teacher_ms = 0.
                label = case.get("label_student", False) and labels < case.get("label_budget", 20)
                command = encode_action(proposal.numpy(), clip=False)
                if owner == "teacher" or label:
                    teacher_start = time.perf_counter()
                    samples = 2 if label else plan.get("handoff_samples", 1)
                    labels += 1
                    actual, _, _, _, http, quality = request(
                        teacher, current, samples, turn, episode_deadline, tokenizer, base, None,
                        execute_first=owner == "teacher")
                    teacher_ms = (time.perf_counter()-teacher_start)*1000
                    if not quality["eligible"]:
                        clean = False
                        if owner == "teacher":
                            failure = "rejected_teacher_pair"
                            break
                    if owner == "teacher":
                        command = actual
                save(turn/"action.json", dict(owner=owner, raw_macro=command,
                                              reason=reason, label_only=label))
                current, done, success = env.step_macro_with_actor(command, actor=owner)
                if owner == "teacher":
                    response = json.loads((turn/"response.bin").read_bytes())
                    message = response["choices"][0]["message"]
                    teacher.prior_reasoning = (message.get("reasoning")
                                               or message.get("reasoning_content", ""))
                    teacher.prior_reasoning_action = command
                else:
                    teacher.prior_reasoning = ""
                    teacher.prior_reasoning_action = None
                teacher.ledger.append(history_entry(before, command, current.context))
                save(turn/"after.json", current.context)
                gate.record_step(native_steps_before=before["native_steps"], owner=owner,
                    reason=reason, uncertainty=unc, ood_ratio=ood,
                    student_ms=encoder_ms+student_ms, teacher_ms=teacher_ms,
                    executed_gripper_sign=command["gripper"]["width"])
                if done:
                    break
        except Exception as exc:
            failure = type(exc).__name__+": "+str(exc)
            clean = False
        finally:
            env.close()
            teacher.close()
        result = gate.episode_summary(success, current.context["native_steps"] if current else 0)
        result.update(case=case, clean=clean, complete=done, error=failure,
                      label_requests=labels, label_only=case.get("label_student", False),
                      handoff_samples_per_request=plan.get("handoff_samples", 1))
        save(directory/"summary.json", result)
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k != "steps"}), flush=True)
        if failure and failure != "rejected_teacher_pair":
            break
    save(output/"summary.json", results)


if __name__ == "__main__":
    main()
