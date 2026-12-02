#!/usr/bin/env python3
"""Label archived student-controlled states, then refine with replay and a control.

No teacher action is executed. Each loss receives labels from its own frozen
parent's rollout. This is a short correction round, not a benchmark harness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import torch
from collect_pear_trajectories import HistoryTeacher, history_entry
from pear_recovery_probe import module, request
from simple_opd_train import load_portable_checkpoint, save_portable_checkpoint, train_head
from simple_vlm_experiment import save, teacher_sample_tensor
from tokenizers import Tokenizer

from ssr_opd.types import Observation


def interleave_episode_arms(arms):
    """Give each loss a turn before a slow query can exhaust the shared lease."""
    queues = []
    for arm in arms:
        selection = json.loads(Path(arm["selection"]).read_text())
        remaining, queue = arm["max_new_states"], []
        for index, episode in enumerate(selection["episodes"]):
            count = len(episode["selected"])
            if count < 3 or count > remaining:
                continue
            queue.append(dict(arm, episode_indices=[index], max_new_states=count))
            remaining -= count
        queues.append(queue)
    return [queue[i] for i in range(max(map(len, queues), default=0))
            for queue in queues if i < len(queue)]


def collect_selected(plan, output, base, tokenizer, ready):
    """Label ensemble-selected multi-episode states; leave cumulative fitting separate."""
    deadline = min(time.time()+plan["wall_seconds"], ready["dispatch_deadline"]-15)
    results = []
    scheduled = interleave_episode_arms(plan["arms"])
    save(output/"query-order.json", scheduled)
    for arm in scheduled:
        parent, checkpoint = load_portable_checkpoint(Path(arm["checkpoint"]))
        policy_sha = hashlib.sha256(Path(arm["checkpoint"]).read_bytes()).hexdigest()
        selection = json.loads(Path(arm["selection"]).read_text())
        accepted_total = 0
        for episode_index, episode_selection in enumerate(selection["episodes"]):
            if episode_index not in arm["episode_indices"]:
                continue
            if not episode_selection["selected"] or accepted_total >= arm["max_new_states"]:
                continue
            if arm["max_new_states"]-accepted_total < 3:
                break  # Do not consume a new episode for just one or two arbitrary states.
            if len(episode_selection["selected"]) < 3:
                # Report a coverage shortfall instead of querying stuck frames.
                continue
            trajectory = Path(episode_selection["trajectory"])
            episode = json.loads((trajectory/"summary.json").read_text())
            if (not episode["complete"] or episode["success"] or episode["teacher_calls"] != 0
                    or episode["case"]["trial_id"] not in range(2, 10)
                    or episode["case"]["task_id"] != plan["task_id"]
                    or Path(episode["arm"]["checkpoint"]) != Path(arm["checkpoint"])):
                raise ValueError("Need a failing student-only TRAIN2–9 rollout of this parent")
            selected = {s["turn"]:s for s in episode_selection["selected"]}
            directory = output/arm["objective"]/episode["case"]["name"]
            directory.mkdir(parents=True)
            teacher = HistoryTeacher(base_url="http://127.0.0.1:8000/v1",
                model="pear-27b-nvfp4-550e58fc-low", pear_root=plan["pear_root"], samples=2,
                temperature=.3, top_p=.95, top_k=-1, repetition_penalty=1., timeout=600,
                max_tokens=6400, reasoning_effort="medium", control_contract=True,
                enable_thinking=True, preserve_thinking=True, thinking_token_budget=6000,
                context_mode="one_transition", student_history_mode="one_transition",
                action_contract="upstream", tokenizer_snapshot=plan["tokenizer_snapshot"],
                tokenizer_python=plan["tokenizer_python"], context_limit=12288,
                ledger_turns=12, prior_reasoning_tokens=512,
                orientation_reference=plan.get("orientation_reference", False))
            attempts, error = [], None
            try:
                for turn in sorted(trajectory.glob("turn-*")):
                    before = json.loads((turn/"before.json").read_text())
                    action = json.loads((turn/"action.json").read_text())
                    after = json.loads((turn/"after.json").read_text())
                    if action["owner"] != "student":
                        raise ValueError("Nonstudent action in query trajectory")
                    if turn.name in selected:
                        features = torch.load(turn/"features.pt", weights_only=True)
                        with torch.no_grad():
                            proposal = parent.deterministic_action_tensor(features[None])[0]
                        torch.testing.assert_close(proposal,
                            teacher_sample_tensor([action["raw_macro"]])[0], atol=1e-6, rtol=1e-5)
                        target = directory/turn.name
                        target.mkdir()
                        save(target/"before.json", before)
                        save(target/"after.json", after)  # The archived STUDENT action's outcome.
                        shutil.copyfile(turn/"features.pt", target/"features.pt")
                        save(target/"source.json", dict(trajectory=str(trajectory), turn=str(turn),
                            policy_checkpoint=arm["checkpoint"], policy_sha256=policy_sha,
                            executed_student_action=action["raw_macro"], teacher_actions_executed=0,
                            query_selection=selected[turn.name]))
                        attempts.append(dict(turn=turn.name, eligible=None,
                                             query_selection=selected[turn.name]))
                        _, _, _, _, _, quality = request(teacher,
                            Observation(np.empty(0, dtype=np.float32), before), 2,
                            target, deadline, tokenizer, base, None, execute_first=False)
                        attempts[-1]["eligible"] = quality["eligible"]
                        if not quality["eligible"]:
                            error = "rejected_teacher_pair; skipped remaining episode queries"
                            break
                        accepted_total += 1
                        if accepted_total >= arm["max_new_states"]:
                            break
                    teacher.ledger.append(history_entry(before, action["raw_macro"], after))
                    if len(attempts) == len(selected):
                        break
            except (TimeoutError, httpx.TimeoutException) as exc:
                error = str(exc)
            finally:
                teacher.close()
            result = dict(case=episode["case"], objective=arm["objective"],
                source_policy_sha256=policy_sha, directory=str(directory), attempts=attempts,
                accepted_states=sum(a["eligible"] is True for a in attempts), error=error,
                success=False, clean=error is None, teacher_actions_executed=0,
                encoder_manifest=checkpoint["encoder_manifest"])
            save(directory/"summary.json", result)
            results.append(result)
            print(json.dumps({k:v for k,v in result.items()
                              if k not in ("attempts", "encoder_manifest")}), flush=True)
            if time.time() >= deadline-15:
                break
    save(output/"summary.json", dict(results=results, training_updates=0,
        teacher_actions_executed=0, completed_epoch=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan, output = json.loads(Path(args.plan).read_text()), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    save(output/"plan.json", plan)
    torch.set_num_threads(4)
    base = module(Path(plan["base_code_root"])/"scripts/vlm_distillation_experiment.py", "_base")
    tokenizer = Tokenizer.from_file(str(Path(plan["tokenizer_snapshot"])/"tokenizer.json"))
    ready = json.loads(Path(plan["server_ready"]).read_text())
    deadline = min(time.time()+plan["wall_seconds"], ready["dispatch_deadline"]-15)

    def stop(*_):
        raise TimeoutError("Correction labeling deadline")

    signal.signal(signal.SIGALRM, stop)
    signal.signal(signal.SIGTERM, stop)
    if plan.get("collect_only"):
        collect_selected(plan, output, base, tokenizer, ready)
        return
    results = []
    for arm in plan["arms"]:
        directory = output/arm["objective"]
        directory.mkdir()
        parent, checkpoint = load_portable_checkpoint(Path(arm["checkpoint"]))
        trajectory = Path(arm["trajectory"])
        episode = json.loads((trajectory/"summary.json").read_text())
        if not episode["complete"] or episode["teacher_calls"] != 0:
            raise ValueError("Need a completed, teacher-disabled parent rollout")
        if Path(episode["arm"]["checkpoint"]) != Path(arm["checkpoint"]):
            raise ValueError("Rollout is not from the declared parent")
        original = torch.load(checkpoint["training_features"],
                              map_location="cpu", weights_only=True)
        indices = checkpoint["training_indices"]
        x, y, valid = (original[k][indices] for k in ("features", "targets", "valid"))
        rows = [original["rows"][i] for i in indices]
        if original["encoder_manifest"] != checkpoint["encoder_manifest"]:
            raise ValueError("Replay feature schema differs")
        policy_sha = hashlib.sha256(Path(arm["checkpoint"]).read_bytes()).hexdigest()
        teacher = HistoryTeacher(base_url="http://127.0.0.1:8000/v1",
            model="pear-27b-nvfp4-550e58fc-low", pear_root=plan["pear_root"], samples=2,
            temperature=.3, top_p=.95, top_k=-1, repetition_penalty=1., timeout=600,
            max_tokens=6400, reasoning_effort="medium", control_contract=True,
            enable_thinking=True, preserve_thinking=True, thinking_token_budget=6000,
            context_mode="one_transition", student_history_mode="one_transition",
            action_contract="upstream", tokenizer_snapshot=plan["tokenizer_snapshot"],
            tokenizer_python=plan["tokenizer_python"], context_limit=12288,
            ledger_turns=12, prior_reasoning_tokens=512)
        new_x, new_y, new_rows, attempts = [], [], [], []
        error = None
        try:
            for turn in sorted(trajectory.glob("turn-*")):
                before = json.loads((turn/"before.json").read_text())
                action = json.loads((turn/"action.json").read_text())
                after = json.loads((turn/"after.json").read_text())
                if action["owner"] != "student":
                    raise ValueError("Teacher-controlled state in student-only trajectory")
                if turn.name in arm["turns"]:
                    features = torch.load(turn/"features.pt", weights_only=True)
                    with torch.no_grad():
                        proposal = parent.deterministic_action_tensor(features[None])[0]
                    torch.testing.assert_close(proposal,
                        teacher_sample_tensor([action["raw_macro"]])[0], atol=1e-6, rtol=1e-5)
                    target = directory/turn.name
                    target.mkdir()
                    save(target/"before.json", before)
                    shutil.copyfile(turn/"features.pt", target/"features.pt")
                    save(target/"source.json", dict(trajectory=str(trajectory), turn=str(turn),
                        policy_checkpoint=arm["checkpoint"], policy_sha256=policy_sha,
                        executed_student_action=action["raw_macro"], teacher_actions_executed=0))
                    attempts.append(dict(turn=turn.name, eligible=None))
                    _, _, _, _, _, quality = request(teacher,
                        Observation(np.empty(0, dtype=np.float32), before), 2,
                        target, deadline, tokenizer, base, None, execute_first=False)
                    attempts[-1]["eligible"] = quality["eligible"]
                    if quality["eligible"]:
                        commands = json.loads((target/"actions.json").read_text())["samples"]
                        new_x.append(features)
                        new_y.append(teacher_sample_tensor(commands))
                        new_rows.append(dict(directory=str(target), origin="student_on_policy",
                            source_policy_sha256=policy_sha, source_checkpoint=arm["checkpoint"],
                            task_id=episode["case"]["task_id"],
                            trial_id=episode["case"]["trial_id"],
                            group=arm["objective"]+"-own-policy"))
                teacher.ledger.append(history_entry(before, action["raw_macro"], after))
                if len(attempts) == len(arm["turns"]):
                    break
        except (TimeoutError, httpx.TimeoutException) as exc:
            error = str(exc)
        finally:
            teacher.close()
        save(directory/"labels.json", dict(attempts=attempts, accepted=len(new_x),
            source_policy_sha256=policy_sha, rule=arm["selection_rule"], error=error))
        if not new_x:
            results.append(dict(objective=arm["objective"], status="no eligible corrections"))
            continue
        new_valid = torch.ones(len(new_x), 2, dtype=torch.bool)
        if arm.get("target_samples", 2) == 1:
            new_valid[:, 1] = False
        elif arm.get("target_samples", 2) != 2:
            raise ValueError("Use one first-draw point target or both distribution samples")
        combined = dict(features=torch.cat([x, torch.stack(new_x)]),
                        targets=torch.cat([y, torch.stack(new_y)]),
                        valid=torch.cat([valid, new_valid]),
                        rows=rows+new_rows, encoder_manifest=checkpoint["encoder_manifest"],
                        encoder_device=checkpoint["encoder_device"])
        torch.save(combined, directory/"features.pt")
        for name, data in (("own-policy", combined),
                           ("replay-control", dict(features=x, targets=y, valid=valid, rows=rows))):
            fitted, losses = train_head(features=data["features"], targets=data["targets"],
                valid=data["valid"], encoder_manifest=checkpoint["encoder_manifest"],
                objective=arm["objective"], parent_head=parent, updates=plan["updates"])
            path = directory/name/"checkpoint.pt"
            save_portable_checkpoint(path, fitted, checkpoint["encoder_manifest"],
                label_count=len(data["rows"]), round_name=name, objective=arm["objective"],
                extra=dict(training_rows=data["rows"],
                    training_features=str(directory/"features.pt"),
                    training_indices=list(range(len(data["rows"]))),
                    encoder_device=checkpoint["encoder_device"],
                    parent_checkpoint=arm["checkpoint"],
                    parent_sha256=policy_sha, updates=plan["updates"], fresh_adam=True,
                    target_samples=arm.get("target_samples", 2),
                    new_own_policy_states=len(new_x) if name=="own-policy" else 0))
            result = dict(objective=arm["objective"], arm=name, checkpoint=str(path),
                states=len(data["rows"]), teacher_samples_used=int(data["valid"].sum()),
                new_teacher_samples_requested=2*len(attempts),
                new_teacher_samples_accepted=2*len(new_x),
                initial_loss=losses[0], final_loss=losses[-1])
            save(path.parent/"training.json", dict(**result, losses=losses))
            results.append(result)
    save(output/"summary.json", results)


if __name__ == "__main__":
    # This command trains CPU heads. Recent PyTorch Adam also checks accelerator
    # streams for CPU parameters; isolate the process from PEAR's full GPU.
    # Re-exec before main so no observations or teacher requests are duplicated.
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        os.execve(sys.executable, [sys.executable, *sys.argv],
                  dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    main()
