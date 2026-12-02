#!/usr/bin/env python3
"""Encode clean PEAR trajectories, fit matched losses, and run small native checks."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from simple_opd_train import load_portable_checkpoint, save_portable_checkpoint, train_head

from ssr_opd.pear import PearLibero, decode_action, encode_action
from ssr_opd.types import Observation
from ssr_opd.vlm import FrozenVLMEncoder


class CanonicalHistoryEncoder(FrozenVLMEncoder):
    """Encode signed gripper semantics consistently across teacher and student."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.manifest["history_gripper_encoding"] = "sign_close_hold_open"

    def encode(self, observation):
        features = super().encode(observation)
        # The last eight values are previous XYZ/RPY/grip plus the history mask.
        # PEAR often emits +/-1 and the student +/-8: both actuate identically.
        features[-2] = np.sign(features[-2])
        return features


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def encoder_for(plan):
    model = plan["model"]
    cls = CanonicalHistoryEncoder if plan.get("canonical_gripper_history") else FrozenVLMEncoder
    encoder = cls(model_id=model["path"], revision=model["revision"],
        device=plan.get("device", "cpu"), spatial_side=16, state_encoding="continuous",
        history_mode="one_transition", action_contract="upstream")
    encoder.manifest["model_id"] = model["model_id"]
    return encoder


def teacher_sample_tensor(commands):
    """Normalize validated archived macros through the same live action codec."""
    return torch.from_numpy(np.stack([
        decode_action("```json\n" + json.dumps(action) + "\n```")
        for action in commands
    ]))


def encode(plan, output):
    encoder = encoder_for(plan)
    features, targets, rows = [], [], []
    for group in plan["episodes"]:
        root = Path(group["path"])
        summary = json.loads((root/"summary.json").read_text())
        if group.get("require_clean_success", True) and not (
                summary.get("success") and summary.get("clean")):
            raise ValueError("Requested demonstration was not a clean native success: "+str(root))
        for turn in sorted(root.glob("turn-*")):
            if not (turn/"after.json").exists() or not (turn/"quality.json").exists():
                continue
            quality = json.loads((turn/"quality.json").read_text())
            if not quality["eligible"]:
                continue
            commands = json.loads((turn/"actions.json").read_text())["samples"]
            if len(commands) != 2:
                raise ValueError("Two actual PEAR draws per state required")
            observation = Observation(np.empty(0, dtype=np.float32),
                                      json.loads((turn/"before.json").read_text()))
            x = torch.from_numpy(encoder.encode(observation))
            y = teacher_sample_tensor(commands)
            features.append(x)
            targets.append(y)
            origin = group["origin"]
            if origin == "recovery":
                origin = "student_boundary" if turn.name == "turn-000" else "teacher_rollout"
            rows.append(dict(directory=str(turn), origin=origin, group=group["name"],
                             task_id=summary["case"]["task_id"],
                             trial_id=summary["case"]["trial_id"]))
            print(json.dumps(dict(encoded=len(rows), source=str(turn))), flush=True)
    if not features:
        raise ValueError("No eligible states")
    torch.save(dict(features=torch.stack(features), targets=torch.stack(targets),
                    valid=torch.ones(len(rows), 2, dtype=torch.bool), rows=rows,
                    encoder_manifest=encoder.manifest, encoder_device=plan.get("device", "cpu")),
               output/"features.pt")
    save(output/"summary.json", dict(states=len(rows), rows=rows))


def fit(plan, output):
    data = torch.load(plan["features"], map_location="cpu", weights_only=True)
    summary = []
    for objective in ("mse", "forward_kl"):
        parent = None
        for budget in plan["budgets"]:
            indices = budget["indices"]
            if len(indices) != len(set(indices)):
                raise ValueError("Duplicate indices change state weighting")
            x, y, v = (data[k][indices] for k in ("features", "targets", "valid"))
            start = time.perf_counter()
            head, losses = train_head(features=x, targets=y, valid=v,
                encoder_manifest=data["encoder_manifest"], objective=objective,
                updates=budget["updates"], lr=budget.get("lr", 3e-4),
                semantic_gain=.3, parent_head=parent, seed=7)
            path = output/objective/budget["name"]/"checkpoint.pt"
            sources = [data["rows"][i] for i in indices]
            save_portable_checkpoint(path, head, data["encoder_manifest"], label_count=len(indices),
                round_name=budget["name"], objective=objective,
                extra=dict(training_rows=sources, training_features=str(plan["features"]),
                           training_indices=indices, updates=budget["updates"], seed=7,
                           encoder_device=data["encoder_device"], fresh_adam=True))
            result = dict(objective=objective, budget=budget["name"], states=len(indices),
                initial_loss=losses[0], final_loss=losses[-1],
                seconds=time.perf_counter()-start, checkpoint=str(path),
                origin_counts={k:sum(r["origin"] == k for r in sources)
                               for k in sorted({r["origin"] for r in sources})})
            save(path.parent/"training.json", dict(**result, losses=losses))
            summary.append(result)
            parent = head
    save(output/"summary.json", summary)


def evaluate(plan, output):
    encoder = encoder_for(plan)
    results = []
    for arm in plan["arms"]:
        head, checkpoint = load_portable_checkpoint(Path(arm["checkpoint"]))
        if encoder.manifest != checkpoint["encoder_manifest"]:
            raise ValueError("Checkpoint and live encoder differ")
        if checkpoint["encoder_device"] != plan.get("device", "cpu"):
            raise ValueError("Use the same encoder precision/backend for this small comparison")
        for case in plan["cases"]:
            directory = output/arm["name"]/case["name"]
            directory.mkdir(parents=True)
            env = PearLibero(pear_root=plan["pear_root"], simulator_python=plan["native_python"],
                suite="libero_object", task_id=case["task_id"], timeout=120,
                teacher_context_mode="one_transition", action_contract="upstream",
                record_dir=str(directory))
            success, done, trace = False, False, []
            try:
                current = env.reset(case["trial_id"])
                for step in range(280):
                    turn = directory/f"turn-{step:03d}"
                    turn.mkdir()
                    save(turn/"before.json", current.context)
                    start = time.perf_counter()
                    features = torch.from_numpy(encoder.encode(current))
                    with torch.no_grad():
                        action = head.deterministic_action_tensor(features[None])[0]
                    command = encode_action(action.numpy(), clip=False)
                    elapsed = time.perf_counter()-start
                    torch.save(features, turn/"features.pt")
                    save(turn/"action.json", dict(owner="student", raw_macro=command,
                                                  inference_seconds=elapsed))
                    current, done, success = env.step_macro_with_actor(command, actor="student")
                    save(turn/"after.json", current.context)
                    trace.append(dict(step=step, native_steps=current.context["native_steps"],
                                      success=success, inference_seconds=elapsed))
                    if done:
                        break
                result = dict(arm=arm, case=case, success=success, complete=done,
                              native_steps=current.context["native_steps"], teacher_calls=0,
                              trace=trace)
                save(directory/"summary.json", result)
                results.append(result)
                print(json.dumps({k:v for k,v in result.items() if k != "trace"}), flush=True)
            finally:
                env.close()
    save(output/"summary.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("encode", "fit", "evaluate"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan, output = json.loads(Path(args.plan).read_text()), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    save(output/"plan.json", plan)
    {"encode":encode, "fit":fit, "evaluate":evaluate}[args.mode](plan, output)


if __name__ == "__main__":
    # The fit command is CPU-only; keep Adam's accelerator checks away from
    # the separate PEAR server. Encoding/evaluation retain their selected device.
    if sys.argv[1:2] == ["fit"] and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        os.execve(sys.executable, [sys.executable, *sys.argv],
                  dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    main()
