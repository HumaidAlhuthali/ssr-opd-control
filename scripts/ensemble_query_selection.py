#!/usr/bin/env python3
"""EnsembleDAgger-inspired TRAIN query selection; no VLM or teacher calls.

Between-head variance estimates epistemic uncertainty, not exact information gain
or a calibrated Bayesian posterior. Within-head mixture variance is logged only.
Reference: Menda et al., https://arxiv.org/abs/1807.08364
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from simple_opd_train import save_portable_checkpoint, train_head
from simple_vlm_experiment import save


@torch.no_grad()
def ensemble_scores(heads, features):
    means, probabilities, within = [], [], []
    for head in heads:
        head.eval()  # Disable dropout/jitter: only independent fits provide variance.
        grip, mixture, mu, sigma = head.parameters_for(features)
        gp = grip.softmax(-1)
        weights = gp[:, :, None] * mixture.softmax(-1)
        mean = (weights[..., None] * mu).sum((1, 2))
        means.append(mean)
        probabilities.append(gp)
        within.append((weights[..., None] * (
            sigma.square() + (mu-mean[:, None, None]).square())).sum((1, 2)))
    variance = torch.stack(means).var(0, unbiased=True)
    grip_variance = torch.stack(probabilities).var(0, unbiased=True)
    # Dimensionless ranking: average normalized XYZ variance + gripper-probability variance.
    score = variance[:, :3].mean(-1) + grip_variance.mean(-1)
    return dict(epistemic_score=score.tolist(),
        epistemic_xyz_variance_cm2=(variance[:, :3]*400).tolist(),
        epistemic_gripper_probability_variance=grip_variance.tolist(),
        within_head_xyz_variance_cm2=(torch.stack(within).mean(0)[:, :3]*400).tolist())


def phases(commands):
    """Proprioceptive/action heuristics, not privileged object-state labels."""
    close = next((i for i, a in enumerate(commands) if a["gripper"]["width"] < 0), None)
    descent = next((i for i, a in enumerate(commands)
                    if a["arm"]["z"] < -2 and (close is None or i <= close)), None)
    result = []
    for i in range(len(commands)):
        if close is not None and i == close:
            result.append("pre-close")
        elif close is not None and i > close:
            result.append("post-close")
        elif descent is not None and i >= max(0, descent-1):
            result.append("pre-descent")
        else:
            result.append("approach")
    return result


def select_diverse(rows, count=4):
    """Highest score in each available phase, then fill by uncertainty; no stuck duplicates."""
    if not 3 <= count <= 5:
        raise ValueError("Select 3–5 states per failed training episode")
    ranked = sorted(rows, key=lambda r: (-r["epistemic_score"], r["turn"]))
    selected = []

    def distinct(row):
        for prior in selected:
            if abs(row["native_steps"]-prior["native_steps"]) < 4:
                return False
            # Identical proprioception at stuck states is not diverse coverage.
            d = sum((a-b)**2 for a, b in zip(row["xyz_cm"], prior["xyz_cm"], strict=True))
            if d < .25 and abs(row["gripper_width_cm"]-prior["gripper_width_cm"]) < .2:
                return False
        return True

    for phase in ("approach", "pre-descent", "pre-close", "post-close"):
        candidates = [r for r in ranked if r["phase"] == phase and distinct(r)]
        if candidates and len(selected) < count:
            selected.append(candidates[0])
    for row in ranked:
        if len(selected) >= count:
            break
        if distinct(row):
            selected.append(row)
    return sorted(selected, key=lambda r: r["turn"])


def run(plan, output):
    data = torch.load(plan["features"], map_location="cpu", weights_only=True)
    indices = plan["training_indices"]
    if any(data["rows"][i]["trial_id"] not in range(10) for i in indices):
        raise ValueError("Ensemble fitting is TRAIN-only")
    x, y, valid = (data[k][indices] for k in ("features", "targets", "valid"))
    known = {hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in x}
    if plan["objective"] == "mse":
        valid = valid.clone()
        valid[:, 1:] = False
    start, heads, members = time.perf_counter(), [], []
    for seed in (101, 211, 307, 401, 503):
        # Bootstrap m-out-of-n: 80% sample count, with replacement. Save actual membership.
        generator = torch.Generator().manual_seed(seed)
        subset = torch.randint(len(x), (max(2, math.ceil(.8*len(x))),), generator=generator)
        head, losses = train_head(features=x[subset], targets=y[subset], valid=valid[subset],
            encoder_manifest=data["encoder_manifest"], objective=plan["objective"],
            updates=plan.get("updates", 200), seed=seed, **plan.get("training", {}))
        path = output/f"head-{seed}.pt"
        save_portable_checkpoint(path, head, data["encoder_manifest"], label_count=len(subset),
            round_name="query-ensemble", objective=plan["objective"],
            extra=dict(seed=seed, training_indices=[indices[i] for i in subset.tolist()]))
        heads.append(head)
        members.append(dict(seed=seed, indices=subset.tolist(), final_loss=losses[-1]))
    fit_seconds = time.perf_counter()-start
    episodes = []
    for source in plan["trajectories"]:
        root = Path(source)
        episode = json.loads((root/"summary.json").read_text())
        if (episode["case"]["trial_id"] not in range(2, 10)
                or episode["case"]["task_id"] != plan["task_id"] or episode["teacher_calls"] != 0
                or not episode["complete"]):
            raise ValueError("Query selection requires complete student-only target-task TRAIN2–9")
        if episode["success"]:
            episodes.append(dict(trajectory=source, skipped="native_success", selected=[]))
            continue
        turns = sorted(root.glob("turn-*"))
        actions = [json.loads((t/"action.json").read_text())["raw_macro"] for t in turns]
        labels = phases(actions)
        features = torch.stack([torch.load(t/"features.pt", weights_only=True) for t in turns])
        scores = ensemble_scores(heads, features)
        rows = []
        for i, turn in enumerate(turns):
            before = json.loads((turn/"before.json").read_text())
            rows.append(dict(turn=turn.name, phase=labels[i], native_steps=before["native_steps"],
                xyz_cm=[before["state"]["arm"][k] for k in ("x", "y", "z")],
                gripper_width_cm=before["state"]["gripper"]["width"],
                already_labeled=hashlib.sha256(features[i].numpy().tobytes()).hexdigest() in known,
                **{k:v[i] for k, v in scores.items()}))
        selected = select_diverse([r for r in rows if not r["already_labeled"]],
                                  plan.get("states_per_episode", 4))
        selected_turns = {r["turn"] for r in selected}
        known.update(hashlib.sha256(features[i].numpy().tobytes()).hexdigest()
                     for i, turn in enumerate(turns) if turn.name in selected_turns)
        episodes.append(dict(trajectory=source, case=episode["case"],
            checkpoint=episode["arm"]["checkpoint"], telemetry=rows, selected=selected))
    result = dict(episodes=episodes, members=members, fit_seconds=fit_seconds,
        teacher_queries=0, vlm_calls=0, selected_states=sum(len(e["selected"]) for e in episodes),
        estimator="Between independently bootstrapped heads: variance of distribution means",
        ranking="mean(normalized XYZ variance) + mean(gripper probability variance)",
        coverage="Action-based phase heuristics; >=4 native steps and distinct proprioception",
        limitation="Uncalibrated epistemic proxy; not exact mutual information or safety guarantee",
        reference="https://arxiv.org/abs/1807.08364")
    save(output/"selection.json", result)
    return result


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        os.execve(sys.executable, [sys.executable, *sys.argv],
                  dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(Path(args.plan).read_text())
    save(output/"plan.json", plan)
    run(plan, output)
