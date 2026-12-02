#!/usr/bin/env python3
"""Choose which student-visited states to send to PEAR. Drop-in for ensemble_query_selection.py:
same plan keys and the same selection.json, so simple_student_corrections.py labels it unchanged.

    python experiments/real/rank_queries.py --plan PLAN.json --policy lepig --output runs/q/lepig

Policies (score per candidate turn; the team's phase coverage / de-duplication is kept for all):
  ensemble   the team's 5-head bootstrap disagreement (EnsembleDAgger)            [5 CPU fits]
  laplace    last-layer Laplace epistemic variance phi^T S phi of the parent head  [no fits]
  lepig      expected drop in epistemic variance over all candidate states        [no fits]
  spread     within-head mixture spread (aleatoric + epistemic; the "entropy" baseline)
  random     uniform random (control)
Plan keys: features, training_indices, objective, trajectories, task_id, states_per_episode,
and (non-ensemble) parent: the checkpoint whose rollouts produced the trajectories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from common import kappa, last_layer, lepig_rank, posterior_from, write_json
from ensemble_query_selection import phases, run as ensemble_run, select_diverse
from simple_opd_train import load_portable_checkpoint


def score(policy, head, post, feats, all_feats, rng):
    if policy == "laplace":
        phi = last_layer(head, feats)
        return np.einsum("nd,dk,nk->n", phi, post.S, phi)
    if policy == "lepig":
        return lepig_rank(head, post, feats, all_feats)
    if policy == "spread":
        with torch.no_grad():
            grip, mix, mu, sigma = head.parameters_for(feats)
            w = grip.softmax(-1)[:, :, None] * mix.softmax(-1)
            mean = (w[..., None] * mu).sum((1, 2))
            within = (w[..., None] * (sigma.square() + (mu - mean[:, None, None]).square())).sum((1, 2))
        return within[:, :3].mean(-1).double().numpy()
    if policy == "random":
        return np.array([rng.random() for _ in range(len(feats))])
    raise ValueError(policy)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--policy", default="lepig", choices=("ensemble", "laplace", "lepig", "spread", "random"))
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    if a.policy == "ensemble":
        ensemble_run(plan, out)
        return
    head, _ = load_portable_checkpoint(Path(plan["parent"]))
    data = torch.load(plan["features"], map_location="cpu", weights_only=True)
    train_x = data["features"][plan["training_indices"]].float()
    post = posterior_from(head, train_x)
    known = {hashlib.sha256(r.numpy().tobytes()).hexdigest() for r in train_x}
    rng = random.Random(plan.get("seed", 0))
    loaded = []
    for source in plan["trajectories"]:
        root = Path(source)
        ep = json.loads((root / "summary.json").read_text())
        turns = sorted(root.glob("turn-*"))
        feats = torch.stack([torch.load(t / "features.pt", weights_only=True) for t in turns]).float() if turns else None
        loaded.append((source, root, ep, turns, feats))
    all_feats = torch.cat([f for *_, f in loaded if f is not None]) if any(f is not None for *_, f in loaded) else None
    episodes = []
    for source, root, ep, turns, feats in loaded:
        if ep.get("success") or feats is None:
            episodes.append(dict(trajectory=source, skipped="native_success" if ep.get("success") else "empty", selected=[]))
            continue
        actions = [json.loads((t / "action.json").read_text())["raw_macro"] for t in turns]
        labels = phases(actions)
        sc = score(a.policy, head, post, feats, all_feats, rng)
        rows = []
        for i, turn in enumerate(turns):
            before = json.loads((turn / "before.json").read_text())
            rows.append(dict(turn=turn.name, phase=labels[i], native_steps=before["native_steps"],
                             xyz_cm=[before["state"]["arm"][k] for k in ("x", "y", "z")],
                             gripper_width_cm=before["state"]["gripper"]["width"],
                             already_labeled=hashlib.sha256(feats[i].numpy().tobytes()).hexdigest() in known,
                             epistemic_score=float(sc[i])))
        selected = select_diverse([r for r in rows if not r["already_labeled"]], plan.get("states_per_episode", 4))
        sel_turns = {r["turn"] for r in selected}
        known.update(hashlib.sha256(feats[i].numpy().tobytes()).hexdigest() for i, t in enumerate(turns) if t.name in sel_turns)
        episodes.append(dict(trajectory=source, case=ep.get("case"), checkpoint=ep.get("arm", {}).get("checkpoint"),
                             telemetry=rows, selected=selected))
    write_json(out / "selection.json", dict(episodes=episodes, policy=a.policy, teacher_queries=0,
                                            selected_states=sum(len(e["selected"]) for e in episodes),
                                            estimator=f"{a.policy} score on the parent head's last hidden layer"))
    print(json.dumps(dict(policy=a.policy, selected_states=sum(len(e["selected"]) for e in episodes))))


if __name__ == "__main__":
    main()
