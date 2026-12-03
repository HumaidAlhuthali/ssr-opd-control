#!/usr/bin/env python3
"""Fit one experiment arm's head on real labels (CPU; never touches the PEAR GPU).

    python experiments/real/fit_arm.py --features LABELS.pt --parent PARENT.pt \
        --arm '{"name":"nll_lepig_cal","objective":"forward_kl","selection":"nll_lepig",
                "replay":"all","decision":"calibrated","max_updates":400}' --output runs/arms/nll_lepig_cal

Arm keys (defaults in DEFAULT_ARM):
  objective   mse | forward_kl (team NLL) | accept_self_mse | accept_self_nll
  selection   uniform | balanced | error | nll | lepig | nll_lepig      -> per-state weights
  replay      all | fifo:N | balanced:N | lepig:N                        -> which stored states are kept
  decision    fixed | calibrated  (chunked fitting; stop when fresh-label loss stops improving)
  promotion   gated | none        (promote only if fresh held-out labels improve, paired t > 1)
  demo_weight 2.0 = team recipe (demonstration states weigh 2x corrections; works with or without --parent)
  training    passed to the team's train_head, e.g. the team recipe:
              {"batch_size":16,"optimizer_kind":"adamw","weight_decay":0.01,"lr":3e-4,"min_lr":1e-5,
               "dropout":0.1,"input_jitter_std":0.02}   (dropout/jitter only apply to fresh fits)
Fresh labels: the newest `fresh_frac` of NON-demonstration states are held out from fitting and
used only for the train/stop decision and the promotion gate (test-then-train). After the gate,
`--refit-all` retrains on everything (fixed update count) for the arm's final checkpoint.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import (greedy_select, kappa, last_layer, load_features, paired_gate, posterior_from,
                    state_losses, write_json)
from simple_opd_train import load_portable_checkpoint, save_portable_checkpoint, train_head

DEFAULT_ARM = dict(name="arm", objective="forward_kl", selection="uniform", replay="all",
                   decision="fixed", promotion="gated", max_updates=400, chunk=50, fresh_frac=0.25,
                   accept_tol_cm=1.5, weight_floor=0.25, seed=7, training={},
                   updates_per_new_label=None,   # if set: updates = round(k * new fitted states) (overrides max_updates)
                   draws=2,                      # 1: supervise on the first PEAR draw only (one-draw labels)
                   state_subsample=1.0,          # <1: keep this fraction of new states (matched-PEAR-cost arms)
                   gate_mode="noninferior",
                   demo_weight=1.0)              # >1: demonstration states weigh more (team recipe: 2.0)


def replay_keep(rows, policy: str, head, feats) -> np.ndarray:
    n = len(rows)
    if policy == "all":
        return np.arange(n)
    kind, cap_s = (policy.split(":") + [""])[:2]
    demo = np.array([r.get("origin") == "demonstration" or r.get("group") == "demonstration" for r in rows])
    order = np.arange(n)                       # file order = collection order
    if kind not in ("new_only", "recent_frac"):
        cap = int(cap_s)
        if n <= cap:
            return np.arange(n)
    if kind == "new_only":                     # no replay: corrections only, demonstrations dropped
        return order[~demo] if (~demo).any() else order
    if kind == "recent_frac":                  # demonstrations + only the newest fraction of corrections
        new = order[~demo]
        k = max(1, int(round(float(cap_s) * len(new))))
        return np.sort(np.concatenate([order[demo], new[-k:]]))
    if kind == "fifo":
        return np.sort(np.concatenate([order[demo], order[~demo][-max(cap - demo.sum(), 0):]]))
    if kind == "balanced":
        key = np.array([f"{r.get('task_id')}/{r.get('trial_id')}" for r in rows])
        keep, groups = [], {k: list(order[key == k]) for k in np.unique(key)}
        while len(keep) < cap and any(groups.values()):
            for k in list(groups):
                if groups[k] and len(keep) < cap:
                    keep.append(groups[k].pop())          # newest first within each group
        return np.sort(np.array(keep))
    if kind == "lepig":                        # keep the least redundant states under the head's posterior
        post = posterior_from(head, feats)
        phi = last_layer(head, feats)
        lev = np.einsum("nd,dk,nk->n", phi, post.S, phi) * kappa(head, feats)
        return np.sort(np.argsort(-lev)[:cap])
    raise ValueError(policy)


def state_weights(sel: str, head, x, y, v, target_x, floor: float) -> np.ndarray:
    n = len(x)
    if sel == "uniform":
        return np.ones(n)
    if sel == "error":
        with torch.no_grad():
            a = head.deterministic_action_tensor(x)
        w = ((a[:, :3] - y[:, 0, :3]) ** 2).sum(-1).double().numpy()
    elif sel == "balanced":
        return np.ones(n)                      # handled by replay_keep / per-group equalization upstream
    else:
        loss = state_losses(head, x, y, v)
        gap = loss - loss.min() + 1e-3
        if sel == "nll":
            w = gap
        else:
            post = posterior_from(head, x)
            from edge_scheduler.lepig import lepig_scores
            lep = lepig_scores(post.S, last_layer(head, x), kappa(head, x), last_layer(head, target_x), kappa(head, target_x))
            w = lep if sel == "lepig" else gap * lep
    w = w / (w.mean() + 1e-12)
    return np.maximum(w, floor)                # never drop a state entirely: weights must stay positive


def accept_self(head, x, y, v, tol_cm: float):
    """Speculative self-distillation: where the parent's own action lies within tol of a PEAR draw,
    supervise on the parent's action instead (on-support, lower variance)."""
    with torch.no_grad():
        a = head.deterministic_action_tensor(x)
    # normalized XYZ units: the team reports variance*400 as cm^2, i.e. 1 unit = 20 cm
    close = ((a[:, None, :3] - y[:, :, :3]).abs().amax(-1) * 20.0 <= tol_cm) & v
    y2 = y.clone()
    hit = close.any(1)
    y2[hit, 0] = a[hit]
    v2 = v.clone()
    v2[hit, 1:] = False
    return y2, v2, int(hit.sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--parent", help="parent checkpoint (omit to fit from scratch)")
    ap.add_argument("--arm", required=True, help="JSON object or path to a JSON file")
    ap.add_argument("--target-features", help="unlabeled recent student-visited states (LEPIG target set)")
    ap.add_argument("--retention-features", help="labeled OLD-task states never trained on: the gate also "
                    "requires non-inferiority here (forgetting guard)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--refit-all", action="store_true", help="after gating, refit on all states for the final head")
    a = ap.parse_args()
    arm = dict(DEFAULT_ARM, **(json.loads(Path(a.arm).read_text()) if Path(a.arm).exists() else json.loads(a.arm)))
    out = Path(a.output)
    t0 = time.time()
    d = load_features(a.features)
    X, Y, V, rows = d["features"].float(), d["targets"].float(), d["valid"].bool(), d["rows"]
    parent = None
    if a.parent:
        parent, _ = load_portable_checkpoint(Path(a.parent))
    ref = parent
    keep = replay_keep(rows, arm["replay"], ref, X) if ref is not None else np.arange(len(rows))
    demo = np.array([rows[i].get("origin") == "demonstration" for i in keep])
    new = keep[~demo]
    n_fresh = int(round(arm["fresh_frac"] * len(new))) if ref is not None else 0
    fresh = new[-n_fresh:] if n_fresh else np.array([], int)
    fit_idx = np.setdiff1d(keep, fresh)
    if arm["state_subsample"] < 1.0:
        is_new = np.array([rows[i].get("origin") != "demonstration" for i in fit_idx])
        new_fit = fit_idx[is_new]
        k = max(1, int(round(arm["state_subsample"] * len(new_fit))))
        rng = np.random.default_rng(arm["seed"])
        fit_idx = np.sort(np.concatenate([fit_idx[~is_new], rng.choice(new_fit, k, replace=False)]))
    x, y, v = X[fit_idx], Y[fit_idx], V[fit_idx].clone()
    if arm["draws"] == 1:
        v[:, 1:] = False                       # one-draw labels: only the first PEAR draw supervises
    n_new_fit = int(sum(rows[i].get("origin") != "demonstration" for i in fit_idx))
    if arm["updates_per_new_label"]:
        arm["max_updates"] = max(1, int(round(arm["updates_per_new_label"] * max(n_new_fit, 1))))
    if arm["objective"].startswith("accept_self") and ref is not None:
        y, v, n_acc = accept_self(ref, x, y, v, arm["accept_tol_cm"])
    else:
        n_acc = 0
    objective = "mse" if arm["objective"] in ("mse", "accept_self_mse") else "forward_kl"
    tgt = load_features(a.target_features)["features"].float() if a.target_features else X[fresh] if len(fresh) else x
    w = state_weights(arm["selection"], ref, x, y, v, tgt, arm["weight_floor"]) if ref is not None else np.ones(len(x))
    if arm["demo_weight"] != 1.0:
        is_demo = np.array([rows[i].get("origin") == "demonstration" for i in fit_idx])
        w = w * np.where(is_demo, float(arm["demo_weight"]), 1.0)
    fresh_parent = state_losses(ref, X[fresh], Y[fresh], V[fresh]) if (ref is not None and len(fresh)) else None
    head, history, done = ref, [], 0
    loss_curve = []          # [update, train loss] every 10 updates, for the live dashboard
    chunk = arm["max_updates"] if arm["decision"] == "fixed" else arm["chunk"]
    best = None
    while done < arm["max_updates"]:
        n = min(chunk, arm["max_updates"] - done)
        cand, losses = train_head(features=x, targets=y, valid=v, encoder_manifest=d["encoder_manifest"],
                                  objective=objective, updates=n, parent_head=head, seed=arm["seed"] + done,
                                  state_weights=torch.as_tensor(w, dtype=torch.float32), **arm["training"])
        loss_curve += [[done + i + 1, round(float(v), 5)] for i, v in enumerate(losses)
                       if (done + i + 1) % 10 == 0 or i == len(losses) - 1]
        done += n
        row = dict(updates=done, train_loss=float(losses[-1]))
        if fresh_parent is not None:
            fl = state_losses(cand, X[fresh], Y[fresh], V[fresh])
            row["fresh_loss"] = float(fl.mean())
            if arm["decision"] == "calibrated" and best is not None and row["fresh_loss"] >= best[0] - 0.01 * abs(best[0]):
                history.append(dict(row, stopped="fresh-label loss stopped improving"))
                break
            if best is None or row["fresh_loss"] < best[0]:
                best = (row["fresh_loss"], cand, fl, done)
        history.append(row)
        head = cand
    if best is not None and arm["decision"] == "calibrated":
        head, used = best[1], best[3]
    else:
        used = done
    gate = dict(promote=True, reason="promotion gate disabled")
    fresh_child = state_losses(head, X[fresh], Y[fresh], V[fresh]) if len(fresh) else None
    retention = None
    if a.retention_features and ref is not None:
        r = load_features(a.retention_features)
        rx, ry, rv = r["features"].float(), r["targets"].float(), r["valid"].bool()
        rp, rc = state_losses(ref, rx, ry, rv), state_losses(head, rx, ry, rv)
        retention = dict(gate=paired_gate(rp, rc, mode=arm["gate_mode"]), parent_mean=float(rp.mean()),
                         child_mean=float(rc.mean()), n=len(rp))
    if arm["promotion"] == "gated" and fresh_parent is not None:
        gate = paired_gate(fresh_parent, fresh_child, mode=arm["gate_mode"])
        if retention is not None and not retention["gate"]["promote"]:
            gate = dict(retention["gate"], promote=False, reason="old-task retention: child reliably worse (forgetting)")
    if a.refit_all and len(fresh):
        x2, y2, v2 = X[keep], Y[keep], V[keep]
        head, _ = train_head(features=x2, targets=y2, valid=v2, encoder_manifest=d["encoder_manifest"],
                             objective=objective, updates=used, parent_head=ref, seed=arm["seed"], **arm["training"])
    out.mkdir(parents=True, exist_ok=True)
    save_portable_checkpoint(out / "head.pt", head, d["encoder_manifest"], label_count=int(len(keep)),
                             round_name=arm["name"], objective=objective,
                             extra=dict(arm=arm, training_indices=[int(i) for i in keep],
                                        # fields the team's evaluate / correction scripts read
                                        training_features=str(Path(a.features).resolve()),
                                        encoder_device=d.get("encoder_device", "cuda"),
                                        seed=arm["seed"], updates=used, training_recipe=arm["training"],
                                        demo_weight=arm["demo_weight"]))
    write_json(out / "fit.json", dict(arm=arm, kept=len(keep), fresh_held_out=len(fresh), accepted_self=n_acc,
                                      updates_used=used, history=history, loss_curve=loss_curve, gate=gate,
                                      weights=dict(min=float(w.min()), max=float(w.max())),
                                      fitted_states=int(len(fit_idx)), new_fitted_states=n_new_fit,
                                      fresh_losses=dict(parent=None if fresh_parent is None else fresh_parent.tolist(),
                                                        child=None if fresh_child is None else fresh_child.tolist()),
                                      retention=retention,
                                      seconds=time.time() - t0, deploy=bool(gate["promote"])))
    print(json.dumps(dict(arm=arm["name"], deploy=gate["promote"], updates=used, gate=gate)))


if __name__ == "__main__":
    main()
