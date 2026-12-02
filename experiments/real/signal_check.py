#!/usr/bin/env python3
"""Does the takeover signal actually see real OOD states? (check R6, CPU only, no PEAR)

    python experiments/real/signal_check.py --parent HEAD.pt --features TRAIN_LABELS.pt \
        --ensemble-dir runs/q/ensemble --in-dist runs/traj/val/* --ood runs/traj/ood/* \
        [--labels LABELED.pt] --out runs/checks/signal

Scores every student-visited state (turn-*/features.pt) with each candidate signal:
  ensemble  between-head variance of the 5 bootstrap heads (team's EnsembleDAgger score)
  laplace   last-layer Laplace epistemic variance of the deployed head
  spread    within-head mixture spread (aleatoric + epistemic)
and reports, per signal:
  AUROC      how well it separates OOD states from in-distribution states (0.5 = blind, 1 = perfect)
  fire_ood   OOD firing rate at the threshold that fires on 12% of in-distribution states
             (the controller's operating point)
  rho_error  if --labels is given: Spearman between the signal and the student's actual XYZ error
             vs PEAR's first draw (does "uncertain" mean "wrong"?)
Decision rule (write it down before running): use the signal with the highest AUROC if it is >= 0.70
and fire_ood >= 2x the in-distribution rate; if none qualifies, the live gate is not trustworthy on
this OOD and Stage 3b should rely on audits + regression, not takeovers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import posterior_from
from rank_queries import score
from simple_opd_train import load_portable_checkpoint


def load_turns(roots):
    feats = []
    for r in roots:
        for t in sorted(Path(r).glob("turn-*")):
            feats.append(torch.load(t / "features.pt", weights_only=True).float())
    return torch.stack(feats) if feats else None


def auroc(neg, pos):
    allv = np.concatenate([neg, pos])
    ranks = allv.argsort().argsort() + 1
    rp = ranks[len(neg):].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--features", required=True, help="the parent's training feature file (Laplace posterior)")
    ap.add_argument("--ensemble-dir", help="directory with head-*.pt from ensemble_query_selection.py")
    ap.add_argument("--in-dist", nargs="+", required=True)
    ap.add_argument("--ood", nargs="+", required=True)
    ap.add_argument("--labels", help="labeled states (canonical feature file) for the error correlation")
    ap.add_argument("--fire-rate", type=float, default=0.12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    head, _ = load_portable_checkpoint(Path(a.parent))
    train = torch.load(a.features, map_location="cpu", weights_only=True)["features"].float()
    post = posterior_from(head, train)
    heads = [load_portable_checkpoint(p)[0] for p in sorted(Path(a.ensemble_dir).glob("head-*.pt"))] if a.ensemble_dir else []
    xi, xo = load_turns(a.in_dist), load_turns(a.ood)
    if xi is None or xo is None:
        raise SystemExit("no turn-*/features.pt found in the given trajectory roots")

    def sig(name, x):
        if name == "ensemble":
            from ensemble_query_selection import ensemble_scores
            return np.asarray(ensemble_scores(heads, x)["epistemic_score"], float)
        return np.asarray(score(name, head, post, x, x, None), float)

    names = ["laplace", "spread"] + (["ensemble"] if heads else [])
    res = {}
    lab = torch.load(a.labels, map_location="cpu", weights_only=True) if a.labels else None
    for n in names:
        si, so = sig(n, xi), sig(n, xo)
        thr = float(np.quantile(si, 1 - a.fire_rate))
        r = dict(auroc=auroc(si, so), fire_in=float((si > thr).mean()), fire_ood=float((so > thr).mean()),
                 n_in=len(si), n_ood=len(so))
        if lab is not None:
            lx = lab["features"].float()
            with torch.no_grad():
                act = head.deterministic_action_tensor(lx)
            err = ((act[:, :3] - lab["targets"][:, 0, :3]).abs().amax(-1) * 20.0).numpy()   # cm (1 unit = 20 cm)
            r["rho_error"] = spearman(sig(n, lx), err)
        r["qualifies"] = r["auroc"] >= 0.70 and r["fire_ood"] >= 2 * r["fire_in"]
        res[n] = r
    best = max((n for n in names if res[n]["qualifies"]), key=lambda n: res[n]["auroc"], default=None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "signal_check.json").write_text(json.dumps(dict(signals=res, chosen=best), indent=2))
    lines = ["| signal | AUROC (OOD vs in-dist) | fires in-dist | fires OOD | Spearman with student error | qualifies |",
             "|---|---|---|---|---|---|"]
    for n in names:
        r = res[n]
        rho = "—" if "rho_error" not in r else f"{r['rho_error']:.2f}"
        lines.append(f"| {n} | {r['auroc']:.2f} | {r['fire_in']:.0%} | {r['fire_ood']:.0%} | {rho} | {'yes' if r['qualifies'] else 'no'} |")
    lines.append(f"\nChosen takeover signal: **{best or 'none qualifies -- use audits + regression only'}**")
    (out / "signal_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
