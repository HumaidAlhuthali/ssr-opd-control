#!/usr/bin/env python3
"""Uncertainty-tiered teacher requests: full PEAR demonstrations where the student is most lost,
single-step corrections elsewhere.

    export PYTHONPATH=src:scripts:.
    python experiments/real/tier_requests.py --head DEPLOYED.pt --features POOL.pt \
        --episodes runs/live/r1/student/*/ --pool-demo-states 18 --pool-corrections 0 \
        --max-demos 3 --demo-share 0.75 --out runs/live/r1/requests.json

--episodes   Student-only episode directories from scripts/simple_live_handoff.py (mode student_only).
             Each holds summary.json (success, case.trial_id) and turn-*/features.pt.
--features   The deployed head's training pool. It defines the Laplace posterior.
Scores every visited state with the deployed head's last-layer Laplace variance. In R6 this was the
best real signal: AUROC 0.74, Spearman 0.62 with the student's actual error.
Thresholds come from all visited states of these episodes:
  tau_corr = quantile --corr-q (0.88: fires on 12% of states, the R6 operating point)
  tau_demo = quantile --demo-q (0.95)
Tier D (full demonstration from reset of that start, by PEAR):
  a FAILED episode with >= --demo-min-states (1) states above tau_demo, ranked by its top score;
  at most --max-demos.
Tier C (single-step K=2 correction):
  states above tau_corr in the remaining failed episodes, highest first, at most --per-episode per
  episode and at least --min-gap turns apart. The total is capped so corrections stay <= (1 - demo_share)
  of the pool once the requested demonstrations arrive (--states-per-demo each, about 10).
Writes requests.json: thresholds, demos [{trial_id, task_id, top_score, n_above_demo}], corrections
[{trajectory, trial_id, turns, scores}] (ready for simple_student_corrections.py arms), and the budget.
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--pool-demo-states", type=int, required=True, help="demonstration states already in the pool")
    ap.add_argument("--pool-corrections", type=int, default=0, help="correction states already in the pool")
    ap.add_argument("--max-demos", type=int, default=3)
    ap.add_argument("--states-per-demo", type=int, default=10)
    ap.add_argument("--demo-share", type=float, default=0.75)
    ap.add_argument("--corr-q", type=float, default=0.88)
    ap.add_argument("--demo-q", type=float, default=0.95)
    ap.add_argument("--demo-min-states", type=int, default=1)
    ap.add_argument("--per-episode", type=int, default=3)
    ap.add_argument("--min-gap", type=int, default=2)
    ap.add_argument("--count-above", type=float, default=None,
                    help="also report how many visited states score above this fixed threshold (live dashboard)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    head, _ = load_portable_checkpoint(Path(a.head))
    train = torch.load(a.features, map_location="cpu", weights_only=True)["features"].float()
    post = posterior_from(head, train)
    eps = []
    for d in a.episodes:
        d = Path(d)
        s = json.loads((d / "summary.json").read_text())
        turns = sorted(t for t in d.glob("turn-*") if (t / "features.pt").exists())
        if not turns:
            continue
        x = torch.stack([torch.load(t / "features.pt", weights_only=True).float() for t in turns])
        sc = np.asarray(score("laplace", head, post, x, x, None), float)
        case = s.get("case", {})
        eps.append(dict(dir=str(d), trial_id=case.get("trial_id"), task_id=case.get("task_id"),
                        success=bool(s.get("success")), turns=[t.name for t in turns], scores=sc))
    if not eps:
        raise SystemExit("no episode directories with turn-*/features.pt")
    allsc = np.concatenate([e["scores"] for e in eps])
    tau_c, tau_d = float(np.quantile(allsc, a.corr_q)), float(np.quantile(allsc, a.demo_q))

    failed = [e for e in eps if not e["success"]]
    demo_cands = []
    for e in failed:
        n_hi = int((e["scores"] > tau_d).sum())
        if n_hi >= a.demo_min_states:
            demo_cands.append(dict(trial_id=e["trial_id"], task_id=e["task_id"], top_score=float(e["scores"].max()),
                                   n_above_demo=n_hi, trajectory=e["dir"]))
    demo_cands.sort(key=lambda r: -r["top_score"])
    demos = demo_cands[:a.max_demos]
    demo_dirs = {r["trajectory"] for r in demos}

    demo_states_after = a.pool_demo_states + a.states_per_demo * len(demos)
    corr_cap = int(np.floor(demo_states_after * (1 - a.demo_share) / a.demo_share)) - a.pool_corrections
    corr_cap = max(corr_cap, 0)
    rem_scores = [e["scores"] for e in eps if e["dir"] not in demo_dirs]
    tau_c_rem = float(np.quantile(np.concatenate(rem_scores), a.corr_q)) if rem_scores else tau_c
    picks = []
    for e in failed:
        if e["dir"] in demo_dirs:
            continue
        order = [i for i in np.argsort(-e["scores"]) if e["scores"][i] > tau_c_rem]
        chosen = []
        for i in order:
            if len(chosen) >= a.per_episode:
                break
            if all(abs(i - j) >= a.min_gap for j in chosen):
                chosen.append(int(i))
        for i in chosen:
            picks.append((float(e["scores"][i]), e, i))
    picks.sort(key=lambda p: -p[0])
    picks = picks[:corr_cap]
    corr = {}
    for s, e, i in picks:
        c = corr.setdefault(e["dir"], dict(trajectory=e["dir"], trial_id=e["trial_id"], turns=[], scores=[]))
        c["turns"].append(e["turns"][i])
        c["scores"].append(s)
    for c in corr.values():
        order = np.argsort(c["turns"])
        c["turns"] = [c["turns"][i] for i in order]
        c["scores"] = [c["scores"][i] for i in order]
    out = dict(
        thresholds=dict(tau_corr=tau_c, tau_corr_remaining=tau_c_rem, tau_demo=tau_d, corr_q=a.corr_q, demo_q=a.demo_q,
                        n_states=int(len(allsc))),
        episodes=dict(total=len(eps), failed=len(failed), success=len(eps) - len(failed)),
        demos=demos, demo_candidates_not_requested=demo_cands[a.max_demos:],
        corrections=list(corr.values()),
        budget=dict(pool_demo_states=a.pool_demo_states, expected_demo_states_after=demo_states_after,
                    pool_corrections=a.pool_corrections, correction_cap=corr_cap, corrections_requested=len(picks),
                    demo_share_target=a.demo_share,
                    pear_calls_estimate=len(demos) * a.states_per_demo + len(picks)),
    )
    if a.count_above is not None:
        out["fixed_threshold"] = dict(tau=a.count_above, above=int((allsc > a.count_above).sum()),
                                     n_states=int(len(allsc)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(dict(tau_corr=round(tau_c, 4), tau_demo=round(tau_d, 4), demos=[d["trial_id"] for d in demos],
                          corrections=len(picks), correction_cap=corr_cap), indent=1))


if __name__ == "__main__":
    main()
