#!/usr/bin/env python3
"""Closed-loop deploy gate: deploy the best candidate only if it beats the current head on the gate starts.

    python experiments/real/gate_decide.py --current runs/live/eval/gate-warm18/warm18 \
        --candidates runs/live/r1/eval/fresh_u400_s7/fresh_u400_s7 runs/live/r1/eval/fresh_u400_s11/fresh_u400_s11 \
        --margin 2 [--old-current DIR --old-candidates DIR ...] --out runs/live/r1/gate.json

Each directory holds one arm's per-start episode folders (summary.json with case.trial_id and success),
as written by simple_vlm_experiment.py evaluate (<output>/<arm name>/). Rule, fixed in advance:
  deploy the candidate with the most gate successes iff successes >= current + margin (default 2 of 20);
  with --old-*: the same candidate must also not lose >= margin successes on the old task (forgetting).
Reports per-start gains/losses and the exact one-sided McNemar p-value for every candidate.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path


def outcomes(d: str) -> dict[int, bool]:
    out = {}
    for s in Path(d).glob("*/summary.json"):
        r = json.loads(s.read_text())
        out[int(r["case"]["trial_id"])] = bool(r["success"])
    if not out:
        raise SystemExit(f"no */summary.json under {d}")
    return out


def compare(cur: dict, cand: dict) -> dict:
    common = sorted(set(cur) & set(cand))
    gained = [t for t in common if cand[t] and not cur[t]]
    lost = [t for t in common if cur[t] and not cand[t]]
    n = len(gained) + len(lost)
    p = sum(comb(n, k) for k in range(len(gained), n + 1)) / 2 ** n if n else 1.0
    return dict(starts=len(common), current=sum(cur[t] for t in common), successes=sum(cand[t] for t in common),
                gained=gained, lost=lost, mcnemar_one_sided_p=p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--current", required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--old-current")
    ap.add_argument("--old-candidates", nargs="*")
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cur = outcomes(a.current)
    rows = []
    for i, c in enumerate(a.candidates):
        r = dict(candidate=c, **compare(cur, outcomes(c)))   # successes = candidate's gate successes
        if a.old_current and a.old_candidates:
            r["old_task"] = compare(outcomes(a.old_current), outcomes(a.old_candidates[i]))
        rows.append(r)
    best = max(rows, key=lambda r: r["successes"])
    ok = best["successes"] >= best["current"] + a.margin
    if ok and "old_task" in best:
        ok = best["old_task"]["successes"] > best["old_task"]["current"] - a.margin
    decision = dict(rule=f"deploy best iff gate successes >= current + {a.margin}"
                         + (" and old-task loss < margin" if a.old_current else ""),
                    deploy=ok, chosen=best["candidate"] if ok else None, candidates=rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(decision, indent=2))
    for r in rows:
        print(f"{Path(r['candidate']).name}: {r['successes']}/{r['starts']} vs current {r['current']} "
              f"(+{len(r['gained'])}/-{len(r['lost'])}, p={r['mcnemar_one_sided_p']:.3f})"
              + (f"; old task {r['old_task']['successes']} vs {r['old_task']['current']}" if "old_task" in r else ""))
    print("DEPLOY " + Path(best["candidate"]).name if ok else "KEEP current head")


if __name__ == "__main__":
    main()
