#!/usr/bin/env python3
"""Aggregate held-out evaluations into paired comparisons and pick the system by a fixed rule.

    python experiments/real/select_best.py --evals runs/eval --baseline proposal --out runs/selection

Input: one directory per arm under --evals, each containing evaluation outputs. Episodes are found
by searching every *.json for objects with a start/trial id and a boolean success (so it works with
evaluate_simple_libero.py, paired_evaluation outputs, or a plain list [{"start":31,"success":true}]).

Pre-registered decision rule (write it down BEFORE running the held-out starts):
  1. An arm is eligible only if it never deployed a head its promotion gate rejected and its
     PEAR-hours are within 10% of the baseline's (equal teacher budget).
  2. Primary metric: unassisted success on the frozen held-out starts (Object1 30-49).
  3. Winner = eligible arm with the highest success whose exact one-sided McNemar test vs the baseline,
     Holm-adjusted across all compared arms, has p < 0.10 over the paired starts; otherwise keep the
     baseline (no change without evidence).
  4. Ties broken by fewer PEAR-hours, then fewer head updates.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def episodes(arm_dir: Path) -> dict:
    found = {}

    def walk(o):
        if isinstance(o, dict):
            sid = next((o[k] for k in ("start", "start_id", "trial_id", "trial") if k in o and isinstance(o[k], int)), None)
            if sid is not None and isinstance(o.get("success"), bool):
                found[sid] = o["success"]
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for p in sorted(arm_dir.rglob("*.json")):
        try:
            walk(json.loads(p.read_text()))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return found


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mcnemar_one_sided(b, c):
    """P(X >= b) for X ~ Bin(b + c, 0.5): arm-only successes b vs baseline-only successes c."""
    n = b + c
    return 1.0 if n == 0 else sum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evals", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--meta", help="JSON {arm: {teacher_hours, updates, rejected_deploys}} from fit/collect logs")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--exclude", nargs="*", default=["parent"], help="evaluation dirs that are not arms")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = json.loads(Path(a.meta).read_text()) if a.meta else {}
    arms = {p.name: episodes(p) for p in sorted(Path(a.evals).iterdir()) if p.is_dir() and p.name not in a.exclude}
    base = arms[a.baseline]
    rows = []
    for name, ep in arms.items():
        common = sorted(set(ep) & set(base))
        k = sum(ep[s] for s in common)
        b = sum(ep[s] and not base[s] for s in common)
        c = sum(base[s] and not ep[s] for s in common)
        m = meta.get(name, {})
        th, bh = m.get("teacher_hours"), meta.get(a.baseline, {}).get("teacher_hours")
        eligible = (not m.get("rejected_deploys")) and (th is None or bh is None or th <= 1.1 * bh)
        lo, hi = wilson(k, len(common))
        rows.append(dict(arm=name, n=len(common), success=k, rate=k / max(len(common), 1), ci95=[lo, hi],
                         arm_only=b, baseline_only=c, p_one_sided=mcnemar_one_sided(b, c) if name != a.baseline else None,
                         teacher_hours=th, updates=m.get("updates"), eligible=eligible))
    others = [r for r in rows if r["arm"] != a.baseline]
    if others:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from ssr_opd.paired_evaluation import holm_adjust
        for r, p in zip(others, holm_adjust([r["p_one_sided"] for r in others])):
            r["p_holm"] = p
    cands = [r for r in others if r["eligible"] and r["p_holm"] < a.alpha
             and r["rate"] > next(x["rate"] for x in rows if x["arm"] == a.baseline)]
    cands.sort(key=lambda r: (-r["rate"], r["teacher_hours"] or 0, r["updates"] or 0))
    winner = cands[0]["arm"] if cands else a.baseline
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(dict(winner=winner, rule=__doc__.split("Pre-registered")[1], arms=rows), indent=2))
    lines = ["| arm | held-out success | 95% CI | arm-only / baseline-only wins | one-sided McNemar p | eligible |",
             "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["rate"]):
        p = "—" if r["p_one_sided"] is None else f"{r['p_one_sided']:.3f} (Holm {r['p_holm']:.3f})"
        lines.append(f"| {'**' + r['arm'] + '**' if r['arm'] == winner else r['arm']} | {r['success']}/{r['n']} | "
                     f"[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] | {r['arm_only']} / {r['baseline_only']} | {p} | {r['eligible']} |")
    (out / "selection.md").write_text("\n".join(lines) + f"\n\nWinner: **{winner}**\n")
    print("\n".join(lines), f"\nWinner: {winner}")


if __name__ == "__main__":
    main()
