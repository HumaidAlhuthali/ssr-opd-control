#!/usr/bin/env python3
"""Compile every real-run artifact into ONE decision document (docs/final-eval.md by default).

    python experiments/real/make_report.py --runs runs --out docs/final-eval.md

Reads (whatever exists; missing sections are reported as "not run"):
  runs/profile/profile.json                   Stage 0 timing/memory (edge box) + PEAR seconds per label
  runs/arms/<arm>/fit.json                    Stage 2 fits (updates, gate verdict, weights)
  runs/selection/stage2/selection.json        Stage 2 paired held-out comparison (select_best.py)
  runs/selection/stage3_query/selection.json  Stage 3 query-policy comparison
  runs/handoff/<config>/summary.json          Stage 3 handoff runs: {episodes, successes, teacher_calls,
                                              teacher_macros, halts, ood: {...}, latency_ms: {p50,p95,p99}}
  runs/opd_sim/*.md                           simulator pre-screen tables (context only)
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def sel_table(sel: dict) -> list[str]:
    rows = sorted(sel["arms"], key=lambda r: -r["rate"])
    out = ["| arm | held-out success | 95% CI | wins vs baseline (arm / baseline) | Holm p | eligible |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        p = "—" if r.get("p_holm") is None else f"{r['p_holm']:.3f}"
        name = f"**{r['arm']}** (chosen)" if r["arm"] == sel["winner"] else r["arm"]
        out.append(f"| {name} | {r['success']}/{r['n']} ({r['rate']:.0%}) | {r['ci95'][0]:.2f}–{r['ci95'][1]:.2f} | "
                   f"{r['arm_only']} / {r['baseline_only']} | {p} | {'yes' if r['eligible'] else 'no'} |")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="docs/final-eval.md")
    a = ap.parse_args()
    R = Path(a.runs)
    L = [f"# Final evaluation: compute scheduler + continual OPD ({date.today().isoformat()})", "",
         "Every number below comes from files under `runs/`. Held-out starts were frozen before any run; "
         "a choice changes from the baseline only if the pre-registered rule in "
         "`experiments/real/select_best.py` is met.", ""]
    decisions = []

    prof = load(R / "profile" / "profile.json")
    L += ["## 1. Setup and timing (Stage 0)", ""]
    if prof:
        L += ["| item | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in prof.items()] + [""]
    else:
        L += ["Not run. Expected `runs/profile/profile.json` (see docs/agent-runbook.md, Stage 0).", ""]

    L += ["## 2. Fitting decisions on the same labels (Stage 2)", ""]
    fits = sorted((R / "arms").glob("*/fit.json"))
    if fits:
        L += ["| arm | objective | selection | replay | decision | updates used | gate verdict | deployed |",
              "|---|---|---|---|---|---|---|---|"]
        for f in fits:
            d = load(f)
            arm = d["arm"]
            L.append(f"| {arm['name']} | {arm['objective']} | {arm['selection']} | {arm['replay']} | {arm['decision']} | "
                     f"{d['updates_used']} | {d['gate'].get('reason', '')} | {'yes' if d['deploy'] else '**no (kept parent)**'} |")
        L.append("")
    sel2 = load(R / "selection" / "stage2" / "selection.json")
    if sel2:
        L += sel_table(sel2) + ["", f"**Decision:** fit recipe = `{sel2['winner']}`.", ""]
        decisions.append(("Fitting recipe (objective, sample weights, replay, stopping, gate)", sel2["winner"]))
    elif not fits:
        L += ["Not run.", ""]

    L += ["## 3. Which states to send to PEAR (Stage 3)", ""]
    sel3 = load(R / "selection" / "stage3_query" / "selection.json")
    if sel3:
        L += sel_table(sel3) + ["", f"**Decision:** query policy = `{sel3['winner']}`.", ""]
        decisions.append(("Query policy", sel3["winner"]))
    else:
        L += ["Not run.", ""]

    L += ["## 4. Handoff: who acts, takeovers, OOD (Stage 3)", ""]
    hs = sorted((R / "handoff").glob("*/summary.json"))
    if hs:
        L += ["| configuration | link | deployed success | PEAR calls | teacher macros | halts | OOD success | p50 / p99 obs→command ms |",
              "|---|---|---|---|---|---|---|---|"]
        best = None
        for h in hs:
            d = load(h)
            rate = d["successes"] / max(d["episodes"], 1)
            lat = d.get("latency_ms", {})
            ood = d.get("ood", {})
            L.append(f"| {h.parent.name} | {d.get('link', '?')} | {d['successes']}/{d['episodes']} ({rate:.0%}) | "
                     f"{d.get('teacher_calls', '?')} | {d.get('teacher_macros', '?')} | {d.get('halts', 0)} | "
                     f"{ood.get('successes', '?')}/{ood.get('episodes', '?')} | {lat.get('p50', '?')} / {lat.get('p99', '?')} |")
            if best is None or rate > best[1]:
                best = (h.parent.name, rate)
        L += ["", "Choose the configuration with the best deployed success *at equal PEAR calls*; if PEAR calls "
              "differ by more than 10%, say so explicitly instead of choosing.", ""]
        decisions.append(("Handoff configuration (highest deployed success; check PEAR calls)", best[0]))
    else:
        L += ["Not run.", ""]

    L += ["## 5. Final system", ""]
    if decisions:
        L += ["| decision | choice |", "|---|---|"] + [f"| {k} | `{v}` |" for k, v in decisions] + [""]
    else:
        L += ["No real-system decisions yet.", ""]
    L += ["Defaults that stay unless the evidence above overturns them (from the simulator pre-screen, "
          "`docs/opd-sim-results.md`): two-draw NLL objective; NLL-gap (× LEPIG when updates are scarce) "
          "sample weights; keep every labeled state; fixed updates per label with a fresh-label promotion "
          "gate; adaptive handoff with an ensemble-disagreement takeover gate.", ""]
    sims = sorted(Path(a.runs, "opd_sim").glob("*.md"))
    if sims:
        L += ["## Appendix: simulator pre-screen tables (context, not evidence about LIBERO)", ""]
        L += [f"- `{p}`" for p in sims] + [""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
