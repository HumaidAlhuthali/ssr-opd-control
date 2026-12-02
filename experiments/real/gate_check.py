#!/usr/bin/env python3
"""Does the deploy gate make the right call in closed loop? (check R1: gate validity + forgetting)

    python experiments/real/gate_check.py --fits runs/arms --evals runs/eval/val --old-evals runs/eval/val_old \
        --parent-name parent --out runs/checks/gate

For every fitted arm it lines up:
  the gate's verdict (fit.json: deploy, fresh-label t, old-task retention t)
  with what actually happened in native LIBERO episodes (outcomes.json per arm, incl. the parent):
  new-task success change vs the parent (paired starts) and old-task success change (forgetting).
A head "regressed" if it lost >= --margin successes vs the parent on the same starts, on either task.
Reports the confusion table and the two errors that matter:
  missed regression  = gate deployed a head that regressed natively  (the 10/10 -> 6/10 failure)
  false alarm        = gate rejected a head that improved natively    (lost progress)
plus the rank correlation between the gate's fresh-label improvement and the native change.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import paired_gate
from select_best import episodes


def spearman(a, b):
    n = len(a)
    if n < 3:
        return None
    ra = {i: r for r, i in enumerate(sorted(range(n), key=lambda i: a[i]))}
    rb = {i: r for r, i in enumerate(sorted(range(n), key=lambda i: b[i]))}
    d2 = sum((ra[i] - rb[i]) ** 2 for i in range(n))
    return 1 - 6 * d2 / (n * (n * n - 1))


def delta(arm_ep, parent_ep):
    common = sorted(set(arm_ep) & set(parent_ep))
    return sum(arm_ep[s] for s in common) - sum(parent_ep[s] for s in common), len(common)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--evals", required=True, help="new-task outcomes per arm (+ parent)")
    ap.add_argument("--old-evals", help="old-task outcomes per arm (+ parent): forgetting")
    ap.add_argument("--parent-name", default="parent")
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--t-min", type=float, default=None,
                    help="re-decide EVERY head from its stored fresh-label losses with this threshold "
                         "(e.g. 0.5 = stricter non-inferiority) instead of the verdict recorded at fit time")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    new_par = episodes(Path(a.evals) / a.parent_name)
    old_par = episodes(Path(a.old_evals) / a.parent_name) if a.old_evals else {}
    rows = []
    for f in sorted(Path(a.fits).glob("*/fit.json")):
        fit = json.loads(f.read_text())
        name = fit["arm"]["name"]
        ev = Path(a.evals) / name
        if not ev.exists():
            continue
        dn, nn = delta(episodes(ev), new_par)
        do, no = (delta(episodes(Path(a.old_evals) / name), old_par) if a.old_evals and (Path(a.old_evals) / name).exists()
                  else (None, 0))
        regressed = dn <= -a.margin or (do is not None and do <= -a.margin)
        improved = dn >= a.margin and not regressed
        g, deploy = fit["gate"], fit["deploy"]
        if a.t_min is not None or fit["arm"].get("promotion") != "gated":
            # counterfactual: what the gate WOULD have decided on this head's stored fresh-label losses
            fl = fit.get("fresh_losses") or {}
            if fl.get("parent") and fl.get("child"):
                g = paired_gate(fl["parent"], fl["child"], t_min=1.0 if a.t_min is None else a.t_min,
                                mode=fit["arm"].get("gate_mode", "noninferior"))
                g["reason"] = "(counterfactual) " + g["reason"]
                deploy = g["promote"]
            else:
                continue                      # no fresh labels: this head cannot test the gate
        rows.append(dict(arm=name, deploy=deploy, gate_reason=g.get("reason"), fresh_t=g.get("t"),
                         fresh_improvement=g.get("mean_improvement"),
                         retention_t=(fit.get("retention") or {}).get("gate", {}).get("t"),
                         new_task_delta=f"{dn:+d}/{nn}", old_task_delta=None if do is None else f"{do:+d}/{no}",
                         native_regressed=regressed, native_improved=improved, _dn=dn))
    missed = [r["arm"] for r in rows if r["deploy"] and r["native_regressed"]]
    false_alarm = [r["arm"] for r in rows if not r["deploy"] and r["native_improved"]]
    paired = [(r["fresh_improvement"], r["_dn"]) for r in rows if r["fresh_improvement"] is not None]
    rho = spearman([p[0] for p in paired], [p[1] for p in paired]) if paired else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(rows=[{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
                   missed_regressions=missed, false_alarms=false_alarm, spearman_fresh_vs_native=rho,
                   n_deployed=sum(r["deploy"] for r in rows), n_rejected=sum(not r["deploy"] for r in rows),
                   verdict=("gate VALID: no missed regressions" if not missed else
                            "gate UNSAFE: it deployed heads that regressed natively -- tighten t_min or add retention data"))
    (out / "gate_check.json").write_text(json.dumps(summary, indent=2))
    lines = ["| arm | gate | reason | fresh t | retention t | new-task Δ successes | old-task Δ | native verdict |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        nv = "regressed" if r["native_regressed"] else "improved" if r["native_improved"] else "no clear change"
        ft = "—" if r["fresh_t"] is None else f"{r['fresh_t']:.2f}"
        rt = "—" if r["retention_t"] is None else f"{r['retention_t']:.2f}"
        lines.append(f"| {r['arm']} | {'deploy' if r['deploy'] else 'reject'} | {r['gate_reason']} | {ft} | {rt} | "
                     f"{r['new_task_delta']} | {r['old_task_delta'] or '—'} | {nv} |")
    lines += ["", f"Missed regressions (deployed but regressed): {missed or 'none'}",
              f"False alarms (rejected but improved): {false_alarm or 'none'}",
              f"Spearman(fresh-label improvement, native Δ): {rho if rho is None else round(rho, 2)}",
              f"**{summary['verdict']}**"]
    (out / "gate_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
