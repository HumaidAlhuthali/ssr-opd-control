"""Simulator pre-screen: one experiment per scheduler/OPD decision, paired seeds, CPU only.

    python -m opd_sim.experiments --seeds 8 --out runs/opd_sim          # all experiments (~5 min, 8 cores)
    python -m opd_sim.experiments --only E1 E4 --seeds 4

Each experiment changes ONE decision against a fixed reference arm; all other settings stay at
the defaults in BASE. Results: <out>/<exp>.md (tables) and <out>/<exp>.json (all runs).
Every arm of an experiment uses the same seeds (same task layouts, starts and teacher noise
streams), so differences are paired. This is a parametric stand-in, not LIBERO or PEAR.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .run import RunConfig, run

BASE = RunConfig(loss="nll", selection="uniform", decision="fixed", fixed_utd=4.0, promotion="none",
                 handoff="adaptive", query="hybrid", buffer="reservoir", capacity=200)

EXPERIMENTS = {
    "E1_objective": ("Which training objective? (selection/decision/handoff fixed)", "nll", {
        "mse": dict(loss="mse"), "nll": dict(loss="nll"), "nll_1draw": dict(loss="nll", draws=1),
        "accept_self": dict(loss="accept_self"), "bestofk": dict(loss="bestofk"),
        "rkl": dict(loss="rkl"), "ramp": dict(loss="ramp"), "rlvr": dict(loss="rlvr")}),
    "E2_selection": ("Which labeled samples to train on? (1 update per label: replay is scarce)", "uniform", {
        s: dict(selection=s, fixed_utd=1.0) for s in
        ("uniform", "recent", "balanced", "error", "nll", "lepig", "nll_lepig")}),
    "E2b_selection_utd4": ("Same, with 4 updates per label", "uniform", {
        s: dict(selection=s) for s in ("uniform", "balanced", "error", "nll", "lepig", "nll_lepig")}),
    "E3_train_decision": ("Whether to train at all (and promotion gating)", "fixed4", {
        "fixed1": dict(fixed_utd=1.0, track_decisions=True), "fixed4": dict(track_decisions=True),
        "always16": dict(decision="always", track_decisions=True),
        "always16_gated": dict(decision="always", promotion="gated", track_decisions=True),
        "fixed4_gated": dict(promotion="gated", track_decisions=True),
        "gap": dict(decision="gap", track_decisions=True),
        "ema_probe": dict(decision="ema_probe", track_decisions=True),
        "calibrated": dict(decision="calibrated", selection="nll_lepig", track_decisions=True),
        "calibrated_gated": dict(decision="calibrated", selection="nll_lepig", promotion="gated", track_decisions=True),
        "oracle": dict(decision="oracle", track_decisions=True)}),
    "E3b_round_decision": ("Round-level stopping on fresh labels (what fit_arm.py does)", "fixed4", {
        "fixed4": dict(), "always16": dict(decision="always"), "chunked": dict(decision="chunked"),
        "chunked_rollback": dict(decision="chunked_rollback"),
        "chunked_rollback_gated": dict(decision="chunked_rollback", promotion="gated")}),
    "E3c_gate_mode": ("Promotion gate: non-inferiority vs prove-it-first", "fixed4", {
        "fixed4": dict(), "fixed4_gate_noninferior": dict(promotion="gated"),
        "fixed4_gate_superior": dict(promotion="gated", gate_mode="superior")}),
    "E4_query_handoff": ("Which states go to PEAR, and when does the teacher take over?", "proposal_schedule", {
        "proposal_schedule": dict(handoff="scheduled"), "audit": dict(query="audit"),
        "entropy_gate": dict(query="entropy"), "ensemble_gate": dict(query="ensemble"),
        "epistemic_gate": dict(query="epistemic"), "epistemic_async": dict(query="epistemic_async"),
        "hybrid": dict(query="hybrid")}),
    "E4b_handoff_v2": ("Hybrid with a separate hindsight budget; Laplace vs ensemble takeover signal", "proposal_schedule", {
        "proposal_schedule": dict(handoff="scheduled"), "ensemble_gate": dict(query="ensemble"),
        "hybrid_laplace": dict(query="hybrid"), "hybrid_ensemble": dict(query="hybrid", gate_signal="ensemble"),
        "epistemic_ensemble_gate": dict(query="epistemic", gate_signal="ensemble")}),
    "E7_teacher_mode": ("Remote live PEAR vs offline batch PEAR (PEAR never on the 4090)", "live_proposal", {
        "live_proposal": dict(handoff="scheduled"),
        "live_ensemble_gate": dict(query="ensemble"),
        "live_hybrid_ensemble": dict(query="hybrid", gate_signal="ensemble"),
        "batch_proposal": dict(handoff="scheduled", teacher="offline_batch"),
        "batch_async_ensemble": dict(query="epistemic_async", gate_signal="ensemble", teacher="offline_batch"),
        "batch_halt_ensemble": dict(query="epistemic", gate_signal="ensemble", teacher="offline_batch")}),
    "E5_replay": ("Which replay buffer (capacity 150)?", "fifo", {
        b: dict(buffer=b, capacity=150) for b in ("window", "fifo", "reservoir", "balanced", "lepig", "unbounded")}),
    "E6_recipe": ("Proposal baseline vs. recommended system, both PEAR link modes", "proposal_live", {
        "proposal_live": dict(loss="mse", handoff="scheduled", selection="uniform", buffer="fifo",
                              decision="fixed", fixed_utd=4.0, promotion="none"),
        "recommended_live": dict(loss="nll", selection="nll", buffer="unbounded", decision="fixed", fixed_utd=4.0,
                                 promotion="gated", handoff="adaptive", query="ensemble"),
        "proposal_batch": dict(loss="mse", handoff="scheduled", selection="uniform", buffer="fifo", decision="fixed",
                               fixed_utd=4.0, promotion="none", teacher="offline_batch"),
        "recommended_batch": dict(loss="nll", selection="nll", buffer="unbounded", decision="fixed", fixed_utd=4.0,
                                  promotion="gated", handoff="adaptive", query="epistemic_async",
                                  gate_signal="ensemble", teacher="offline_batch")}),
}

METRICS = [("final_success", "unassisted success, all 12 tasks (end of mixed)", 1),
           ("auc_success", "mean unassisted success over the run", 1),
           ("assisted_mixed", "deployed success, mixed segment", 1),
           ("assisted_ood", "deployed success during OOD shift", 1),
           ("ood_success_after", "unassisted OOD success after shift", 1),
           ("forgetting_kitchen", "kitchen forgetting (lower better)", -1),
           ("labels", "PEAR labels", 0), ("teacher_hours", "PEAR hours", 0)]


def _job(args):
    cfg = args
    t = time.time()
    s = run(cfg)
    s["assisted_mixed"] = s["assisted_success"].get("mixed")
    s["assisted_ood"] = s["assisted_success"].get("ood_style")
    s["_wall"] = time.time() - t
    s.pop("curve", None)
    return s


def ci95(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan")), float("nan")
    t = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}.get(len(x), 2.0)
    return float(x.mean()), float(t * x.std(ddof=1) / math.sqrt(len(x)))


def table(name, desc, ref, results) -> str:
    arms = list(results)
    lines = [f"## {name}: {desc}", "", f"Reference arm: `{ref}`. Mean ± 95% CI over {len(results[ref])} paired seeds; "
             "Δ = paired difference vs reference (± 95% CI). Bold Δ: CI excludes 0.", ""]
    hdr = "| arm | " + " | ".join(m[1] for m in METRICS) + " |"
    lines += [hdr, "|" + "---|" * (len(METRICS) + 1)]
    for a in arms:
        cells = []
        for key, _, _ in METRICS:
            vals = [r.get(key) for r in results[a]]
            m, h = ci95(vals)
            cell = f"{m:.3f} ± {h:.3f}" if key not in ("labels", "teacher_hours") else f"{m:.0f}" if key == "labels" else f"{m:.1f}"
            if a != ref and key not in ("labels", "teacher_hours"):
                d = [(x.get(key), y.get(key)) for x, y in zip(results[a], results[ref])]
                d = [u - v for u, v in d if u is not None and v is not None and np.isfinite(u) and np.isfinite(v)]
                dm, dh = ci95(d)
                sig = np.isfinite(dh) and abs(dm) > dh
                cell += f"<br>Δ {'**' if sig else ''}{dm:+.3f} ± {dh:.3f}{'**' if sig else ''}"
            cells.append(cell)
        lines.append(f"| `{a}` | " + " | ".join(cells) + " |")
    if any("decisions" in r for rs in results.values() for r in rs):
        lines += ["", "Decision accuracy (true held-out gain of each candidate update, measured by cloning the head):", "",
                  "| arm | updates | trained frac | harmful when trained | recall of helpful | Spearman(pred, true) |",
                  "|---|---|---|---|---|---|"]
        for a in arms:
            ds = [r["decisions"] for r in results[a] if "decisions" in r]
            if not ds:
                continue
            f = lambda k: ci95([d.get(k, float("nan")) for d in ds])[0]  # noqa: E731
            steps = np.mean([r["steps"] for r in results[a]])
            lines.append(f"| `{a}` | {steps:.0f} | {f('trained_frac'):.2f} | {f('harmful_when_trained'):.2f} | "
                         f"{f('recall_of_good'):.2f} | {f('spearman'):.2f} |")
    if name.startswith("E3") or name.startswith("E6"):
        lines += ["", "| arm | promotions | promotion rejects |", "|---|---|---|"]
        for a in arms:
            lines.append(f"| `{a}` | {np.mean([r['acct']['promotions'] for r in results[a]]):.1f} | "
                         f"{np.mean([r['acct']['promotion_rejects'] for r in results[a]]):.1f} |")
    if name.startswith("E4"):
        lines += ["", "| arm | OOD teacher-takeover share | hindsight labels | regressions to trial |", "|---|---|---|---|"]
        for a in arms:
            lines.append(f"| `{a}` | {np.mean([r['ood_takeover_frac'] for r in results[a]]):.2f} | "
                         f"{np.mean([r['handoff']['hindsight'] for r in results[a]]):.1f} | "
                         f"{np.mean([r['handoff']['regressions'] for r in results[a]]):.1f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--out", default="runs/opd_sim")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--recommended", default="{}", help="JSON overrides for E6 'recommended'")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = json.loads(a.recommended)
    for name, (desc, ref, arms) in EXPERIMENTS.items():
        if a.only and not any(name.startswith(o) for o in a.only):
            continue
        if name == "E6_recipe" and rec:
            arms = dict(arms, recommended_custom=rec)
        jobs = [(arm, replace(BASE, seed=s, **kw)) for arm, kw in arms.items() for s in range(a.seeds)]
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            outs = list(ex.map(_job, [j[1] for j in jobs]))
        results = {arm: [] for arm in arms}
        for (arm, _), r in zip(jobs, outs):
            results[arm].append(r)
        (out / f"{name}.json").write_text(json.dumps(results, default=float))
        md = table(name, desc, ref, results)
        (out / f"{name}.md").write_text(md)
        print(md, f"\n({len(jobs)} runs, {time.time() - t0:.0f}s)\n", flush=True)


if __name__ == "__main__":
    main()
