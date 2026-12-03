#!/usr/bin/env python3
"""Stand-ins for the heavy pipeline scripts, used only by `live_loop.py --dry-run`.

Each mode writes the same files, in the same folder layout, as the real script it replaces, so the driver's
orchestration and its file watchers can be tested without a GPU, LIBERO or PEAR:

    simple_vlm_experiment.py evaluate|encode    tier_requests.py    simple_student_corrections.py
    collect_pear_trajectories.py    merge_features.py    fit_arm.py

Feature/checkpoint files are small JSON stand-ins (rows with ids and origins), not tensors. Outcomes are
deterministic per (head, start), like the real simulator. Nothing here is a result.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

TURN_S = 0.03          # one student macro
CALL_S = 1.2           # one PEAR call


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1))


def load(p):
    return json.loads(Path(p).read_text())


def args(argv):
    out, key = {}, None
    for a in argv:
        if a.startswith("--"):
            key = a[2:]
            out[key] = []
        elif key:
            out[key].append(a)
    return {k: (v[0] if len(v) == 1 else v) for k, v in out.items()}


def u(*parts) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16) / 2 ** 32


def rows_of(features) -> list[dict]:
    try:
        return load(features)["rows"]
    except Exception:                                    # noqa: BLE001
        return []


def head_rows(head) -> list[dict]:
    return rows_of(load(head)["training_features"])


def p_success(head) -> float:
    rows = head_rows(head)
    corr = sum(r["origin"] != "demonstration" for r in rows)
    demo = sum(r["origin"] == "demonstration" for r in rows) - 18
    bonus = 0.05 if "u1600" in str(head) else 0.0
    return min(0.82, 0.25 + 0.035 * corr + 0.02 * demo + bonus)


def evaluate(a):
    plan, out = load(a["plan"]), Path(a["output"])
    out.mkdir(parents=True, exist_ok=False)
    save(out / "plan.json", plan)
    clips = sorted((Path(__file__).resolve().parent.parent / "docs" / "assets").glob("*.mp4"))
    results = []
    for arm in plan["arms"]:
        p = p_success(arm["checkpoint"])
        for case in plan["cases"]:
            d = out / arm["name"] / case["name"]
            d.mkdir(parents=True)
            time.sleep(0.2)                              # simulator start-up
            ok = u(load(arm["checkpoint"])["training_features"], case["trial_id"]) < p
            n = 8 if ok else 20
            trace = []
            for k in range(n):
                t = d / f"turn-{k:03d}"
                t.mkdir()
                (t / "features.pt").write_text("{}")
                inf = max(0.05, random.gauss(0.078, 0.004))
                save(t / "action.json", dict(owner="student", raw_macro=[0] * 7, inference_seconds=inf))
                trace.append(dict(step=k, native_steps=13 * (k + 1), success=ok and k == n - 1, inference_seconds=inf))
                time.sleep(TURN_S)
            s = dict(arm=arm, case=case, success=ok, complete=True, native_steps=13 * n, teacher_calls=0, trace=trace)
            save(d / "summary.json", s)
            if case["trial_id"] in plan.get("video_trial_ids", []) and clips:
                shutil.copyfile(clips[case["trial_id"] % len(clips)], d / f"trial-{case['trial_id']}.mp4")
            results.append(s)
    save(out / "summary.json", results)


def encode(a):
    plan, out = load(a["plan"]), Path(a["output"])
    out.mkdir(parents=True, exist_ok=False)
    rows = [dict(id=f"{e['name']}-{i}", origin="demonstration") for e in plan["episodes"] for i in range(10)]
    time.sleep(1)
    save(out / "features.pt", dict(rows=rows))


def tier(a):
    eps = a["episodes"] if isinstance(a["episodes"], list) else [a["episodes"]]
    D, C = int(a["pool-demo-states"]), int(a["pool-corrections"])
    max_demos, share = int(a["max-demos"]), float(a["demo-share"])
    info, n_states = [], 0
    for d in eps:
        s = load(Path(d) / "summary.json")
        turns = sorted(t.name for t in Path(d).glob("turn-*"))
        n_states += len(turns)
        info.append(dict(dir=d, trial_id=s["case"]["trial_id"], success=s["success"], turns=turns))
    failed = [e for e in info if not e["success"]]
    demos = [dict(trial_id=e["trial_id"], task_id=1, top_score=1.0, n_above_demo=1, trajectory=e["dir"])
             for e in failed[:max_demos]]
    cap = max(0, int(math.floor((D + 10 * len(demos)) * (1 - share) / share)) - C)
    picks = []
    for e in failed[len(demos):]:
        for k in (3, 9):
            if k < len(e["turns"]):
                picks.append((u(e["trial_id"], k), e, e["turns"][k]))
    picks.sort(key=lambda p: -p[0])
    corr = {}
    for sc, e, t in picks[:cap]:
        c = corr.setdefault(e["dir"], dict(trajectory=e["dir"], trial_id=e["trial_id"], turns=[], scores=[]))
        c["turns"].append(t)
        c["scores"].append(sc)
    out = dict(thresholds=dict(tau_corr=0.5, tau_demo=0.7, corr_q=0.88, demo_q=0.95, n_states=n_states),
               episodes=dict(total=len(info), failed=len(failed)), demos=demos, corrections=list(corr.values()),
               budget=dict(correction_cap=cap, corrections_requested=min(cap, len(picks))))
    if "count-above" in a:
        frac = 0.12 * 24 / (D + C + 6)
        out["fixed_threshold"] = dict(tau=float(a["count-above"]), above=int(round(n_states * frac)), n_states=n_states)
    time.sleep(0.5)
    save(a["out"], out)


def corrections(a):
    plan, out = load(a["plan"]), Path(a["output"])
    arm = plan["arms"][0]
    d = out / "forward_kl"
    d.mkdir(parents=True)
    parent = head_rows(arm["checkpoint"])
    trial = load(Path(arm["trajectory"]) / "summary.json")["case"]["trial_id"]
    new = []
    for t in arm["turns"]:
        q = d / t
        t0 = time.time()
        save(q / "started.json", dict(started_epoch=t0, samples=2))
        time.sleep(CALL_S * (0.7 + 0.6 * random.random()))
        save(q / "http.json", dict(status_code=200, elapsed_seconds=time.time() - t0))
        if random.random() < 0.9:
            new.append(dict(id=f"{trial}:{t}", origin="student_on_policy"))
    save(d / "labels.json", dict(attempts=len(arm["turns"]), accepted=len(new)))
    save(d / "features.pt", dict(rows=parent + new))
    save(out / "summary.json", [dict(accepted=len(new))])


def demo(a):
    plan, out = load(a["plan"]), Path(a["output"])
    case = plan["cases"][0]
    d = out / case["name"]
    d.mkdir(parents=True)
    ok = random.random() < 0.35
    n = 8 if ok else 12
    for i in range(n):
        q = d / f"turn-{i:03d}"
        t0 = time.time()
        save(q / "started.json", dict(started_epoch=t0, samples=2))
        time.sleep(CALL_S)
        save(q / "http.json", dict(status_code=200, elapsed_seconds=time.time() - t0))
        save(d / f"progress-{i:03d}.json", dict(turn=i, success=ok and i == n - 1))
    save(d / "summary.json", dict(success=ok, clean=ok, stop_reason="success" if ok else "native_horizon",
                                  accepted_states=10 if ok else 0))


def merge(a):
    ins = a["inputs"] if isinstance(a["inputs"], list) else [a["inputs"]]
    seen, rows, dup = set(), [], 0
    for f in ins:
        for r in rows_of(f):
            if r["id"] in seen:
                dup += 1
                continue
            seen.add(r["id"])
            rows.append(r)
    save(a["output"], dict(rows=rows))
    n_demo = sum(r["origin"] == "demonstration" for r in rows)
    save(str(a["output"]) + ".json", dict(states=len(rows), demonstration=n_demo, correction=len(rows) - n_demo,
                                          demo_share=n_demo / max(1, len(rows)), duplicates_dropped=dup,
                                          output=a["output"]))


def fit(a):
    arm, out = load(a["arm"]), Path(a["output"])
    n = int(arm["max_updates"])
    time.sleep(1.0 + n / 1600)
    save(out / "head.pt", dict(training_features=str(Path(a["features"]).resolve()), arm=arm["name"]))
    rng = random.Random(arm["seed"])
    curve = [[k, round(1.15 * math.exp(-k / 140) + 0.26 + rng.gauss(0, 0.015), 5)] for k in range(10, n + 1, 10)]
    save(out / "fit.json", dict(arm=arm, seconds=1.0 + n / 1600, loss_curve=curve, history=[dict(updates=n)]))


def dry_config(root: Path, cfg: dict, fresh: bool = True) -> dict:
    """Fixtures for --dry-run: fake templates, warm head, baseline gate folder, ready.json."""
    rd = root / "runs" / "live_demo_dryrun"
    if fresh and rd.exists():
        shutil.rmtree(rd)
    fx = rd / "fixtures"
    save(fx / "warm-features.pt", dict(rows=[dict(id=f"warm-{i}", origin="demonstration") for i in range(18)]))
    save(fx / "warm-head.pt", dict(training_features=str(fx / "warm-features.pt")))
    save(fx / "eval-template.json", dict(model={"path": "fake"}, device="cuda", canonical_gripper_history=True))
    save(fx / "demo-template.json", dict(max_macros=12, ledger_turns=12))
    save(fx / "corr-template.json", dict(selection_rule="laplace-tier-c"))
    save(fx / "ready.json", dict(dispatch_deadline=time.time() + 6 * 3600))
    g = fx / "gate-r0" / "warm18"
    for t in range(10, 30):                              # warm18 on 10-29: 5/20, as on the real machine
        save(g / f"object1-s{t}" / "summary.json", dict(case=dict(trial_id=t, task_id=1), success=t % 4 == 0))
    rel = lambda p: str(p.relative_to(root))             # noqa: E731
    return dict(run_dir=rel(rd / "run"), eval_template=rel(fx / "eval-template.json"),
                demo_template=rel(fx / "demo-template.json"), corr_template=rel(fx / "corr-template.json"),
                ready_json=rel(fx / "ready.json"), warm_head=rel(fx / "warm-head.pt"),
                warm_features=rel(fx / "warm-features.pt"), baseline_gate_dir=rel(g), python=sys.executable,
                max_minutes=cfg.get("max_minutes") or 8, chart_min=8, min_round_s=25, label_timeout_s=60,
                no_new_round_if_left_min=1)


MODES = {"simple_vlm_experiment.py": None, "tier_requests.py": tier, "simple_student_corrections.py": corrections,
         "collect_pear_trajectories.py": demo, "merge_features.py": merge, "fit_arm.py": fit}

if __name__ == "__main__":
    script, rest = sys.argv[1], sys.argv[2:]
    if script == "simple_vlm_experiment.py":
        {"evaluate": evaluate, "encode": encode}[rest[0]](args(rest[1:]))
    else:
        MODES[script](args(rest))
