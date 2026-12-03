#!/usr/bin/env python3
"""New LIBERO starting layouts for practice and teacher demos (starts 1000+), and the check that they work.

LIBERO ships 50 layouts per task (starts 0-49), made by letting LIBERO place the objects at random inside the
task's allowed regions. This makes more the same way, one seed each, and saves them. Start 1000+k is layout k.
Only practice and teacher demos use them; the gate (10-29) and report (30-49) never do.

On the 4090 (PEAR's simulator must be installed; the PEAR server is not needed):

    .venv/bin/python scripts/make_fresh_starts.py --template runs/live/eval-template.json --task 1 \\
        --count 200 --out runs/live/fresh-starts/object1.npy

Writes object1.npy (one MuJoCo state per layout) and object1.json (seeds, sha256, check results), then checks:
  1. start 3 is identical with and without the new layouts enabled (LIBERO's own 50 are untouched);
  2. starts 1000-1004 open, differ from each other and from starts 0-9;
  3. check/trial-*.mp4: first frames of starts 3, 1000 and 1001, to look at.
The live loop refuses to use the file unless the check passed. Re-run with --check-only to repeat the check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from ssr_opd.pear import PearLibero  # noqa: E402

BASE = 1000


def sim(plan, task, fresh=None, record=None, timeout=600.0):
    return PearLibero(pear_root=plan["pear_root"], simulator_python=plan["native_python"], suite="libero_object",
                      task_id=task, timeout=timeout, teacher_context_mode="one_transition",
                      action_contract="upstream", fresh_starts=fresh, record_dir=record)


def layout(env, start) -> np.ndarray:
    env.reset(start)
    return np.asarray(env._rpc(dict(command="layout"))["state"], dtype=float)


def check(plan, task, out: Path, count: int) -> dict:
    base = sim(plan, task)
    try:
        shipped = {t: layout(base, t) for t in range(10)}
    finally:
        base.close()
    env = sim(plan, task, fresh=str(out), record=str(out.parent / "check"))
    try:
        same3 = layout(env, 3)
        fresh = {t: layout(env, t) for t in range(BASE, BASE + min(5, count))}
    finally:
        env.close()
    diff = lambda a, b: float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")   # noqa: E731
    res = dict(
        start3_unchanged=diff(same3, shipped[3]) <= 1e-9,
        fresh_finite=all(np.isfinite(v).all() for v in fresh.values()),
        min_diff_to_starts_0_9=min(diff(v, s) for v in fresh.values() for s in shipped.values()),
        min_diff_between_fresh=min((diff(fresh[a], fresh[b]) for a in fresh for b in fresh if a < b), default=0.0),
    )
    res["passed"] = bool(res["start3_unchanged"] and res["fresh_finite"]
                         and res["min_diff_to_starts_0_9"] > 1e-3 and res["min_diff_between_fresh"] > 1e-3)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", required=True, help="eval template with pear_root and native_python")
    ap.add_argument("--task", type=int, default=1)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--first-seed", type=int, default=BASE)
    ap.add_argument("--out", required=True, help="e.g. runs/live/fresh-starts/object1.npy")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    plan = json.loads(Path(a.template).read_text())
    out = Path(a.out).absolute()
    meta_path = out.with_suffix(".json")
    if not a.check_only:
        if out.exists():
            sys.exit(f"{out} exists; delete it (and {meta_path.name}) to make new layouts, or use --check-only")
        out.parent.mkdir(parents=True, exist_ok=True)
        seeds = list(range(a.first_seed, a.first_seed + a.count))
        t0 = time.time()
        env = sim(plan, a.task, timeout=max(600.0, 30.0 * a.count))
        try:
            shape = env._rpc(dict(command="make_fresh_starts", suite="libero_object", task_id=a.task,
                                  seeds=seeds, out=str(out)))["shape"]
        finally:
            env.close()
        meta = dict(suite="libero_object", task_id=a.task, first_start=BASE, count=a.count, seeds=seeds,
                    state_dim=shape[1], seconds=round(time.time() - t0, 1))
        print(f"made {shape[0]} layouts in {meta['seconds']} s -> {out}")
    else:
        meta = json.loads(meta_path.read_text())
    meta["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    meta["check"] = check(plan, a.task, out, int(meta["count"]))
    meta["checked"] = meta["check"]["passed"]
    meta_path.write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["check"], indent=1))
    if not meta["checked"]:
        sys.exit("CHECK FAILED: do not use these layouts. If start3_unchanged is false or the fresh starts match "
                 "0-9, PEAR's LiberoEnv does not read layouts through LIBERO's Benchmark.get_task_init_states; "
                 "see src/ssr_opd/robot_sim.py use_fresh_starts.")
    print(f"check passed; look at {out.parent / 'check'}/trial-*.mp4, then set fresh_starts and practice_starts "
          "in live_config.json (SETUP §5b)")


if __name__ == "__main__":
    main()
