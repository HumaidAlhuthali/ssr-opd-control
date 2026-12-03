#!/usr/bin/env python3
"""Write a plan for the team's native evaluator (scripts/simple_vlm_experiment.py evaluate) from a template.

    python experiments/real/make_plan.py --template runs/live/eval-template.json \
        --arm warm18=$PWD/docs/assets/multi-budget-opd/warm/22b-forward_kl.pt --task 1 --starts 10-29 \
        --out runs/live/plans/gate-warm18.json
    python scripts/simple_vlm_experiment.py evaluate --plan runs/live/plans/gate-warm18.json --output runs/live/eval/gate-warm18

The template is a 2.2B eval plan with this machine's paths (model, device, canonical_gripper_history,
pear_root, native_python). Its arms/cases are replaced. --arm may repeat. Checkpoint paths become absolute,
because simple_student_corrections.py compares them as strings.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_starts(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", required=True)
    ap.add_argument("--arm", action="append", required=True, help="name=checkpoint")
    ap.add_argument("--task", type=int, required=True, help="libero_object task id (Object1 = 1, Object2 = 2)")
    ap.add_argument("--starts", required=True, help="e.g. 10-29 or 2-9 or 30-49")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plan = json.loads(Path(a.template).read_text())
    plan["arms"] = [dict(name=n, checkpoint=str(Path(c).resolve())) for n, c in (x.split("=", 1) for x in a.arm)]
    plan["cases"] = [dict(name=f"object{a.task}-s{t}", task_id=a.task, trial_id=t) for t in parse_starts(a.starts)]
    plan.setdefault("archive_observations", True)
    plan.setdefault("video_trial_ids", [])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(plan, indent=1))
    print(f"{a.out}: {len(plan['arms'])} arm(s) x {len(plan['cases'])} starts")


if __name__ == "__main__":
    main()
