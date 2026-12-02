#!/usr/bin/env python
"""Main comparison + ablations + lambda_time sweep over paired seeds (mock simulator).

  python scripts/run_experiments.py --config configs/mock.yaml --seeds 0 1 2 --out runs/exp
Writes per-run summaries (with eval curves) and comparison.md / sweep.md tables.
"""
import argparse
import json
from pathlib import Path

from edge_scheduler.cli import _row, run_one, write_table
from edge_scheduler.config import apply_dotted_overrides, load_config
from edge_scheduler.planner import ABLATIONS, MAIN_COMPARISON

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/mock.yaml")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--out", default="runs/exp")
ap.add_argument("--lambdas", type=float, nargs="*", default=[0.0, 1e-6, 2e-6, 5e-6, 1e-5])
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--skip-ablations", action="store_true")
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
base = apply_dotted_overrides(load_config(args.config), args.set)
(out / "config_resolved.json").write_text(json.dumps({"config": base.to_dict(), "seeds": args.seeds}, indent=2))

policies = list(MAIN_COMPARISON) + ["oracle_value"] + ([] if args.skip_ablations else list(ABLATIONS))
rows = []
for pol in policies:
    runs = [run_one(base, pol, s, None) for s in args.seeds]
    for r in runs:
        (out / f"{r['run_id']}.summary.json").write_text(json.dumps(r, indent=1))
    rows.append(_row(pol, runs))
    print(f"done {pol}", flush=True)
print(write_table(rows, out / "comparison.md"))

sweep = []
for lam in args.lambdas:
    cfg = base.copy()
    cfg.value_planner.time_cost_coefficient = lam
    runs = [run_one(cfg, "value_aware", s, None) for s in args.seeds]
    for r in runs:
        r["run_id"] = f"value_aware_lam{lam:g}-s{r['seed']}"
        (out / f"{r['run_id']}.summary.json").write_text(json.dumps(r, indent=1))
    row = _row(f"value_aware λ={lam:g}", runs)
    sweep.append(row)
print(write_table(sweep, out / "sweep.md"))
print(f"\n{len(args.seeds)} seeds; ±95% CI. Mock = engineering test only. Output: {out}/")
