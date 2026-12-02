#!/usr/bin/env python
"""60-second deterministic mock demo of the full loop; prints a short narrative of what the scheduler did."""
import json
import sys

from edge_scheduler.config import load_config
from edge_scheduler.mock_system import build_mock_runtime

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/mock.yaml",
                  {"logging": {"jsonl_path": None}, "mock": {"duration_s": 60.0}})
rt = build_mock_runtime(cfg, "value_aware", 0, out_dir="runs/demo")
s = rt.run()
rt.log.close()
print(json.dumps({k: s[k] for k in ("inference", "training", "admissions", "planner", "versions", "estimator", "eval")},
                 indent=1))
print(f"\nevents: runs/demo/{rt.run_id}.events.jsonl  (mock = engineering test, not robot task success)")
