# Simulation evaluation runner

Run these commands from the repository root with Python 3.11. The repository’s project dependencies include NumPy, Pillow and Matplotlib. The synthetic check runs without LIBERO, model weights or a GPU.

```sh
uv run --python 3.11 python -m unittest discover -s evaluation -v
uv run --python 3.11 python evaluation/fixtures.py runs/eval-fixture
uv run --python 3.11 python evaluation/analyze.py runs/eval-fixture runs/eval-fixture-report
```

The served-policy test also needs an importable upstream PEAR checkout. With the team's simulator environment prepared, include both the repo root and the pinned PEAR source on the Python path. On macOS with the layout produced by `scripts/setup_robotics.py`:

```sh
export PYTHONPATH="$PWD:$PWD/external/pear${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$PWD/.venv-sim/etc/libero"
PY=.venv-sim/bin/python
"$PY" -m unittest discover -s evaluation -v
"$PY" evaluation/experiment.py evaluation/local-protocol.json runs/eval-native
"$PY" evaluation/analyze.py runs/eval-native runs/eval-native-report
```

The native check runs a no-op on LIBERO Object0. Set the actual hardware string in your protocol before recording measurements. `summary.json` includes per-start outcomes, pooled and per-actor median/p95 action latency, deadline misses and paired comparisons. The report directory also contains CSV tables and figures.

## Run team measurements

Use the [team integration guide](../AGENTS.md) to bind Suraj’s checkpoint and handoff and Shaurya’s scheduler. `team-protocol.example.json` is a schema example. Replace the example factory names, model IDs, checkpoint paths, task, splits, hardware and label budgets with the approved experiment configuration. The current team heads need an adapter to the runner API. Stage a copy as `runs/team-eval.json` and use a new run directory for a new protocol.

```sh
"$PY" evaluation/experiment.py runs/team-eval.json runs/team-eval --validation-only --only handoff
# After the runbook's selection and split checks, run just the approved condition(s).
"$PY" evaluation/experiment.py runs/team-eval.json runs/team-eval --only adaptive --only fixed
"$PY" evaluation/analyze.py runs/team-eval runs/team-eval-report
```

For scheduler interference, capture validation observations with a fixed student. Substitute real condition IDs from the same protocol below. The designated student’s validation p95 sets the request interval. The comparison records service time and time from scheduled arrival, which includes backlog.

```sh
"$PY" evaluation/replay.py capture runs/team-eval.json offline-4 runs/validation-trace.npz
"$PY" evaluation/replay.py compare runs/team-eval.json adaptive runs/validation-trace.npz \
  --calibration runs/team-eval-report/summary.json --output runs/replay.json
```

`repeat_check.py FIRST_RUN SECOND_RUN CONDITION` compares independent repeats of one fixed checkpoint. `pear_scores.py INPUT.jsonl OUTPUT.json` summarizes stock PEAR trajectory scores. Preserve the original run metadata for either comparison.
