# Agent runbook: run the deferred scheduler/OPD experiments and write the final eval

**Audience: a coding agent (Claude Code, Codex) operating this repository on the team's machines.**
Follow the steps in order. Do not skip the checks. When a step fails, stop and report the exact command,
the error and the last 30 log lines. Do not improvise a different experiment. Human context lives in
`docs/experiment-workflow.md`, and the simulator evidence behind the defaults is in `docs/opd-sim-results.md`.

## 0. What you are deciding

You are choosing the final continual-OPD system. Each decision has a baseline that stays unless the
evidence beats it.

| # | Decision | Baseline (team's current practice) | Candidates |
|---|---|---|---|
| D1 | Fitting recipe | NLL (`forward_kl`), 400 fixed updates, uniform weights, all replay, no gate | `experiments/real/arms/*.json` |
| D2 | Which states go to PEAR | `ensemble` (team's EnsembleDAgger) | `lepig`, `random` (control) |
| D3 | Handoff | `scheduled` (proposal plan) | `adaptive_ensemble`, `adaptive_hybrid` |

**Primary metric:** unassisted success on the frozen held-out starts (LIBERO Object1 starts 30–49).
For D3 it is deployed success, including takeovers and halts.

**Constraints:**
- PEAR-27B runs on the PEAR machine, never on the RTX 4090.
- The 4090 edge box runs LIBERO, the frozen SmolVLM encoder, the student head, evaluation and fitting.

## 1. Ground rules (non-negotiable)

1. **Never use held-out starts 30–49 for tuning, selection of states, or debugging.** Use TRAIN0–9 only, as the team does.
2. **Do not edit the selection rule** in `experiments/real/select_best.py` after any held-out result exists.
3. **Never deploy a head whose `fit.json` says `"deploy": false`.** Evaluate it only if asked, and label it "rejected".
4. **Equal budgets.**
   - Arms compared against each other must use the same parent, the same labels (D1), the same number of PEAR-labeled states (D2) and the same held-out starts.
   - Record PEAR model name, precision, reasoning effort, temperature and draws per state in `runs/meta.json`.
5. **Do not modify team scripts under `scripts/` or `src/`.** Write new files under `experiments/real/` instead.
6. Keep every artifact under `runs/` (ignored by git). Commit only code and the final `docs/final-eval.md`. Never push without the user's approval.
7. Before any GPU job, check `nvidia-smi` on the edge box: no stray processes and enough free memory.

## 2. Setup

### 2a. Edge box (RTX 4090)

```bash
git clone https://github.com/sagrawal0410/ssr-opd-control.git && cd ssr-opd-control   # or pull latest
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev,vlm]"
.venv/bin/python -m pytest -q tests/test_opd_sim.py        # must pass: 12 tests
.venv/bin/python -m pytest -q                              # full suite; report failures, don't fix team code
.venv/bin/python scripts/setup_robotics_4090.py --help     # follow the team's LIBERO setup (docs/robotics-status.md)
```

**Check:** reproduce one known result before experimenting. Evaluate
`docs/assets/simple-opd-2.2b/demo18-mse-executed.pt` on Object1 TRAIN0 with the team's evaluation; the
recorded outcome is success at about 108 steps. If this fails, stop.

### 2b. PEAR machine

Serve PEAR with vLLM per `docs/teacher-4090.md`, or PEAR's own launcher on a Blackwell GPU. Use the
team's settings: temperature 0.3, medium reasoning, 2 draws per state. Then:

```bash
curl -s http://127.0.0.1:8000/v1/models     # on the PEAR machine
```

Choose the link mode and write it down. **Prefer `remote_live` whenever the PEAR machine can be reached over the network.** In the simulator (E7), offline batch labeling learned about 0.09–0.12 worse even with 2× the labels, because the teacher can never lead or rescue an episode.
- **`remote_live`:** the edge box reaches the server through `ssh -N -L 127.0.0.1:18080:127.0.0.1:8000 USER@PEAR_HOST`. Test it from the edge box with `curl -s http://127.0.0.1:18080/v1/models`.
- **`offline_batch`:** no link. The `ssr-opd-control` repo and the LIBERO assets the labeling script needs must also exist on the PEAR machine. Labeling then runs there on copied trajectories (Step 5).

## 3. Stage 0: profile and record (about 1 hour)

On the edge box, run the team's profilers (`scripts/profile_pear_student.py` and `scripts/profile_shadow_student.py`). Read each script's `--help`.

From their output, write `runs/profile/profile.json` with exactly these keys. Use measured numbers, and `null` if a number was not measured:

```json
{"edge_gpu": "RTX 4090", "student": "SmolVLM2-2.2B-Instruct + StableMacroHead",
 "encoder_head_ms_p50": null, "encoder_head_ms_p99": null, "peak_cuda_gib": null,
 "head_update_ms_cpu": null, "pear_machine_gpu": null, "pear_precision": null,
 "pear_seconds_per_label_k2_p50": null, "pear_seconds_per_label_k2_p95": null,
 "link_mode": "remote_live | offline_batch", "pear_reasoning": "medium", "pear_temperature": 0.3}
```

To measure PEAR seconds per label, time 10 labels of TRAIN states with the team's teacher client.
Do not include them in any training set.

## 4. Stage 1 (optional): simulator pre-screen (CPU, about 10 minutes)

```bash
.venv/bin/python -m opd_sim.experiments --seeds 8 --out runs/opd_sim
```

These tables only motivate which arms to run. Never cite them as LIBERO evidence.

## 5. Stage 2: D1 fitting recipe (no new PEAR labels)

1. **Inputs.**
   - `LABELS`: the newest Object1 correction-round feature file produced by `scripts/simple_student_corrections.py` (`<round>/<objective>/features.pt`).
   - `PARENT`: the checkpoint that collected it.
   - Find both under `runs/` from the team's Phase 3 (see `docs/phased-opd-status.md`), or ask the user.
   - The parent's objective decides the arm objectives. `forward_kl` arms need an NLL parent; for an MSE parent, edit a copy of each arm JSON to `mse` / `accept_self_mse`.
2. **Fit every arm** (CPU, seconds each):

```bash
for ARM in experiments/real/arms/*.json; do
  N=$(basename $ARM .json)
  PYTHONPATH=src:scripts .venv/bin/python experiments/real/fit_arm.py --features $LABELS --parent $PARENT \
      --arm $ARM --output runs/arms/$N --refit-all
done
```

   **Check:** every `runs/arms/*/fit.json` exists. If `calibrated_gated` says "fewer than 4 fresh labels", rerun it with `"fresh_frac": 0.4` in a copy of its JSON, and report that you did.
3. **Evaluate on starts 30–49.**
   - Run each deployed head (`deploy: true`) plus the parent through the team's frozen Object1 held-out evaluation. Use the same command as Phase 3; find it in `docs/phased-opd-status.md` and the scripts it names.
   - Write one file per arm, `runs/eval/stage2/<arm>/outcomes.json`, as a list of `{"start": <int>, "success": <bool>}`.
   - The evaluation for the parent goes to `runs/eval/stage2/parent/`.
4. **Write `runs/meta.json`**, for example `{"<arm>": {"teacher_hours": 0, "updates": <updates_used>, "rejected_deploys": false}}`.
5. **Select:**

```bash
.venv/bin/python experiments/real/select_best.py --evals runs/eval/stage2 --baseline baseline \
    --meta runs/meta.json --out runs/selection/stage2
```

The winner's arm JSON is the fitting recipe for Stages 6 and 7.

## 6. Stage 3a: D2 which states go to PEAR (needs PEAR)

1. **Student-only rollouts.** With the Stage-2 winner's head, run TRAIN2–9 rollouts using the team's collection/evaluation tooling. These are the trajectories `ensemble_query_selection.py` expects: complete, student-only, with `turn-*/features.pt`, `action.json` and `before.json`.
2. **Plan.** Copy the plan format of `scripts/ensemble_query_selection.py`: `features`, `training_indices`, `objective`, `trajectories`, `task_id`, `states_per_episode: 4`. Add `"parent": <winner head>`. Save it as `runs/q/plan.json`.
3. **Rank states per policy:**

```bash
for POL in ensemble lepig random; do
  PYTHONPATH=src:scripts .venv/bin/python experiments/real/rank_queries.py --plan runs/q/plan.json \
      --policy $POL --output runs/q/$POL
done
```

   **Check:** each `runs/q/<pol>/selection.json` selects the same number of states, ±1. If not, cap with `max_new_states` in the corrections plan.
4. **Label with PEAR**, one arm per policy, using `scripts/simple_student_corrections.py`. Its `arms[]` entries have `checkpoint`, `selection: runs/q/<pol>/selection.json`, `objective` and `max_new_states`, all identical across policies.
   - **`remote_live`:** run it on the edge box against the tunnel.
   - **`offline_batch`:**
     1. `rsync -a runs/q <trajectory dirs> PEAR_HOST:<repo>/runs/`;
     2. run it on the PEAR machine with `"collect_only": true` in the plan;
     3. `rsync -a PEAR_HOST:<repo>/runs/q/labels runs/q/`;
     4. run the fit stage on the edge box.
5. **Fit each policy's labels** with the Stage-2 winning arm (`fit_arm.py --features runs/q/labels/<objective>/features.pt ...`), evaluate on starts 30–49 as in Stage 5, then:

```bash
.venv/bin/python experiments/real/select_best.py --evals runs/eval/stage3_query --baseline ensemble \
    --meta runs/meta.json --out runs/selection/stage3_query
```

   Fill `teacher_hours` in `meta.json` from the labeling logs.

## 7. Stage 3b: D3 handoff (needs PEAR; a live takeover needs `remote_live`)

1. **Build the runner.** Copy `scripts/simple_live_handoff.py` to `experiments/real/live_handoff_adaptive.py` and insert `AdaptiveOwnerPolicy` exactly as the docstring of `experiments/real/handoff_adapter.py` shows: `step()` at each macro boundary, then `select_owner`, `issue_ticket` and `dispatch`; `on_label` for each PEAR answer; `end_episode` for hindsight labels.
   - Use `teacher_live=False` under `offline_batch`; owner `"halt"` means end the episode safely and log the state.
   - Use `ensemble_heads` = the five bootstrap heads from `ensemble_query_selection.py`'s output for the `adaptive_ensemble` configuration.
2. **Configurations** (`opd_control/handoff/controller.py` `HandoffConfig`):

| name | settings |
|---|---|
| `scheduled` | `mode="scheduled"` (the proposal plan) |
| `adaptive_ensemble` | `mode="adaptive", query="epistemic"` with `ensemble_heads` |
| `adaptive_hybrid` | `mode="adaptive", query="hybrid"` (audits + takeover gate + separate hindsight budget) |

3. **Runs.** Use starts 30–49, in-distribution first. Then run an OOD condition: a camera or lighting perturbation, or an Object task the student never saw. Use the same OOD for every configuration. Write `runs/handoff/<name>/summary.json`:

```json
{"link": "remote_live", "episodes": 20, "successes": 0, "teacher_calls": 0, "teacher_macros": 0,
 "halts": 0, "ood": {"episodes": 10, "successes": 0},
 "latency_ms": {"p50": 0, "p95": 0, "p99": 0}}
```

## 8. Write the eval document

```bash
.venv/bin/python experiments/real/make_report.py --runs runs --out docs/final-eval.md
```

Then edit **only the top of** `docs/final-eval.md` and add a section `## Decision summary`. Write it in plain sentences, at most 12 lines:
1. **The final choice for D1, D2 and D3**, each in one sentence with its held-out number and CI.
2. **Which baselines were kept and why**, for example "no arm met p < 0.10 after Holm correction".
3. **Every rejected deploy or anomaly**, plus any deviation from this runbook (budget shortfalls, reruns, changed `fresh_frac`).
4. **What the result does not show**, for example "20 starts cannot detect differences below about 25 points".

Do not restate tables, round away failures, or call a non-significant difference an improvement. Then
commit `docs/final-eval.md` and any new `experiments/real/*.py` on a branch, and ask the user before pushing.

## 9. Time box and priorities

If time runs short, do the steps in this order and report which were skipped:
1. Stage 2. It is the cheapest, and it addresses the observed OPD regression.
2. The Stage-3b `scheduled` vs `adaptive_ensemble` comparison, in-distribution and OOD.
3. Stage 3a.
4. `adaptive_hybrid`.

## 10. Troubleshooting

| symptom | cause | action |
|---|---|---|
| `Parent objective or feature dimensions differ` | arm objective ≠ parent objective | use the matching `mse`/`forward_kl` arm variant |
| gate says "fewer than 4 fresh labels" | too few non-demonstration states | `fresh_frac` 0.4, or collect more states; report it |
| PEAR timeouts or invalid JSON | reasoning cap, quarantine | the team's validator handles it; count excluded labels in `meta.json` |
| CUDA OOM on the edge box | stale process, or PEAR started there by mistake | `nvidia-smi`, kill stale jobs; PEAR must not run on the 4090 |
| held-out evaluation differs between reruns | nondeterministic simulator trajectories | keep the first run; the team observed this (`docs/scheduler-interface.md`) |
