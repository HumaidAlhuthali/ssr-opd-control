# Agent runbook: run the deferred scheduler/OPD experiments on the 4090 and write the final eval

**Audience: a coding agent (Claude Code, Codex) operating this repository on the team's machines.**

Follow the steps in order and do not skip the checks. When a step fails, stop and report three things:
- the exact command;
- the error;
- the last 30 lines of the log.

Do not improvise a different experiment.

Background reading:
- `docs/experiment-workflow.md`: the human overview.
- `docs/opd-sim-results.md`: the simulator evidence behind every default.
- `docs/scheduler_design.md`: why the scheduler is built this way.

## 0. What you are deciding, and which starts you may touch

The simulator already chose a design. This runbook tests the claims where the real system is most likely to
disagree with the simulator, then confirms the final design once, on data nobody tuned on.

| ID | Real check | Simulator claim under test | Why the real result may differ |
|---|---|---|---|
| R1 | Deploy-gate validity + forgetting | The non-inferiority gate blocks regressions at no cost | The simulator almost never regressed; the real system went 10/10 → 6/10. Fresh-label loss may not predict closed-loop success. |
| R2 | Update budget / overfitting | A fixed ~4 updates per new label is fine; more updates don't help | Real fits are full-batch on tens of states; the team saw regularization matter (6/16 vs 1/16) |
| R3 | Objective and PEAR draws | Two-draw NLL > MSE, accept-self; two draws > one draw | Real head is a 6-D arm mixture + gripper classifier; the team's small results were mixed (MSE 2/4 vs NLL 1/4) |
| R4 | Sample weights | NLL-gap weights help; LEPIG alone hurts | Real 128-d hidden layer over 5–7k-d features, tiny datasets |
| R5 | Replay and forgetting | Keep every label; no replay forgets | The real shared MLP may forget more or less across tasks |
| R6 | Takeover signal validity | Ensemble disagreement detects OOD | Frozen VLM features may barely move under a real visual shift |
| R7 | Latency under concurrent training | Inference is never delayed by training | Real CPU/GPU contention on the edge box |
| S3 | Query policy and live handoff | Ensemble gate beats the proposal schedule, especially under OOD | Real PEAR latency and real failures |
| **S4** | **Final confirmation** | **Recommended system > proposal baseline** | Produces the **only numbers you may report as the final result** |

**Start split.** LIBERO has 50 initial states per task. Decide this before running anything and record it in `runs/meta.json`.

| Set | Starts | Use |
|---|---|---|
| Tuning / data | Object1 TRAIN0–9 | rollouts, query selection, PEAR labels, debugging |
| **Selection** | Object1 **VAL10–29** | every comparison in R1–R6 and S3 (choosing settings) |
| **Confirmation** | Object1 **30–49** plus **1–2 related LIBERO-Object tasks never used by anyone** (starts 30–49) | **S4 only, run once** |
| Old task (forgetting) | Object0 VAL10–29 (native evaluation) + Object0 labeled states never trained on (`retention` file) | R1, R5, S4 |

**If the team already used Object1 30–49:** Phase 3 evaluated initialization recipes there. Say so in the report. If
any setting in *this* runbook was chosen using 30–49, confirm on the new related tasks only.

**Primary metric:** unassisted native success on the selection set (R1–R5, S3a). For S3b and S4 it is
deployed success, including takeovers and halts.

## 1. Ground rules (non-negotiable)

1. **Never touch the confirmation set before Stage 4.** That means no rollouts, labels, evaluation or debugging on it.
2. **Never edit the decision rules after seeing results.** That covers `select_best.py`, `gate_check.py` and `signal_check.py`.
3. **Do not use `fit_arm.py --refit-all`.** The deployed head must be exactly the head the gate judged. The held-out fresh labels become training data in the *next* round.
4. **Never deploy a head whose `fit.json` says `"deploy": false`.** For R1 you must still *evaluate* rejected heads; label them "rejected (evaluated for gate validation only)".
5. **Equal budgets.**
   - Arms in one comparison share the parent, the labels, the retention file and the evaluation starts.
   - Record in `runs/meta.json`: PEAR model, precision, reasoning effort, temperature, draws per state, seconds per label and link mode.
6. **Do not modify team code** under `scripts/` or `src/`. New code goes in `experiments/real/`.
7. **Keep all artifacts under `runs/`.** Commit code and `docs/final-eval.md` on a branch, and ask before pushing.
8. **PEAR never runs on the 4090.** Before every GPU job, check `nvidia-smi` on the edge box: there must be no stray processes.

## 2. Setup

### 2a. Edge box (RTX 4090)

```bash
git clone https://github.com/sagrawal0410/ssr-opd-control.git && cd ssr-opd-control      # or pull latest
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -e ".[dev,vlm]"
.venv/bin/python -m pytest -q tests/test_opd_sim.py      # must pass
.venv/bin/python -m pytest -q                            # full suite: report failures, do not fix team code
export PYTHONPATH=src:scripts                            # every experiments/real command below needs this
```

Set up LIBERO with the team's tooling (`scripts/setup_robotics_4090.py`, `docs/robotics-status.md`).

**Sanity check:**
- Evaluate `docs/assets/simple-opd-2.2b/demo18-mse-executed.pt` on Object1 TRAIN0 with the team's evaluation. The recorded result is success at about 108 steps; stop if it fails.
- Find the command the team used for paired Object1 evaluations in `docs/phased-opd-status.md` and the scripts it names. Write it down as `EVAL_CMD`.

**Evaluation output contract for this runbook:** every evaluation writes `outcomes.json`, a list of
`{"start": <int>, "success": <bool>}`, into the directory named in the step.

### 2b. PEAR machine and link

Serve PEAR with vLLM per `docs/teacher-4090.md`, or PEAR's own launcher on Blackwell. Use the team's settings:
temperature 0.3, medium reasoning, 2 draws per state. Check it with `curl -s http://127.0.0.1:8000/v1/models` on the PEAR machine.

**Prefer `remote_live`.** In the simulator (E7), offline batch labeling learned 0.09–0.12 worse with 2× the labels.
- **`remote_live`:** run `ssh -N -L 127.0.0.1:18080:127.0.0.1:8000 USER@PEAR_HOST`, then check it from the edge box with `curl -s http://127.0.0.1:18080/v1/models`.
- **`offline_batch`:** the repo and LIBERO assets must also exist on the PEAR machine. Labeling runs there on copied trajectories.

## 3. Stage 0: profiling (≈1 h) and R7: latency under concurrent training (≈30 min)

1. Run the team's profilers on the edge box (`scripts/profile_pear_student.py`, `scripts/profile_shadow_student.py`; read `--help`).
2. Time 10 PEAR labels of TRAIN states with the team's teacher client. Do not train on them.
3. Write `runs/profile/profile.json` using the keys below, with `null` for anything not measured:

```json
{"edge_gpu": "RTX 4090", "student": "SmolVLM2-2.2B-Instruct + StableMacroHead",
 "encoder_head_ms_p50": null, "encoder_head_ms_p99": null, "peak_cuda_gib": null,
 "head_update_ms_cpu": null, "pear_machine_gpu": null, "pear_precision": null,
 "pear_seconds_per_label_k2_p50": null, "pear_seconds_per_label_k2_p95": null,
 "link_mode": "remote_live | offline_batch", "pear_reasoning": "medium", "pear_temperature": 0.3}
```

4. **R7, concurrency.** Repeat the inference profile while a head fit runs continuously on the CPU:

```bash
( for i in $(seq 1 1000); do .venv/bin/python experiments/real/fit_arm.py --features $LABELS --parent $PARENT \
    --arm experiments/real/arms/R2_updates/upd1600.json --output /tmp/r7fit >/dev/null 2>&1; done ) &
FITPID=$!
# ... run the same inference profiler as in step 1 ...
kill $FITPID
```

   Write `runs/checks/timing/timing.json` with `{"p50_alone_ms", "p99_alone_ms", "p50_concurrent_ms", "p99_concurrent_ms", "macro_deadline_ms", "pass"}`.
   - **Pass:** concurrent p99 is at most 1.1 × the solo p99 and below the macro deadline.
   - **If it fails:** pin fitting to fewer CPU threads (`torch.set_num_threads(2)` via `OMP_NUM_THREADS=2`) and repeat. Report both runs.

## 4. Stage 1 (optional): simulator pre-screen

```bash
.venv/bin/python -m opd_sim.experiments --seeds 8 --out runs/opd_sim      # CPU, ~10 min
```

## 5. Stage 2: real checks R1–R5 (no new PEAR labels; edge box)

### 5.1 Inputs

- **`LABELS`:** the newest Object1 correction-round feature file from `scripts/simple_student_corrections.py`, `<round>/<objective>/features.pt`.
  - It needs at least 16 correction (non-demonstration) states. If one round has fewer, merge rounds with the same parent.
  - Check: `python -c "import torch;d=torch.load('$LABELS',weights_only=True);print(sum(r['origin']!='demonstration' for r in d['rows']))"`.
- **`PARENT`:** the NLL checkpoint that collected `LABELS`.
- **`MSE_PARENT`:** the matching MSE checkpoint, for `R3_objective/mse_baseline.json` and `final/proposal.json`.
- **`RETENTION`:** old-task labeled states that `LABELS` does NOT contain:

```bash
.venv/bin/python experiments/real/subset_features.py --input <Object0 labeled feature file> \
    --output runs/retention_object0.pt --where task_id=<Object0 task id> --exclude-features $LABELS
```

  Check: at least 8 rows. If there are none, label 8–16 Object0 TRAIN states with PEAR (record the cost) and keep them out of every training set.

### 5.2 Fit every arm

Each folder in `experiments/real/arms/` changes one setting against an identical `baseline.json`.

```bash
for ARM in experiments/real/arms/R*/*.json; do
  CHK=$(basename $(dirname $ARM)); N=$(basename $ARM .json); P=$PARENT
  grep -q '"objective": "mse"' $ARM && P=$MSE_PARENT
  .venv/bin/python experiments/real/fit_arm.py --features $LABELS --parent $P --arm $ARM \
      --retention-features runs/retention_object0.pt --output runs/arms/$CHK/$N
done
```

**Check:** every `runs/arms/*/*/fit.json` exists.
- Write down every arm whose gate reason says "fewer than 4 fresh labels". That means `LABELS` is too small for gate validation: merge another round (5.1).

**Fit seeds:** repeat the loop with `"seed": 11` and `"seed": 23` (edit copies of the arm JSONs into `runs/arms_seed11/...`) **for R1 and R2 only**. Fits are cheap, and these two checks are the most seed-sensitive.

### 5.3 Native evaluation on the selection set

Evaluate in this order, which is also the priority if time runs out: R1, R2, R5, R3, R4.

1. **The parent once:** run `EVAL_CMD` with `$PARENT` on Object1 VAL10–29 → `runs/eval/parent/outcomes.json`. Copy that directory to `runs/eval/<CHK>/parent/` for every check.
2. **The `baseline` arm once** (it's identical in every folder) → `runs/eval/R1_gate/baseline/`. Copy it to the other `runs/eval/<CHK>/baseline/` directories.
3. **Every other head, deployed or rejected:** `runs/arms/<CHK>/<N>/head.pt` → `runs/eval/<CHK>/<N>/`.
4. **Old task (forgetting)**, for every head in R1 and R5: Object0 VAL10–29 → `runs/eval_old/<CHK>/<N>/`. Also evaluate the parent once and copy it to `runs/eval_old/<CHK>/parent/`.

**Cost:** about 20 heads × 20 starts × about 45 s ≈ 5 h, plus about 1.5 h for the old task. There are no PEAR calls.

### 5.4 Per-check selection

```bash
for CHK in R1_gate R2_updates R3_objective R4_weights R5_replay; do
  .venv/bin/python experiments/real/select_best.py --evals runs/eval/$CHK --baseline baseline \
      --meta runs/meta.json --out runs/selection/$CHK
done
```

`runs/meta.json` maps arm names to `{"teacher_hours": 0, "updates": <updates_used from fit.json>, "rejected_deploys": <true if fit.json deploy is false>}`.
`select_best.py` ignores the `parent` directory automatically (`--exclude parent`).

### 5.5 R1: is the gate valid, and does it stop forgetting?

```bash
.venv/bin/python experiments/real/gate_check.py --fits runs/arms/R1_gate --evals runs/eval/R1_gate \
    --old-evals runs/eval_old/R1_gate --out runs/checks/gate_R1
# use EVERY fitted head as a test case for the gate (counterfactual verdicts from stored fresh-label losses):
mkdir -p runs/arms_all runs/eval_all runs/eval_old_all
cp -r runs/arms/R*/* runs/arms_all/; cp -r runs/eval/R*/* runs/eval_all/; cp -r runs/eval_old/R*/* runs/eval_old_all/
.venv/bin/python experiments/real/gate_check.py --fits runs/arms_all --evals runs/eval_all \
    --old-evals runs/eval_old_all --out runs/checks/gate
```

The second call merges heads across checks. Arm names are unique across the R2–R5 folders except `baseline`, which is identical everywhere.

**Read `runs/checks/gate/gate_check.md`:**
- **"gate VALID: no missed regressions":** keep `promotion: gated` with `t_min = 1.0`.
- **Missed regressions:** re-decide from the stored losses with a stricter threshold. This needs no refits:

```bash
.venv/bin/python experiments/real/gate_check.py --fits runs/arms_all --evals runs/eval_all --old-evals runs/eval_old_all --t-min 0.5 --out runs/checks/gate_t05
```

  Use the loosest `t_min` with zero missed regressions, and record it. If even `t_min 0` misses a regression, the gate is not predictive on this task: say so. The final system then needs a short native check before deploying (5 TRAIN starts) instead of the fresh-label gate.
- **Forgetting:** any head with old-task Δ ≤ −2 that the gate (including retention) did not reject is a forgetting miss. Report it explicitly.

### 5.6 Freeze the recommended fitting recipe

Edit `experiments/real/arms/final/recommended.json`, changing settings **only** where a check's `select_best`
picked a non-baseline winner (Holm p < 0.10). Otherwise keep the simulator default already in the file:
- **R2 → `max_updates` / `updates_per_new_label`.** If `upd1600` regresses vs baseline, that confirms overfitting and favors per-label budgets.
- **R3 → `objective`, `draws`.** If MSE wins, the final system must use an MSE parent.
- **R4 → `selection`.**
- **R5 → `replay`.**
- **R1 → `promotion`** and the `t_min` from 5.5.

Commit this file before Stage 3 (`git commit -m "Freeze recommended fit recipe from Stage 2"`). This is the freeze.

## 6. Stage 3: takeover signal (R6), query policy (S3a) and live handoff (S3b)

### 6.1 R6: does the takeover signal detect real OOD? (no PEAR, about 1 h)

1. **Define the OOD condition before running:** a camera or lighting perturbation available in the LIBERO wrapper, or one LIBERO-Object task the student never saw. Record it in `meta.json`. It must be the same condition for every OOD run in S3 and S4.
2. **Student-only rollouts** with the frozen recommended head (or `PARENT`, if the head isn't fitted yet) on Object1 VAL10–29, in-distribution and under OOD. Use the team's collection tooling: trajectories with `turn-*/features.pt`. Save to `runs/traj/val_ind/` and `runs/traj/val_ood/`.
3. **Fit the five bootstrap heads** (`scripts/ensemble_query_selection.py` with the usual plan; its output directory contains `head-*.pt`).
4. **Run the check:**

```bash
.venv/bin/python experiments/real/signal_check.py --parent <head> --features $LABELS \
    --ensemble-dir runs/q/ensemble --in-dist runs/traj/val_ind/* --ood runs/traj/val_ood/* \
    --labels $LABELS --out runs/checks/signal
```

**Result → configuration** (the rule is in the script docstring):

| `signal_check.md` result | S3b configuration |
|---|---|
| Ensemble (or Laplace) qualifies | `adaptive_gate` with that signal |
| No signal qualifies | `adaptive_audit` instead (`query="audit"`: random audits + regression, no takeovers) |

### 6.2 S3a: which states go to PEAR (needs PEAR)

1. **Student-only rollouts** of the frozen head on TRAIN2–9 (the format `ensemble_query_selection.py` expects).
2. **Plan file `runs/q/plan.json`:** same keys as `ensemble_query_selection.py` (`features`, `training_indices`, `objective`, `trajectories`, `task_id`, `states_per_episode: 4`) plus `"parent": <frozen head>`.
3. **Rank states per policy:**

```bash
for POL in ensemble lepig random; do
  .venv/bin/python experiments/real/rank_queries.py --plan runs/q/plan.json --policy $POL --output runs/q/$POL
done
```

4. **Label** with `scripts/simple_student_corrections.py`. Use one arm per policy, with identical `max_new_states` and `objective`.
   - **`remote_live`:** run it on the edge box against the tunnel.
   - **`offline_batch`:** `rsync` `runs/q` and the trajectories to the PEAR machine, run it there with `"collect_only": true`, and `rsync` the labels back.
5. **Fit** each policy's labels with `experiments/real/arms/final/recommended.json`. Evaluate on VAL10–29 into `runs/eval/S3_query/<pol>/`.
6. **Select:**

```bash
.venv/bin/python experiments/real/select_best.py --evals runs/eval/S3_query --baseline ensemble \
    --meta runs/meta.json --out runs/selection/stage3_query
```

Record `teacher_hours` per policy in `meta.json`.

### 6.3 S3b: live handoff (needs `remote_live` for takeovers)

1. **Build the runner.** Copy `scripts/simple_live_handoff.py` to `experiments/real/live_handoff_adaptive.py` and insert `AdaptiveOwnerPolicy` as its docstring shows (`experiments/real/handoff_adapter.py`).
   - Under `offline_batch`, use `teacher_live=False`. Owner `"halt"` means: end the episode safely and log the state.
2. **Configurations** (`HandoffConfig`):

| name | settings |
|---|---|
| `scheduled` | `mode="scheduled"` (the proposal) |
| `adaptive_gate` | `mode="adaptive", query="epistemic"`, score = the signal chosen in 6.1 (`ensemble_heads=` for ensemble) |
| `adaptive_audit` | `mode="adaptive", query="audit"` (only if no signal qualified) |

3. **Run** each configuration on Object1 VAL10–29, in-distribution, then the same starts under OOD.
4. **Write** `runs/handoff/<name>/summary.json`:

```json
{"link": "remote_live", "episodes": 20, "successes": 0, "teacher_calls": 0, "teacher_macros": 0,
 "halts": 0, "ood": {"episodes": 20, "successes": 0}, "latency_ms": {"p50": 0, "p95": 0, "p99": 0}}
```

5. **Choose** the configuration with the highest deployed success at PEAR calls within 10% of the others. If PEAR calls differ by more than 10%, don't choose; report the tradeoff. Commit the chosen `HandoffConfig` in `experiments/real/arms/final/handoff.json`. This is the second freeze.

## 7. Stage 4: final confirmation, the ONLY final result (needs PEAR)

**The two systems**, both frozen before you start:

| | proposal | recommended |
|---|---|---|
| fit | `final/proposal.json` (MSE parent) | `final/recommended.json` (as frozen in 5.6) |
| query policy | `ensemble` (team's current) | S3a winner |
| handoff | `scheduled` | `final/handoff.json` |
| gate | none | gated, with retention |

**Protocol.** For each system, run 3 rounds. Do this on Object1 and on each extra related task, using that task's TRAIN starts. Give both systems the same `max_new_states` per round.
1. Rollouts of the current deployed head under the system's handoff, on TRAIN starts.
2. Query selection with the system's policy, then PEAR labels (K=2).
3. `fit_arm.py` with the system's arm, the deployed head as parent, and `--retention-features` covering all earlier tasks' held-out states.
4. Deploy only if `fit.json` says `deploy: true`; otherwise keep the head.
5. Record PEAR calls, PEAR-hours and halts.

**Seeds:** run the fitting with 3 seeds (`seed` 7, 11, 23) for the final round. Evaluate all three, and report the mean plus each seed.

**Evaluate once** on the confirmation set, in-distribution and under the fixed OOD condition:
- Object1 starts 30–49;
- each related task's starts 30–49.

Write into `runs/eval/final/<system>[_seed<k>]/` and `runs/final/handoff/<system>/summary.json`. Then:

```bash
.venv/bin/python experiments/real/select_best.py --evals runs/eval/final --baseline proposal \
    --meta runs/meta.json --out runs/selection/final
```

Never rerun Stage 4 to get a better number. If a run crashes, rerun that start only, and report it.

## 8. Write the eval document

```bash
.venv/bin/python experiments/real/make_report.py --runs runs --out docs/final-eval.md
```

Then edit **only** the top of `docs/final-eval.md` and add `## Decision summary`. Write at most 15 lines, in plain sentences:
1. **The final result**, from section 5 (Stage 4) only. Give recommended vs proposal: success, 95% CI, Holm p, PEAR-hours, in-distribution and OOD.
2. **For each check R1–R7:** confirmed / contradicted / inconclusive vs the simulator, in one sentence each with the real number.
3. **What the gate did:** missed regressions, false alarms, forgetting misses.
4. **Every anomaly or deviation:** label shortfalls, reruns, changed thresholds, prior use of starts 30–49.
5. **What the evidence cannot show.** For example, 20 starts cannot detect differences under about 25 points.

Do not round away failures or call non-significant differences improvements. Commit on a branch and ask before pushing.

## 9. Time box and priorities

| Priority | Steps | Approx. cost |
|---|---|---|
| 1 | R1 + R2 + R5 (fits, VAL evaluation, gate check) | about 4 h, no PEAR |
| 2 | R7 latency | about 30 min |
| 3 | R6 signal check | about 1 h, no PEAR |
| 4 | **Stage 4 confirmation** | 3 rounds × 2 systems × 32 states × 2 draws, plus about 3 h of evaluation |
| 5 | S3b live handoff | — |
| 6 | R3, R4, S3a | — |

If time runs out, skip from the bottom of this table and report exactly what was skipped. **Without Stage 4 there is no final result**, only ablations.

## 10. Troubleshooting

| symptom | cause | action |
|---|---|---|
| `Parent objective or feature dimensions differ` | arm objective ≠ parent objective | use `MSE_PARENT` for MSE arms |
| gate says "fewer than 4 fresh labels" | too few correction states | merge rounds (5.1); report it |
| retention file has 0 rows | all Object0 states are in `LABELS` | label 8–16 Object0 TRAIN states, held out (5.1) |
| PEAR timeouts or invalid JSON | reasoning cap, quarantine | the team's validator handles it; count exclusions in `meta.json` |
| CUDA OOM on the edge box | stale process | `nvidia-smi`; kill stale jobs; PEAR must not be on the 4090 |
| native results differ between reruns | simulator nondeterminism (`docs/scheduler-interface.md`) | keep the first run; report it |
