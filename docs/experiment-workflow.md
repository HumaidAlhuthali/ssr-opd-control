# Scheduler + OPD experiment workflow (for whoever runs the RTX 4090)

This is the end-to-end procedure to test the scheduler's decisions on the real system and pick the
best one. It has three stages. Stage 1 runs on any CPU in about 10 minutes. Stage 2 needs the 4090
but **no new PEAR labels**. Stage 3 needs PEAR. Run them in order: each stage narrows what the next,
expensive stage has to test.

| Decision under test | Where it lives | Stage |
|---|---|---|
| Training objective (MSE, two-draw NLL, accept-self, best-of-K, ramp) | `experiments/real/fit_arm.py` `objective` | 1, 2 |
| Which labeled states to train on (uniform, NLL, LEPIG, NLL×LEPIG) | `fit_arm.py` `selection` -> `train_head(state_weights=...)` | 1, 2 |
| Replay buffer (all, FIFO, balanced, LEPIG-curated) | `fit_arm.py` `replay` | 1, 2 |
| Whether to train / when to stop, and whether to deploy the result | `fit_arm.py` `decision`, `promotion` | 1, 2 |
| Which states to send to PEAR | `experiments/real/rank_queries.py --policy` | 1, 3 |
| Who acts: handoff, takeover on OOD, hindsight relabeling | `experiments/real/handoff_adapter.py` + `opd_control/handoff/controller.py` | 1, 3 |

All real-system code keeps the team's file contracts:
- `rank_queries.py` writes the same `selection.json` as `scripts/ensemble_query_selection.py`.
- `simple_student_corrections.py` labels those states unchanged and writes `<arm>/features.pt`.
- `fit_arm.py` reads that file and calls the team's `train_head`, then writes a normal portable checkpoint.
- `evaluate_simple_libero.py` (or the Object1 held-out evaluation) evaluates that checkpoint.
- `select_best.py` reads the evaluation JSON.

## Machines, links and time budget

**Two machines. PEAR never runs on the 4090.**

| Machine | Runs | Notes |
|---|---|---|
| **Edge box (RTX 4090)** | LIBERO, the frozen SmolVLM encoder, the student head, rollouts, evaluation, head fitting | 2.2B encoder + head ≈ 4.3 GB and 83–86 ms per macro; 500M ≈ 1.3 GB and 51 ms. Head updates ≈ 2 ms on CPU. |
| **PEAR machine (offline or remote)** | PEAR-27B behind vLLM (`docs/teacher-4090.md` recipe, or PEAR's own launcher on Blackwell) | Measure and record its seconds per label for 1 and 2 draws; every PEAR-hour number below scales with it. |

**Pick one link mode per experiment and record it. Prefer `remote_live`:** in the simulator (E7), offline batch labeling learned about 0.09–0.12 worse, even with 2× the labels.
- **`remote_live`:** the edge box reaches the PEAR server over the network (SSH tunnel in `docs/teacher-4090.md`). Labels are asynchronous and never stall the robot. A handoff takeover pauses the simulator until PEAR answers, which is fine in LIBERO.
- **`offline_batch`:** no live link. Labeling is a file exchange per round:
  1. rollouts on the edge box;
  2. `rsync` the trajectories to the PEAR machine;
  3. `simple_student_corrections.py` with `"collect_only": true` there;
  4. `rsync` the labeled `<arm>/` directories back;
  5. fit on the edge box.

  Nobody can take over mid-episode. The handoff's takeover becomes "halt safely and queue the state". `AdaptiveOwnerPolicy(teacher_live=False)` returns owner `"halt"`, and the simulator models this as `RunConfig(teacher="offline_batch")`.

**Time.** PEAR dominates. One labeling round of 32 states × 2 draws costs about 70 PEAR-minutes at the 4090-measured 134 s per label. It costs much less on a faster PEAR machine: PEAR's README reports 220–260 tokens/s on an RTX 5090, versus 31 tokens/s on the 4090. Fitting a head costs seconds, and held-out evaluation costs about 15 minutes per arm on the 4090.

## Stage 0: setup and checks (30 minutes)

```bash
uv pip install -e ".[dev]"            # team deps + edge_scheduler, opd_control, opd_sim, experiments
python -m pytest -q tests/test_opd_sim.py          # new scheduler components (12 tests, CPU)
python -m pytest -q                                # full suite
```

Edge box: the robotics setup the team already uses (`scripts/setup_robotics_4090.py`). PEAR machine:
the vLLM server per `docs/teacher-4090.md` (or PEAR's own launcher on a Blackwell GPU). Pin `PEAR_MODEL`, reasoning effort and temperature, and record
them with every run. A change in teacher settings changes the teacher distribution.

## Stage 1: simulator pre-screen (any CPU, about 10 minutes)

```bash
python -m opd_sim.experiments --seeds 8 --out runs/opd_sim
```

`opd_sim` is a fast stand-in calibrated to the measured numbers above. It has:
- 3 scenes × 4 related task families;
- a reasoning teacher whose sampled trace picks one valid mode, with about 76% success;
- a Gaussian-mixture student head;
- labels that cost 55–120 s each, from a PEAR machine that is separate from the 4090, either remote-live or offline-batch;
- an OOD shift at the end.

Each experiment changes one decision against a fixed reference, over 8 paired seeds. The results and
how to read them are in [`docs/opd-sim-results.md`](opd-sim-results.md). Use them only to choose which
arms are worth spending PEAR time on. They are not evidence about LIBERO.

## Stages 2–4 on the real system

The exact commands are in [`docs/agent-runbook.md`](agent-runbook.md). Below is the plan and the reasoning behind it.

**Start split.** LIBERO has 50 initial states per task. Fix this split before anything runs:

| Set | Starts | Use |
|---|---|---|
| Data | Object1 TRAIN0–9 | rollouts, labels, query selection |
| Selection | Object1 VAL10–29 | every comparison that chooses a setting |
| Confirmation | Object1 30–49 plus 1–2 related LIBERO-Object tasks nobody has used | the final result only, run once |
| Old task | Object0 VAL10–29 plus held-out Object0 labeled states | forgetting checks |

Selecting and reporting on the same starts would inflate the winner's score, so the final result never comes from a set used for selection.

**Stage 2: real checks R1–R5.** These need no new PEAR labels. Each check changes one fitting setting against an identical baseline (`experiments/real/arms/R*/`). They target the simulator claims most likely to differ on the real system.

| Check | Question | Why it may differ from the simulator |
|---|---|---|
| R1 | Is the deploy gate valid, and does it stop forgetting? | The simulator never regressed; the real system did (10/10 → 6/10) |
| R2 | Update budget and overfitting | Real fits are full-batch on tens of states |
| R3 | MSE vs NLL; one vs two PEAR draws at equal cost | Real 6-D arm + gripper head; the team's small results were mixed |
| R4 | Sample weights (NLL gap, LEPIG, error) | Real hidden layer and tiny datasets |
| R5 | Replay and forgetting | Real cross-task interference |

**The gate check (R1)** compares two things for every fitted head:
- **the gate's verdict.** The gate tests non-inferiority on fresh new-task labels *and* on held-out old-task labels; the old-task part is the retention / forgetting guard.
- **what actually happened** in native episodes, on the new task and on the old task.

It counts **missed regressions** (the gate deployed a head that got worse) and **false alarms** (it rejected a head that got better). If the gate misses regressions, the threshold is tightened from stored losses with no refitting. If no threshold works, the gate is replaced by a short native check before each deploy.

**Stage 3: closed-loop checks.**
- **R6, OOD signal (no PEAR).** Does the ensemble or Laplace signal actually separate real OOD states (AUROC ≥ 0.70)? If not, the handoff uses audits plus regression instead of takeovers.
- **R7, latency.** Is inference latency unchanged while fitting runs concurrently?
- **S3a, query policy.** Ensemble vs LEPIG vs random.
- **S3b, live handoff.** The proposal schedule vs the adaptive controller.

**Stage 4: the confirmation that counts.**
1. Freeze both the recommended system and the proposal baseline.
2. Run each end to end for 3 rounds of rollouts → PEAR labels → fit → gate, with an equal PEAR budget.
3. Fit 3 seeds in the final round.
4. Evaluate once on the confirmation set, in-distribution and under one OOD condition fixed in advance.

**Only Stage 4's numbers are the system's result.** Stages 2–3 are ablations that explain the choices.

## What to report

`experiments/real/make_report.py` writes `docs/final-eval.md` with these sections:
1. Setup and timing.
2. The R1–R5 ablations, the gate-validity table and R7 latency.
3. The query policy and the R6 signal check.
4. The handoff.
5. **The final result** (Stage 4 only).
6. The chosen settings.

The runbook says how to write the plain-language decision summary at the top.

## Where each design choice came from

[`docs/opd-sim-results.md`](opd-sim-results.md) has the simulator evidence behind each default.
[`docs/scheduler_design.md`](scheduler_design.md) has the rationale for the scheduler's timing and safety design.
