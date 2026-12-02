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

## Stage 2: fitting decisions on existing labels (4090 for evaluation only, no PEAR)

Every fitting-side decision can be compared on the same labels. Only the held-out evaluation needs
the GPU, at about 15 minutes per arm for 20 starts.

1. Pick a labeled feature file and its parent.
   - **Example:** the most recent Object1 correction round's `<arm>/features.pt` from `simple_student_corrections.py`, with the parent checkpoint that collected it.
   - **Smoke test:** `docs/assets/simple-opd/demo18-two-draw-features.pt` with `demo18-nll.pt`.
2. Fit each arm on CPU, which takes seconds per arm:

```bash
F=runs/<round>/forward_kl/features.pt; P=<parent>.pt
for ARM in experiments/real/arms/*.json; do
  python experiments/real/fit_arm.py --features $F --parent $P --arm $ARM \
         --output runs/arms/$(basename $ARM .json) --refit-all
done
```

The arms in `experiments/real/arms/` are:
- **`baseline`:** the team's current fit, MSE or NLL with 400 fixed updates, uniform weights, all replay, no gate.
- **`nll_lepig_weights`:** the same with NLL×LEPIG state weights.
- **`calibrated_gated`:**
  - stops fitting when the loss on held-out fresh labels stops improving;
  - deploys only if a paired test on those fresh labels shows t > 1.
- **`balanced_replay`** and **`lepig_replay`:** the replay-buffer variants.
- **`accept_self`:** speculative self-distillation.

`fit.json` in each arm directory records:
- the updates used;
- the weights;
- the gate verdict (`deploy`).

**Never deploy an arm whose gate said `deploy: false`.** Report it as "rejected" and keep the parent.

3. Evaluate every deployed head on the frozen held-out starts. For Object1 these are starts 30–49; keep them frozen. Use the same evaluation the team used for Phase 3. Write each arm's outputs under `runs/eval/<arm>/`.
4. Select:

```bash
python experiments/real/select_best.py --evals runs/eval --baseline baseline --meta runs/meta.json --out runs/selection
```

`meta.json` maps each arm to `{teacher_hours, updates, rejected_deploys}`. The selection rule was fixed before any held-out evaluation:
1. Eligible arms have equal PEAR budgets and no rejected deploys.
2. Each arm is compared with the baseline using an exact one-sided McNemar test on paired starts, Holm-adjusted across arms.
3. The winner must have p < 0.10, otherwise **keep the baseline**.

## Stage 3: query and handoff decisions (needs PEAR)

**Which states to label.** These arms differ in which states get labeled, so each one needs its own PEAR round.

```bash
# 1. student-only rollouts of the Stage-2 winner on TRAIN2-9 (team's collection/eval scripts)
# 2. rank candidate states per policy (same plan JSON as ensemble_query_selection.py, plus "parent")
for POL in ensemble lepig random; do
  python experiments/real/rank_queries.py --plan runs/q/plan.json --policy $POL --output runs/q/$POL
done
# 3. label each policy's selection with PEAR (unchanged team script; arms[].selection -> runs/q/$POL/selection.json)
#    remote_live: run it on the edge box against the tunneled PEAR URL
#    offline_batch: rsync runs/q and the trajectories to the PEAR machine, run it there, rsync runs/q/labels back
python scripts/simple_student_corrections.py --plan runs/q/corrections-plan.json --output runs/q/labels
# 4. fit each with the Stage-2 winning recipe (fit_arm.py), 5. evaluate held-out, 6. select_best.py
```

- **Budget:** about 3 policies × 32 states × 2 draws ≈ 96 PEAR calls per round. Multiply by the PEAR machine's measured seconds per label.
- **Matched budgets:** keep `states_per_episode` and `max_new_states` identical across policies.

**Who acts (handoff).** A live takeover needs `remote_live`. Under `offline_batch` the same controller
turns takeovers into safe halts plus queued labels, so compare the two link modes too (simulator E7).
Use `AdaptiveOwnerPolicy` in the live loop (`scripts/simple_live_handoff.py`). The integration is about five lines; see the docstring in `experiments/real/handoff_adapter.py`. The live loop must use the team's own calls: `select_owner`, `issue_ticket` and `dispatch`.

**Configurations to compare on the same held-out starts:**
1. **`scheduled`:** the proposal plan. Teacher-dominated, then 1-in-10 student steps rising each episode, then student-primary with fixed 1-in-7 audits and no way back.
2. **`adaptive` + `hybrid`:**
   - competence-driven phases;
   - random audits for an unbiased competence estimate;
   - a Laplace-epistemic takeover gate, so the teacher acts on OOD states;
   - hindsight labels of the last 4 student states of failed episodes;
   - a regression to the trial phase when audited acceptance or success drops.
3. Optional **`adaptive` + `ensemble` gate:** the team's EnsembleDAgger score as the takeover signal.

**Also run an OOD condition,** such as a camera, lighting or object-position perturbation, or an unseen Object task.

**Report:**
- deployed success;
- PEAR calls and teacher-executed macros;
- the share of takeovers on OOD versus in-distribution states;
- observation-to-command latency, split by student-executed, teacher-takeover and all macros.

## What to report (the poster and paper tables)

1. **Learning per teacher label.** Unassisted held-out success against cumulative PEAR labels and PEAR-hours, one line per arm (`select_best.py` tables plus each arm's `fit.json`).
2. **Safety of updates.** For each arm:
   - how many fits the gate rejected;
   - held-out success of rejected heads, if you evaluate them anyway as a check.

   This is the evidence that the gate prevents the 10/10 → 6/10 regression the team observed.
3. **Handoff:** deployed success, teacher fraction, OOD takeover share and latency percentiles.
4. **Compute:** CPU fit seconds per arm, edge-box GPU memory, the PEAR machine's seconds per label, and the link mode.

## Where each design choice came from

[`docs/opd-sim-results.md`](opd-sim-results.md) has the simulator evidence behind each default.
[`docs/scheduler_design.md`](scheduler_design.md) has the rationale for the scheduler's timing and safety design.
