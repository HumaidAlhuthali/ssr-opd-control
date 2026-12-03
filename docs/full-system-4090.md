# Full on-device system on the RTX 4090: final design and poster run plan

**For:** an agent on the contributor's machine with the RTX 4090 where Phases 2–5 ran.
**Goal:** run the full closed-loop system on the 4090 and produce poster results in about 3.5 hours, most important first.

Read sections 0–2 fully before running anything. Sections 3–8 are the run steps in priority order.

---

## 0. Ground rules

1. **PEAR never runs on the 4090.**
   - PEAR runs on the separate PEAR machine (e.g. the ORCD H200 job used for Job 2).
   - The team scripts call `http://127.0.0.1:8000/v1` with model name `pear-27b-nvfp4-550e58fc-low`, so reach PEAR through an SSH tunnel (section 3).
2. **Use the Python environment that produced Phases 3–5 on this machine.**
   - A different torch/transformers build once produced 0/625 successes.
   - P0 includes an exact reproduction check. If it fails, stop and fix the environment.
3. **Start splits on Object1 (task_id 1). Never mix them up.**

   | Starts | Used for |
   |---|---|
   | TRAIN 2–9 | Student rollouts that decide what to ask PEAR for |
   | VAL 10–29 | The deploy gate (choosing heads) |
   | 30–49 | Reporting deployed heads only. Never use them to choose anything. |

4. **Keep everything.**
   - Never delete failed runs, and report every arm including bad ones.
   - Log a timestamp for every step (section 5.0).
5. **Time boxes.** If a step overruns its box by more than 50%, stop it, record what finished, and move to the next priority.
6. **Git.** Work on branch `poster-runs-20261202`. Do not push unless the user says so.
7. **Superseded arms.** Do not use `experiments/real/arms/final/` or the R1–R5 arm folders. They use the old recipe. Use `arms/live/` and `arms/F_fair/`.

---

## 1. The system being deployed

### 1.1 Where everything runs

| Component | Where | Measured cost |
|---|---|---|
| **Live student.** Frozen SmolVLM2-2.2B encoder (GPU) and a 1.88M-parameter action head (CPU). One decision per macro action. | 4090 | 75–85 ms per decision, 4.3 GB (Phase 4) |
| **Shadow training.** Head only: AdamW, minibatch 16, NLL on two PEAR draws, on the GPU. | 4090 | 1.25 ms per update, +60 MB GPU memory (Phase 4) |
| **Closed-loop gate episodes.** Candidate heads drive student-only episodes and share the one frozen encoder. | 4090 | One encoder forward per decision; about 8 MB per extra head |
| **Scheduler.** Single GPU owner; `edge_scheduler.ResourceGate` plus a token bucket. | 4090 (CPU) | Microseconds per decision |
| **Uncertainty scoring, tiering, replay pool.** Last-layer Laplace variance. | 4090 (CPU) | Milliseconds |
| **PEAR-27B teacher.** Full demonstrations and single-step corrections. | Separate GPU machine | 69 s p50 / 214 s p95 per two-draw call (H200, Job 2) |

### 1.2 How the device schedules several heavy jobs at once (the TinyML core)

**Priority classes:**

| Priority | Work | When it runs |
|---|---|---|
| P0 | Live decision | Every macro boundary; nothing may delay it |
| P1 | Atomic head swap | Right after a live decision only; 9 ms p50 |
| P2 | Gate decisions | One encoder forward each, in idle gaps |
| P3 | Training chunks | 10 updates each, in idle gaps |
| P4 | Scoring and buffer upkeep | CPU background |

**Rules:**
- **Admission control.** A non-live op starts only if `now + upper_bound(op) + guard < next live release`. The upper bound is the measured p99 × 1.3. This is `ResourceGate.admit_atomic_step`.
- **Budget and safety.** A token bucket caps learning GPU time per minute. A deadline miss trips a 5 s cooldown on learning, never on inference.
- **Idle time.** One decision per macro is about 14 native steps. LIBERO's default controller runs at 20 Hz, so that is about 0.7 s of robot motion per decision; check the env's `control_freq` and set `--period-ms` to match. So roughly 85% of each period is GPU idle time available for learning and gating.
- **CPU isolation.** The unscheduled CPU fit slowed decisions 8.1× (R7). Background training runs on the GPU in chunks, and CPU work is thread-capped.

### 1.3 The learning loop: demonstration-heavy, uncertainty-tiered

Each round:

1. **Student acts.** The deployed head drives student-only episodes on TRAIN 2–9.
2. **Score.** Every visited state gets the deployed head's Laplace variance. This was the best real uncertainty signal in R6: AUROC 0.74, Spearman 0.62 with the actual action error.
3. **Tier D, full demonstration.** A failed episode containing a state in the top 5% of uncertainty gets a full PEAR demonstration from reset on that start, kept only if it succeeds. Budget: up to 3 demonstrations in round 1, then 2 per round (front-loaded).
4. **Tier C, single-step correction.** States in the top 12% from the other failed episodes get two-draw PEAR labels: at most 3 per episode, at least 2 turns apart.
5. **Pool rule.**
   - Demonstrations must be at least 75% of training states; `tier_requests.py` caps corrections to guarantee it.
   - Demonstrations weigh 2:1 in training (the team recipe).
6. **Fit candidates.** Fresh refit of the whole pool with the team recipe:
   - minibatch 16, AdamW with weight decay 0.01, cosine learning rate 3e-4 → 1e-5, dropout 0.1, input jitter 0.02;
   - objective NLL on two draws;
   - 400 updates with seeds 7 and 11, and 1,600 updates if time allows.
7. **Closed-loop gate.** Each candidate drives 20 student-only episodes on VAL 10–29. The best candidate deploys only if it scores at least 2 more successes than the current head; otherwise the current head stays.
8. **Swap and report.** Swap the winner in, and report it once on starts 30–49.

**Why demonstration-heavy:**
- The team's matched Phase 3 test scored demos32 16/20 vs corrections32 2/20.
- demos32's gain over warm18 (10/40) holds across three seeds: 27, 28 and 22 of 40.
- Single-step corrections remain in the loop, capped at 25%. P3 re-tests them fairly.

**Why a closed-loop gate:**
- In R1, the open-loop fresh-label loss predicted native success at only Spearman 0.14.
- Closed-loop success on starts 10–29 predicted success on 30–49 at Spearman 0.84 across 29 real heads.

### 1.4 Handoff

- **To the teacher.** A start the student fails with extreme uncertainty is handed to the teacher for a whole episode from reset. That episode is the Tier D demonstration.
- **No per-state takeovers.** There is no instant mid-episode takeover from an uncertainty signal: no signal qualified in R6, and mid-episode rescues did not help in Phase 5.
- **Back to the student.** The student takes a start back once a gated head improves on it.

### 1.5 Already measured vs measured in this run

| Already measured | Measured in this run |
|---|---|
| Inference cost, update cost, swap, memory (Phase 4, team profiler) | **P1:** the same workload under our ResourceGate vs unscheduled, with gate load, energy and CPU load |
| PEAR latency (H200) | **P2:** live continual rounds with tiered PEAR requests and the closed-loop gate |
| demos32 vs warm18 (3 seeds) | **P3:** a fair corrections test with the team recipe |
| — | **P4:** compressed replay memory and the footprint figure |

**Honest scope:**
- P1 replays archived observations (no live physics) with replayed PEAR latencies.
- P2 runs real episodes, but its steps are separate processes run in order. They are not all inside one scheduler process yet; that integration is next week's work.
- State both of these on the poster.

---

## 2. Run plan at a glance

| Priority | Block | Time box | Needs PEAR | Poster output |
|---|---|---|---|---|
| **P0** | Preflight, PEAR tunnel, reproduction check (warm18 on VAL 10–29) | 0:00–0:25 | tunnel only | Runtime verified; warm18 gate baseline |
| **P1** | Full-loop stress test: solo / scheduled / unscheduled / unscheduled_cpu | 0:25–1:10 | no (replayed) | **Headline TinyML table** |
| **P2** | Live continual run, rounds 1 and 2 (round 3 if time) | 1:10–3:15 | yes | **Headline learning curve** and gate table |
| **P3** | Fair corrections rerun: fits on CPU, evaluations while P2 waits on PEAR | inside P2 | no | Fairness table |
| **P4** | Footprint figure (no runs) and compressed replay (2 evaluations) | inside P2 | no | TinyML extras |
| **P5** | Object2 and forgetting; 10 Hz worst-case stress | only if ≥ 60 min left | yes / no | Bonus |
| — | Fill the poster tables (section 9) | 3:15–3:30 | — | Final |

**Parallelism:**
- While P2 waits on PEAR (demonstrations take about 15–25 min), the GPU is mostly idle, so run P3 and P4 evaluations then. Use at most 2 evaluation processes at once, at about 4.5 GB each.
- **Never run anything else during P1.** The harness refuses to start if other GPU processes exist.

---

## 3. P0: preflight (25 min)

```bash
cd ~/ssr-opd-control                      # the checkout where Phases 2-5 ran
git fetch origin && git checkout -b poster-runs-20261202 origin/<branch with these tools>
export PYTHONPATH=src:scripts:.:experiments/real
PY=.venv/bin/python                       # the env used for Phase 3-5 encodes/evals on this box; verify below
A=docs/assets/multi-budget-opd
WARM=$PWD/$A/warm/22b-forward_kl.pt;            WARM_F=$PWD/$A/warm/22b-forward_kl-features.pt
DEMO32=$PWD/$A/budget50/22b-off-policy-forward_kl.pt; DEMO32_F=$PWD/$A/budget50/22b-off-policy-forward_kl-features.pt
OPD32_F=$PWD/$A/budget50/22b-on-policy-forward_kl-features.pt
mkdir -p runs/live runs/stress runs/fair runs/extras
log(){ echo "{\"t\":$(date +%s),\"event\":\"$1\"}" >> runs/live/timeline.jsonl; }
log p0_start
nvidia-smi                                # nothing else may be running on the 4090
```

**1. PEAR tunnel.**
- Start the PEAR server on the PEAR machine with the same served model name the team used (`pear-27b-nvfp4-550e58fc-low`; see `scripts/serve_pear_4090_vllm.sh` / the Job 2 setup).
- Then, on the 4090:

```bash
ssh -f -N -L 8000:127.0.0.1:8000 <user>@<pear-host>        # keep it running
curl -s http://127.0.0.1:8000/v1/models | head -c 400        # must list pear-27b-nvfp4-550e58fc-low
$PY - <<'EOF'      # scripts only read ready["dispatch_deadline"]; create it ONLY after the curl works
import json, time; t = time.time()
json.dump(dict(ready_epoch=t, dispatch_deadline=t + 5*3600, cleanup_deadline=t + 5*3600 + 60),
          open("runs/live/ready.json", "w"))
EOF
```

**2. Plan templates.** Use this machine's paths.
- **Evaluation template.**
  - Copy `docs/assets/simple-opd-2.2b/eval-plan.example.json` to `runs/live/eval-template.json`.
  - Set `pear_root` and `native_python` to the values in `docs/assets/simple-handoff/object1-paired-20261202/plan.json`.
  - Set `model.path` to the local SmolVLM2-2.2B path used by the Phase 3 2.2B evaluations: `grep -rl SmolVLM2-2.2B runs/phased-opd-20261202/phase3/*/plan.json`.
  - Keep `"device": "cuda"` and `"canonical_gripper_history": true`.
- **Demonstration-collection template.** The Phase 3 plan for `scripts/collect_pear_trajectories.py`; find it with `grep -l '"max_macros"' runs/phased-opd-20261202/*/*/plan.json`.
  - Copy it to `runs/live/demo-template.json`.
  - Point `server_ready` at `runs/live/ready.json`.
  - Keep `orientation_reference` as in Phase 3.
- **Correction template.** The Phase 3 or 5 plan for `scripts/simple_student_corrections.py`; find it with `grep -l '"selection_rule"' runs/phased-opd-20261202/*/*/plan.json`.
  - Copy it to `runs/live/corr-template.json`.
  - Point `server_ready` at the new ready file.

**3. Reproduction check, which doubles as the round-0 gate baseline.**

```bash
$PY experiments/real/make_plan.py --template runs/live/eval-template.json --arm warm18=$WARM --task 1 --starts 10-29 \
    --out runs/live/plans/gate-r0.json
$PY scripts/simple_vlm_experiment.py evaluate --plan runs/live/plans/gate-r0.json --output runs/live/eval/gate-r0
log p0_done
```

- **Expect 5/20.** It matches the 4090 and ORCD runs. The first episode also gives you the seconds per episode, which you need to size P2.
- **If it's not 5/20:** stop and fix the environment or plan (see troubleshooting). Every number after this depends on it.

---

## 4. P1: full-loop stress test, the headline TinyML result (45 min)

**Plan.** Use the Phase 4 profiler plan for the 2.2B model: `runs/phased-opd-20261202/phase4/22b/plan.json`. If it isn't there, it is the `plan.json` saved next to the Phase 4 `profile.json` listed in `docs/assets/simple-handoff/concurrent-scheduler-profile.json` → `registry`.

**Before running:**
- PEAR's tunnel may stay up, but no GPU job may run on the 4090.
- Make sure no evaluation is still running.

```bash
P4PLAN=runs/phased-opd-20261202/phase4/22b/plan.json
log p1_start
$PY experiments/real/stress_test.py --plan $P4PLAN --mode solo            --seconds 300 --output runs/stress/solo
$PY experiments/real/stress_test.py --plan $P4PLAN --mode scheduled       --seconds 600 --output runs/stress/scheduled
$PY experiments/real/stress_test.py --plan $P4PLAN --mode unscheduled     --seconds 600 --output runs/stress/unscheduled
$PY experiments/real/stress_test.py --plan $P4PLAN --mode unscheduled_cpu --seconds 300 --output runs/stress/unscheduled_cpu
$PY experiments/real/stress_test.py --summarize runs/stress/solo runs/stress/scheduled runs/stress/unscheduled \
    runs/stress/unscheduled_cpu --output runs/stress/summary
log p1_done
```

**What the modes do.** Defaults: one decision every 800 ms (one macro), 100 ms deadline, 2 candidates × 400 updates per replayed PEAR arrival, then 280 gate decisions per candidate (20 episodes × about 14 decisions), then a swap.
- `scheduled`: every non-live op goes through `ResourceGate`.
- `unscheduled`: the identical ops run as soon as they exist.
- `unscheduled_cpu`: the R7 failure mode, with full-batch CPU fits on all threads.

**Read `runs/stress/summary/stress.md` and check:**
- **Scheduled.** 0 deadline misses (or at most 0.5%) and p99 ≤ 100 ms. Report p99 vs solo.
- **Unscheduled modes.** Report misses and p99. The expected result is many misses, especially `unscheduled_cpu`.
- **Throughput.** Compare updates per hour, gate decisions per hour and rounds completed between scheduled and unscheduled.
  - Claim "same learning throughput" only if scheduled completes at least 80% of unscheduled's rounds.
  - If it doesn't, rerun scheduled once with `--budget-ms-per-min 54000` and report both runs.
- **Energy and memory.**
  - J per decision and J per update above solo (from `nvidia-smi` power at 100 ms).
  - Average power, GPU memory, and `torch_peak_allocated_mb_above_inference` (training memory overhead).
- **Swaps.** Count and p50 ms.

**Optional, only if P5 time remains:** a 10 Hz worst case, with every 100 ms a decision.

```bash
$PY experiments/real/stress_test.py --plan $P4PLAN --mode scheduled   --period-ms 100 --chunk-updates 2 --seconds 300 --output runs/stress/scheduled_10hz
$PY experiments/real/stress_test.py --plan $P4PLAN --mode unscheduled --period-ms 100 --chunk-updates 2 --seconds 300 --output runs/stress/unscheduled_10hz
```

At 10 Hz there is only about 15 ms of slack per period. Expect the scheduler to defer gate work to protect deadlines. That is the correct behavior; report it as such.

---

## 5. P2: live continual run, the headline learning result (about 2 h)

### 5.0 State and logging

Keep `runs/live/state.json` up to date by hand or with a small script:

```json
{"round": 0, "deployed": "<abs path to WARM>", "pool": "<abs path to WARM_F>", "pool_demo_states": 18,
 "pool_corrections": 0, "gate_dir": "runs/live/eval/gate-r0/warm18", "gate_successes": 5,
 "report_30_49": "5/20 (known: Phase 3)"}
```

Call `log <event>` at every step. The wall-clock curve on the poster comes from `timeline.jsonl`.

### 5.1 One round (repeat for r = 1, 2, 3 while time remains; about 60–75 min each)

Set `R=1`, and set `H`, `P`, `D` (demonstration states in the pool) and `C` (correction states in the pool) from `state.json`.

**Step 1. Student rollouts on TRAIN 2–9 (about 5–8 min, GPU).**

```bash
log r${R}_rollouts
$PY experiments/real/make_plan.py --template runs/live/eval-template.json --arm cur=$H --task 1 --starts 2-9 \
    --out runs/live/plans/r$R-train.json
$PY scripts/simple_vlm_experiment.py evaluate --plan runs/live/plans/r$R-train.json --output runs/live/r$R/train
```

**Step 2. Tiered requests (1 min, CPU).**

```bash
MAXD=$([ $R = 1 ] && echo 3 || echo 2)
$PY experiments/real/tier_requests.py --head $H --features $P --episodes runs/live/r$R/train/cur/*/ \
    --pool-demo-states $D --pool-corrections $C --max-demos $MAXD --demo-share 0.75 --out runs/live/r$R/requests.json
```

- `requests.json` lists demonstration starts (`demos[].trial_id`) and correction turns (`corrections[].trajectory/turns`).
- If `demos` is empty while there are failed episodes, rerun with `--demo-q 0.90` and note it.
- If every TRAIN episode succeeded, skip to the gate with the current pool. Training on TRAIN 2–9 failures is no longer possible; switch tiering to TRAIN 0–1 plus any failing gate starts, and note it.

**Step 3. PEAR collection (about 15–25 min wall; run demonstrations and corrections in parallel; P3 and P4 evaluations meanwhile).**

- **3a. Demonstrations.** One `collect_pear_trajectories.py` process per requested start, at most 3 at once.
  - Each plan is `demo-template.json` with `cases: [{"name": "r<R>-demo-train<T>", "task_id": 1, "trial_id": <T>}]`, with no `student_prefix` (from reset).
  - Output: `runs/live/r$R/demos/train<T>`.
  - Keep only clean successes. Failed or timed-out demonstrations are recorded but never trained on.
- **3b. Corrections.** One `simple_student_corrections.py` process per `requests.corrections` entry. The plan is `corr-template.json` with:
  - `"task_id": 1`, `"server_ready": "runs/live/ready.json"`, `"wall_seconds": 1800`, `"updates": 50`;
  - `"arms": [{"objective": "forward_kl", "checkpoint": "<H, same absolute path as in step 1>", "trajectory": "<entry.trajectory>", "turns": <entry.turns>, "selection_rule": "laplace-tier-c", "target_samples": 2}]`.

  The script requires the trajectory to come from a completed, teacher-free evaluation of exactly this checkpoint. Step 1 provides that. Its output `.../forward_kl/features.pt` holds H's pool plus the accepted corrections. Its own fitted heads are ignored.

- If corrections fail to wire within 10 minutes, skip them this round and say so. Demonstrations are the majority of the pool anyway.

**Step 4. Encode new demonstrations (about 3 min, GPU).**

```bash
cat > runs/live/plans/r$R-encode.json <<EOF
{"model": <copy "model" from eval-template.json>, "device": "cuda", "canonical_gripper_history": true,
 "episodes": [{"path": "runs/live/r$R/demos/train<T>/<case dir>", "origin": "demonstration",
               "name": "r$R-demo-train<T>", "require_clean_success": true}]}
EOF
$PY scripts/simple_vlm_experiment.py encode --plan runs/live/plans/r$R-encode.json --output runs/live/r$R/demo_enc
```

List only successful demonstration directories (each one's `summary.json` has `success` and `clean` true).

**Step 5. Merge the pool and check the demonstration share (1 min).**

```bash
$PY experiments/real/merge_features.py --inputs $P runs/live/r$R/demo_enc/features.pt runs/live/r$R/corr*/forward_kl/features.pt \
    --output runs/live/r$R/pool.pt
```

`pool.pt.json` must show `demo_share` ≥ 0.75. If it doesn't, drop the lowest-scored correction files and re-merge.

**Step 6. Fit candidates (1–3 min, CPU).**

```bash
for c in fresh_u400_s7 fresh_u400_s11; do      # add fresh_u1600_s7 if episodes take < 20 s
  $PY experiments/real/fit_arm.py --features runs/live/r$R/pool.pt --arm experiments/real/arms/live/$c.json \
      --output runs/live/r$R/cand/$c
done
```

**Step 7. Closed-loop gate on VAL 10–29 (about 15–30 min, GPU; one process per candidate in parallel, at most 2).**

```bash
for c in fresh_u400_s7 fresh_u400_s11; do
  $PY experiments/real/make_plan.py --template runs/live/eval-template.json --arm $c=runs/live/r$R/cand/$c/head.pt \
      --task 1 --starts 10-29 --out runs/live/plans/r$R-gate-$c.json
  $PY scripts/simple_vlm_experiment.py evaluate --plan runs/live/plans/r$R-gate-$c.json --output runs/live/r$R/gate/$c &
done; wait
$PY experiments/real/gate_decide.py --current <state.gate_dir> \
    --candidates runs/live/r$R/gate/fresh_u400_s7/fresh_u400_s7 runs/live/r$R/gate/fresh_u400_s11/fresh_u400_s11 \
    --margin 2 --out runs/live/r$R/gate.json
```

**Step 8. Deploy and report.**
- If `gate.json` says deploy, update `state.json`:
  - deployed → `cand/<chosen>/head.pt`, pool → `runs/live/r$R/pool.pt`;
  - the demonstration and correction counts from `pool.pt.json`;
  - `gate_dir` → the chosen candidate's gate directory, and `gate_successes`.
- Then evaluate the new head once on starts 30–49 (20 episodes) and record it.
- If it doesn't deploy, keep the current head, but still adopt the merged pool for the next round. The data is good even if this round's fit was not.

**Step 9. Round log.** Append to `runs/live/rounds.jsonl`:
- round number and the wall-clock start and end;
- PEAR calls: demonstration turns requested plus correction attempts;
- demonstrations attempted and succeeded; corrections accepted;
- pool states, demonstration share;
- every candidate's gate score with gained and lost starts and p-value, and the deploy decision;
- the deployed head's VAL and 30–49 scores;
- teacher-driven macros (turns in demonstration episodes) vs student-driven macros (turns in that round's student episodes).

---

## 6. P3: fair corrections rerun (fits on CPU, evaluations in P2's idle windows)

**Question.** With the team's recipe (fresh fit, 2:1 weights, 3 seeds), do corrections match demonstrations at an equal state count (32 vs 32)?

```bash
for s in 7 11 23; do $PY experiments/real/fit_arm.py --features $OPD32_F --arm experiments/real/arms/F_fair/fresh_s$s.json --output runs/fair/corr_fresh_s$s; done
for s in 7 11;    do $PY experiments/real/fit_arm.py --features $OPD32_F --parent $WARM --arm experiments/real/arms/F_fair/parent_s$s.json --output runs/fair/corr_parent_s$s; done
$PY experiments/real/fit_arm.py --features $DEMO32_F --arm experiments/real/arms/F_fair/fresh_s7.json --output runs/fair/demo_fresh_s7   # recipe check
```

Evaluate all 6 heads on VAL 10–29, using 2 plans of 3 arms each with `make_plan.py`, and run them while PEAR is busy.

**Compare against:**
- the team's demos32 fits on VAL 10–29: 11 (seed 7), 15 (seed 11) and 9 (seed 23) of 20;
- `demo_fresh_s7`, which checks that our recipe reproduces theirs.

**Decision rule, fixed now:** corrections count as competitive if the mean of `corr_fresh_s*` is at least the demos32 mean minus 1. Otherwise demonstration-heavy stays. Report every head either way.

---

## 7. P4: TinyML extras (cheap)

**a. Footprint figure (no runs).**
- Plot success against memory and latency for the 500M and 2.2B students.
- Sources:
  - `docs/assets/simple-handoff/concurrent-scheduler-profile.json`: peak memory 1.10 vs 4.56 GB; decision p99 51.7 vs 76.7 ms solo, 70.1 vs 91.7 ms with shadow training;
  - `docs/phased-opd-status.md`, Phase 3 table: NLL on demonstrations scored 5/20 (500M) vs 16/20 (2.2B) on 30–49.

**b. Compressed replay memory.**

```bash
for m in fp16 int8; do
  $PY experiments/real/compress_features.py --input $DEMO32_F --mode $m --output runs/extras/demo32_$m.pt
  $PY experiments/real/fit_arm.py --features runs/extras/demo32_$m.pt --arm experiments/real/arms/F_fair/fresh_s7.json --output runs/extras/demo32_${m}_s7
done
```

- Evaluate both heads on VAL 10–29 and compare to `runs/fair/demo_fresh_s7` (fp32).
- Report MB per 1,000 states from `*.pt.json`:
  - fp32: 27.5 MB;
  - int8: about 9.2 MB (continuous features compressed; gripper and history fields kept exact).
- Report success alongside. Locally, the int8-trained head's actions differed from the fp32 head's by 3 cm on average, so only the closed-loop result decides.

---

## 8. P5: only if at least 60 min remain

**a. Object2 and forgetting.**
- Use the best deployed Object1 head.
- Collect at least 3 Object2 PEAR demonstrations on TRAIN starts. One demonstration scored 0/20 in Job 2.
- Merge them into the pool and fit candidates.
- Gate on both tasks:
  - Object2 VAL 10–29 must gain at least 2;
  - Object1 VAL 10–29 must not lose 2 or more. Use `gate_decide.py --old-current/--old-candidates`.
- This is the first forgetting test where the old task's success isn't at the floor.

**b. 10 Hz worst-case stress** (section 4, optional).

**Not in this window (next week):**
- INT8 or 4-bit weights for the frozen encoder, with the head retrained on the quantized features;
- running P2 inside one scheduler process;
- Jetson.

---

## 9. Poster outputs and the claims allowed

| Poster item | Source |
|---|---|
| **Headline TinyML table:** decision p50/p99, misses, swap ms, learning memory, J per decision and per update, updates/h, gate decisions/h for solo / scheduled / unscheduled / unscheduled_cpu | `runs/stress/summary/stress.md` |
| **Learning curve:** deployed success (VAL gate score and the 30–49 report) against wall-clock hours since P2 start, plus teacher share of macros and PEAR calls per hour | `runs/live/rounds.jsonl`, `timeline.jsonl` |
| **Gate table:** each round's candidates, gained and lost starts, p-value, decision | `runs/live/r*/gate.json` |
| **Fair corrections table** | P3 evaluations |
| **Footprint and compressed-replay figure** | P4 |
| **System diagram** | Section 1 |

**Allowed claims, with these exact caveats:**
- **"On-device learning without missing deadlines."** Only if scheduled shows 0 misses. State "archived-observation replay with replayed PEAR latencies."
- **"Continual improvement across N rounds."** Only for rounds where the gate deployed. Give n = 20 starts per head, and note that VAL 10–29 is the gate set while 30–49 is the report set.
- **Report every round, including rounds where nothing deployed.** "The gate kept the current head" is a result.
- **Do not call** anything a final or confirmatory result. Starts 30–49 were used in earlier development.

---

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `Checkpoint and live encoder differ` | `model.path`/`revision` or `canonical_gripper_history` differ from the Phase 3 plans. Copy them exactly. |
| `KeyError: encoder_device` or `training_features` | The head was fitted by an old `fit_arm.py`. Refit with this branch, which writes both fields. |
| `Rollout is not from the declared parent` | The correction plan's `checkpoint` string must equal the evaluation plan's arm checkpoint path exactly. |
| PEAR timeouts | Check the tunnel (`curl`), and that `dispatch_deadline` in `ready.json` is still in the future. |
| `Other GPU processes are running` (P1) | Stop evaluations on the 4090 first. The PEAR tunnel is fine. |
| Episodes take more than 40 s | Gate with 1 candidate. If still too slow, gate on VAL 10–19 with `--margin 1`, and say so on the poster. |
| Out of time | Priority: P1 > P2 round 1 > P2 round 2 > P3 > P4 > P5. |
