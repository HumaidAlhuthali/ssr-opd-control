# Edge scheduler: design notes, deviations, limitations

Companion to `edge_opd_scheduler_claude_implementation_spec.md` (the handoff spec). This records what
was built, where it deliberately differs from the spec, and what is still a stand-in.

## How the pieces fit together (read this first)

The scheduler answers four questions, in a fixed order of authority:
- **Is it safe to touch the GPU right now?**
- **Is training worth anything right now?**
- **Which data should a training step use?**
- **Should the result be deployed?**

The handoff controller answers a fifth question, who acts and when to ask PEAR. The two meet through labels and through the GPU.

**1. Inference safety comes first and is never traded away.** A single loop owns every GPU submission,
so nothing can sneak onto the GPU behind the scheduler's back. A ready student inference always runs
before anything else. A launched GPU kernel cannot be preempted, so the only safe moment to decide is
before launch. That is why training is cut into atomic operations (one optimizer step or one probe),
each admitted separately by the `ResourceGate`.

The gate admits an operation only if it will finish before the next inference is released:
`now + worst-case duration + guard < next release`. The worst case is the larger of the profiled 99th
percentile × 1.3 and the slowest of the last 8 runs, because one measured tail beats a nice average. An
operation that has never been profiled is refused, because the gate cannot bound what it has not measured.

Memory headroom, thermal state, telemetry validity and a circuit breaker are checked too. A missing
sensor reading counts as unknown, never as zero. Repeated misses or a planner crash latch the breaker,
which stops training rather than risking control. Everything after this point may only *decline*
work; nothing can force work past the gate.

**2. Budgets make compute a fixed, fair resource.** Training draws from a budget:
- the per-minute token bucket, or the front-loadable `HorizonBudget`;
- each operation reserves its worst case up front and is settled to its actual time afterwards.

This guarantees that policies are compared at equal compute and that a burst of training cannot
starve control. `HorizonBudget` exists because a constant per-minute rate can never spend more while
the student is far from the teacher. Instead it gives the run a total budget and a price on GPU time
that rises when spending runs ahead of plan, so spending naturally concentrates where predicted
gains are high: early on, and again after a new task or shift. A reserve is released only over time.

**3. Whether to train is a value decision, made only when it can matter.** Planning happens right
after an inference, when slack is largest. A job is worth running only if its predicted improvement
beats its cost (`H·Ĝ − λF·F̂ − λt·Ĉ > 0`); otherwise the scheduler SKIPs. Forgetting counts only when
it is statistically credible, because noisy probes otherwise invent forgetting.

On the real system, head updates are about 2 ms on CPU, so compute is rarely what makes training a bad
idea; regression is. That is why the deployed rule pools evidence: a few shared coefficients fitted
online on measured held-out gains (`GainCalibrator`) predict each step's gain. Separately, a
**promotion gate** deploys a trained head only if fresh labels it never trained on show it is better.
The shadow head trains; the acting head changes only on evidence.

**4. Which data to train on is chosen by expected information × error.** LEPIG uses a last-layer Fisher
posterior over the trainable head to measure how much a labeled state would reduce uncertainty on
states the robot is visiting now. Multiplying by that state's current loss keeps the scheduler away from
states that are informative but already fit (LEPIG alone) and from states that are wrong but
unlearnable (error priority, which chased the plateaued cluster in the first mock). The replay buffer
keeps a recent window plus a long-term store, and its eviction rule decides what the student can still
rehearse.

**5. Versions and attribution keep measurements honest.** Every training step records the shadow
version and lineage, so a measured gain is never credited to a model it did not come from, even across
a rollback. Probe, training and evaluation data are disjoint.

**Where the handoff meets the scheduler.** The handoff decides who acts and which states go to PEAR.
The scheduler decides what to do with the resulting labels and with the GPU time around them. They
share three things:
- **PEAR labels** (the handoff produces them; the scheduler consumes them);
- **the student's uncertainty** (the same last-layer posterior scores both "ask PEAR here" and "train on this");
- **time, not the GPU.** PEAR runs on a separate machine, so it never competes for the 4090. What the
  two share is the label pipeline. With a live remote PEAR, a takeover pauses the simulator and a label
  arrives asynchronously. With an offline PEAR machine, labels arrive per batch and a takeover becomes a
  safe halt. The scheduler's GPU decisions are therefore only student inference versus local training.

The handoff is still the open design, so the scheduler treats its query policy as an input and keeps it
fixed across scheduler comparisons.

## Control loop (serialized GPU owner)

One loop (`edge_scheduler/runner.py`) owns every GPU submission. Each iteration does, in order:

1. **Ready inference** (EDF queue). Never gated, always wins.
2. **Pending promotion** (shadow → active head swap). Gated; happens only between ops, so never mid-forward.
3. **Next atomic op of the current job**: one per-cluster probe or **one** optimizer step. Every op
   passes the `ResourceGate` and reserves budget tokens, which are reconciled to actual GPU time afterwards.
4. **Plan a new job**, only at an inference-window start (right after an inference completes, when
   slack is largest) and only after any SKIP cooldown.

Otherwise it waits for the next event: the virtual clock jumps; in live mode it sleeps a bounded poll.

A job is `[probe-before per cluster] → K train steps → [probe-after per cluster]`. The probe-before
is skipped when the latest snapshot is of the identical shadow `(lineage, version)`, which is normally
the previous job's probe-after. So steady-state cost is one probe pass per job. Progress is tracked by
step index, so pause/resume cannot repeat a step or double-count an outcome.

## Decisions and deviations from the spec

| Topic | Spec | Here | Why |
|---|---|---|---|
| Exact timing boundary | 4.1 admits on `<=`; test 15.2 says "reaches" → reject | strict `<` (reject at boundary) | the more conservative reading |
| Forgetting term `F_hat` | predict `sum rho*max(0,-delta)` | `sum rho*max(0, -mu_hat - z*sd)` | E[max(0,-δ)] from noisy probes is biased upward by noise alone; in the mock this made F ≈ G and caused spurious SKIPs. Observed forgetting vectors are still logged per job |
| `rho(c)` / "old tasks" | unspecified | long-run (slowly decayed) visitation share, over all clusters | penalizes regressions on historically important clusters more |
| Exploration | ε-greedy among feasible | ε replaces a chosen job; when greedy = SKIP, explore at ε·`skip_exploration_fraction` | rolling ε at every SKIP tick made ~1/3 of all jobs random and *added* compute |
| Planning time | "planning_interval_ms" | plan only at window starts; interval = SKIP cooldown | waking at cooldown expiry planned mid-window, where slack is small, and wrongly filtered most candidates as infeasible |
| `probes.evaluate_every_completed_steps` | 4–8 steps | probe at every job completion (the attribution unit) | 1-step jobs therefore carry a full probe cost. That cost is in `C_hat` and is reported |
| `time_cost_coefficient` | example 1e-4/ms | mock uses 1e-6; λ is swept | at the mock's gain scale (~0.002/job), 1e-4 makes every job a SKIP (spec pitfall 10) |
| Version ids | ints | globally unique ints + `lineage` that changes on rollback | stale outcomes can never be attributed across a rollback |
| Promotion verdicts | promote / reject | promote / **defer** (no gain, no regression) / reject (rollback + cooldown) | "no improvement" shouldn't throw away shadow progress |
| Cooldown after rejection | cooldown | applies to promotion attempts; training continues on the rolled-back shadow | a 10 s training stall per rejection is too costly |

## OPD cost proxy (`opd_cost.py`)

The scheduler needs the *structure* of the costs. Numbers are placeholders until `cli profile` runs.

| objective | remote teacher must | local GPU per step | teacher label latency (proxy) |
|---|---|---|---|
| dagger_mse | generate 1 action chunk | 1× (head fwd+bwd) | rtt + 1 generation ≈ 1.3 s |
| forward_kl (samples, K=4) | generate K samples | 1+0.35(K−1) ≈ 2.05× | rtt + gen·(1+0.25(K−1)) ≈ 2.2 s |
| forward_kl (logits) | score student prefix, export dists | ≈1.2× | rtt + scoring ≈ 0.33 s |
| reverse_kl | score the student's executed tokens (needs logprob access) | ≈1.25× (+ optional extra samples) | rtt + scoring ≈ 0.33 s |

Reverse KL is on-policy, so in the mock its samples lose value faster as the student changes
(`staleness_tau_promotions`: 10 vs 40 promotions). `python -m edge_scheduler.cli costs` prints the
per-device table and whether each step fits the 10 Hz window. Under the placeholders:
- **RTX 5090:** all configurations fit.
- **RTX 4090:** forward-KL K=4 at batch 16 does not fit.
- **Jetson:** a 10 Hz loop has no training window at all, so `configs/jetson_thor.yaml` runs 2.5 Hz with action chunking.

**Replacing proxies with measurements.** `cli profile` runs surrogate ops on the GPU: a frozen
encoder plus a causal-transformer action head with teacher-forced action tokens, sized by flags. Pass
`--set cost_model.source=profile profile_path=runs/profile.json` and the deterministic mock resamples
the measured durations. Bounds are seeded from the same JSON. A profile taken off CUDA is labeled
`target_device_valid=false` and the run logs a warning.

## Mock simulator (`mock_system.py`)

- **Clusters and visitation:** 3 clusters A/B/C with visitation 70/20/10 → 20/20/60 (t=300 s) → 55/35/10 (t=600 s).
- **Learning curves:** `floor + (init−floor)·exp(−rate·n)` per cluster. B has a high floor (plateaus early).
- **Transfer:** ± cross-cluster transfer, with A→C negative.
- **Per-sample value:** discounted by reuse `(1+uses)^−0.5` and by staleness.
- **Probe measurements:** paired probes with fixed per-cluster bias, plus small pair noise.
- **Teacher labels:** a fixed query policy (every 2nd observation), with latency drawn from the objective's teacher model.
- **Evaluation:** `eval_snapshot` reports the active model's ground-truth weighted loss (analysis only; never shown to the planner and not charged).

## Known limitations / not yet integrated

- No real student, teacher, LIBERO or handoff wiring yet. `opd_control/` holds interface stubs; `edge_scheduler/adapters.py` is the bridge and has only a CPU threading test.
- Live mode is single-threaded Python. There are no hard real-time guarantees, and a launched kernel is never preempted. `streams_experimental` is not implemented.
- Energy budget: the plumbing exists (`enforce_energy_budget`), but the per-op energy estimate is a rough `ub × current power` proxy, and the mock reports no power (None, never 0).
- Optional ridge estimator (spec 6.3) not implemented. Spec go/no-go says get EMA working first.
- Probe-loss improvement is a proxy. Nothing here measures task success or teacher calls saved.
- Mock results are engineering tests of scheduler behavior, not evidence about robots.

## Spec §15 test mapping

| # | test file |
|---|---|
| 1 inference priority | test_inference_priority.py |
| 2 deadline calc, 4 unprofiled, 5 memory, 14 telemetry | test_resource_gate.py (+ unprofiled / OOM end-to-end in test_end_to_end_mock.py) |
| 3 atomic yield/resume | test_training_resume.py |
| 6 budget accounting | test_budgets.py |
| 7 value sign, 8 forgetting, 9 cold start | test_value_estimator.py |
| 10 probe isolation | test_probe_isolation.py |
| 11 delayed labels | test_experiences.py |
| 12 version attribution, 13 promotion safety | test_policy_versions.py |
| 15 load surge, 16 thermal, 20 long-run | test_stress.py |
| 17 planner exception / NaN, 18 determinism, 19 fairness | test_end_to_end_mock.py |
| spec 4.3 toy decision | test_planner.py |
| live threading wiring | test_live_adapters.py |
