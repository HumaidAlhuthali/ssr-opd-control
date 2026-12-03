# MIT 6.5940 Final Project — Verified Poster & Presentation Results

**Project:** *On-Policy Distillation for Adaptive Teacher–Student Robot Control*  
**Authors:** Shaurya Agrawal, Suraj Reddy, Humaid Alhuthali  
**Repository:** `https://github.com/sagrawal0410/ssr-opd-control` (latest verified commits: `7301a18` 4090 Phases 2–5B + parent-preservation demos; `b2adc3a` ORCD `R1–R7` runbook validation + receipts)  
**Hardware & Spend:** Local `NVIDIA RTX 4090 24 GB` + MIT ORCD (`NVIDIA L40S 48 GB` & `NVIDIA H200 141 GB`). **Total cloud/Modal spend: `\$0`.**  
**Runtime Integrity:** All reported results ran in exact-matched CUDA environments (`torch 2.13.0+cu130`, `transformers 5.22.2`, `pillow 13.0.0`, `numpy 2.2.6`; ORCD `.venv-cu130` verified vs RTX 4090 at `VLM_semantic_cur` cosine `0.999998`, `Spatial_RGB_cur` diff `0.00000`, and exact step-count reproduction `114/112/115` on starts `30–32`, plus exact `5/20` warm & `11/20` demos32 reproduction on `10–29`). Earlier mismatched `torch 2.11+cu128 / transformers 4.57.6` ORCD runs (`0/625`) are excluded as invalid.  
**Evaluation Split Discipline:** Primary LIBERO task `Object1` (pick cream cheese into basket), evaluated with **teacher assistance disabled (`teacher_calls = 0`)** across two 20-start sets: `30–49` (development/held-out split) and `10–29` (additional frozen split; note `10–19` has historical project use with a numerical teacher, `20–29` untouched — neither is described as globally virgin), plus `N = 40` combined (`10–49`). All $p$-values below are **exact two-sided paired McNemar tests** unless noted.

---

## Executive Takeaway (Honest, Unvarnished Thesis)

1. **What decisively works:** Scaling the frozen VLM backbone (`500M → 2.2B`) and switching from deterministic MSE to **two-draw distributional forward-KL (NLL)** boosts closed-loop native success on `Object1` from **`10/40` (25.0%, warm-start)** and **`11/40` (27.5%, MSE)** to **`25.7/40` (64.2%, 3-seed mean: `27/40`, `28/40`, `22/40`; all 3 seeds $p < 0.005$)**. At matched total PEAR API calls (`R3`), **2 draws on 50% of states beat 1 draw on 100% of states `7/20 vs 1/20` ($p = 0.031$)**.
2. **Real-time systems necessity proven on hardware:** Even on a dedicated **H200 (141 GB)** with zero offload, `Qwen3.8-27B-PEAR-NVFP4` takes **`68.7 s` p50 / `214.5 s` p95** (`n = 87`). Meanwhile, running unscheduled concurrent CPU updates alongside the GPU student (`R7`, L40S) blows up control p99 **`8.10×`** (`48.6 → 393.9 ms`). Our **paced GPU shadow-student scheduler with atomic checkpoint swaps (`Phase 4`, RTX 4090)** keeps `2.2B` student control at **`91.7 ms` p99 (< 10 Hz, `4.31 GiB` VRAM)**.
3. **Honest verdict on Online / On-Policy Distillation (OPD):** Under a frozen VLM + 128-wide single MLP action head (`1.89M` params) at low label budgets (`18–53` states), **no single-step or handoff OPD method reliably beat clean matched-budget off-policy demonstrations (`27/40`) or consistently beat a well-converged `400`-step full-batch `warm18`-only control (`17/40`) across seeds.**
4. **Mechanistic root causes & partial mitigations:** Once the `2.2B` student lifts the object, it succeeds **`94–100%`** of the time; every OPD regression is a **`2–4 cm` pre-grasp XY drift** induced by mixing recovery / `17–25 cm` student-vs-teacher phase-contradiction states (or fumbling demos like `TRAIN2`) into a single small head. Crucially, **open-loop NLL fails to predict closed-loop drift (`R1` Spearman `ρ = 0.14`, UNSAFE)** — even parent-KL anchoring that holds open-loop XYZ drift to **`0.117 cm`** still loses 2/3 parent starts in closed-loop visual feedback (`7301a18`). Filtering failed/disagreeing rescues (`2/40 → 10/40` on 4090; `5/40 → 13/40` on ORCD, $p = 0.0386$), tight Trust-Region KL (`7/40 → 22/40`, holding `16/20` on `30–49`), and Round-1 clean handoff rescue (`9/40 → 13/40`, newly solving `start37` at step 117) mitigate collapse and solve new individual starts, but cannot eliminate single-head interference.

---

## Pillar 1 — Distributional Objective (2-Draw Forward-KL / NLL) & VLM Capacity

### Table 1A: Matched-Budget Objective & Backbone Comparison (`Object1`, CUDA Native Rollouts)

| Model | Arm | States | `30–49` | `10–29` | Combined `N = 40` | 95% Wilson CI | Paired vs `warm18` (McNemar 2-sided) |
|---|---|---:|---:|---:|---:|---|---|
| `500M` | Warmstart MSE | 18 | `7/20` | — | — | — | — |
| `500M` | Warmstart NLL | 18 | `4/20` | `4/20` | `8/40` (20.0%) | `[10.5, 34.8]%` | — |
| `500M` | Off-policy `demos32` MSE / NLL | 32 | `1/20` / `5/20` | — | — | — | — |
| `500M` | On-policy `opd32` MSE / NLL | 32 | `0/20` / `3/20` | — | — | — | — |
| `2.2B` | Warmstart MSE | 18 | `3/20` | `6/20` | `9/40` (22.5%) | `[12.3, 37.5]%` | — |
| `2.2B` | **Warmstart NLL (`warm18`)** | 18 | `5/20` | `5/20` | **`10/40` (25.0%)** | `[14.2, 40.2]%` | reference |
| `2.2B` | Off-policy `demos32` MSE | 32 | `4/20` | `7/20` | **`11/40` (27.5%)** | `[16.1, 42.8]%` | — |
| `2.2B` | **Off-policy `demos32` NLL (`seed 7`)** | 32 | **`16/20`** | **`11/20`** | **`27/40` (67.5%)** | `[52.0, 79.9]%` | **`+17 / -0`, $p = 1.5 \times 10^{-5}$** |
| `2.2B` | **Off-policy `demos32` NLL (`seed 11`)** | 32 | **`13/20`** | **`15/20`** | **`28/40` (70.0%)** | `[54.6, 81.9]%` | **`+19 / -1`, $p = 4.0 \times 10^{-5}$** |
| `2.2B` | **Off-policy `demos32` NLL (`seed 23`)** | 32 | **`13/20`** | **`9/20`** | **`22/40` (55.0%)** | `[39.8, 69.3]%` | **`+14 / -2`, $p = 0.00418$** |
| `2.2B` | **`demos32` NLL (3-Seed Mean)** | 32 | **`14.0/20` (70%)** | **`11.7/20` (58%)** | **`25.7/40` (64.2%)** | range `55–70%` | all 3 seeds $p < 0.005$ |
| `2.2B` | Off-policy `demos53` NLL (+`TRAIN2`) | 53 | `3/20` | — | — | — | regressed vs `demos32` (`TRAIN2` fumbled) |
| `2.2B` | On-policy `opd32` MSE / NLL | 32 | `0/20` / `2/20` | `0/20` / `5/20` | `0/40` / `7/40` | `[8.7, 32.0]%` | regressed vs `warm18` |
| `2.2B` | On-policy `opd53` MSE / NLL | 53 | `1/20` / `2/20` | — | — | — | regressed vs `warm18` |

### Table 1B: Matched-PEAR-Call-Budget 1-Draw vs 2-Draw Ablation (`Job 5 R3`, `Object1 10–29`)

| Arm (`opd32` pool, `parent` init, 400 upd) | PEAR Draws / New State | New States Fitted | Total New PEAR Calls | `Object1 10–29` | Paired vs `one_draw_all` |
|---|---:|---:|---:|---:|---|
| `mse_baseline` | 1 | 10 | 10 | `0/20` (0%) | — |
| `one_draw_all_states` | 1 | 10 | 10 | `1/20` (5%) | reference |
| `baseline` (2-draw, all 10 new) | 2 | 10 | 20 | `1/20` (5%) | — |
| `accept_self` (speculative self-distill) | 2 | 10 (`19` self-acc) | 20 | `2/20` (10%) | — |
| **`two_draw_half_states`** | **2** | **5** | **10 (matched)** | **`7/20` (35%)** | **`+6 / -0`, $p = 0.03125$** |

*(Honest note: `two_draw_half_states` benefits jointly from 2-draw variance supervision and higher demo-anchor fraction `18/23` vs `18/28`.)*

---

## Pillar 2 — Real-Time Systems, Concurrency Scheduling & Hardware Latency

### Table 2: Student Control Latency, Concurrency Contention & Teacher Server Timing

| System Configuration | Hardware | Control Solo `p50 / p95 / p99` | Concurrent `p50 / p95 / p99` | Overhead / Key Metric |
|---|---|---|---|---|
| **Unscheduled CPU `fit_arm` (`R7`, `Job 1`)** | ORCD `L40S 48 GB` (`2.2B`) | `44.2 / 47.2 / 48.6 ms` | **`317.4 / 389.2 / 393.9 ms`** | **`8.10×` p99 slowdown — FAILS 1.1× real-time bound** |
| **Paced GPU Shadow Scheduler (`Phase 4`)** | Local `RTX 4090` (`500M`) | `50.0 / 51.0 / 51.7 ms` | **`59.6 / 68.7 / 70.1 ms`** | `1.36×` p99 (< 10 Hz), `1.065 GiB` VRAM, atomic swap `18.2 ms` |
| **Paced GPU Shadow Scheduler (`Phase 4`)** | Local `RTX 4090` (`2.2B`) | `74.4 / 76.1 / 76.7 ms` | **`74.5 / 90.5 / 91.7 ms`** | **`1.20×` p99 (< 10 Hz)**, `4.307 GiB` VRAM, atomic swap `9.0 ms` |
| **Separate-GPU PEAR Server (`Job 2`)** | ORCD `H200 141 GB` (0 offload) | — | **`68.7 s` p50 / `214.5 s` p95** | `n = 87` calls (`min 15.6 s`, `max 428.2 s`) — ~1,000× slower than control loop |
| **Local PEAR Lease (`Phase 5B`)** | Local `RTX 4090` (0 offload) | — | **`50.8 s` median** | `100` clean K=2 pairs (`104` attempted) in `6755 s` |

- **Bonus systems reliability finding (Cross-Runtime Encoder Drift):** Passing bit-identical RGB images (`Spatial_RGB_cur diff = 0.00000`) through `torch 2.11+cu128 / transformers 4.57.6` vs `torch 2.13+cu130 / transformers 5.22.2` shifted `VLM_semantic_cur` by `max_abs_diff = 2.455` (`cos = 0.9942`), collapsing every 4090-trained head to `0/625`. Pinning exact package versions restored `cos = 0.999998` and exact step counts (`114/112/115`). **Takeaway:** frozen-VLM action heads are tightly coupled to exact VLM inference numerics and must pin encoder runtime hashes at deployment.

---

## Pillar 3 — Complete Online / On-Policy Distillation Ablation Matrix (`2.2B`, `N = 40`)

### Table 3A: Handoff-Rescue OPD (Interactive HG-DAgger) & Multi-Round Continual Learning

| Experiment & Machine | Arm | Clean Rescues | States | `30–49` | `10–29` | Combined `N = 40` | Paired Comparison (McNemar 2-sided) |
|---|---|---:|---:|---:|---:|---:|---|
| 4090 `Phase 5A` | Single-step `500M`-pool unfiltered / filtered | — | 77 / 60 | `1/20` / `0/20` | `1/20` / `0/20` | `2/40` / `0/40` | no gain from 5 cm teacher-disagreement filter |
| 4090 `Phase 5B` | `warm18` + all clean rescue (`TRAIN8`) | 1 (`179` st) | 29 | `1/20` | `1/20` | `2/40` (5.0%) | regressed vs `warm18` (`+2/-10`) |
| 4090 `Phase 5B` | **`warm18` + filtered rescue (`TRAIN8`)** | 1 | 25 | `4/20` | `6/20` | **`10/40` (25.0%)** | ties `warm18` (`+8/-8`); rescues `2/40 → 10/40`; **solves `start37`** |
| 4090 `Phase 5B` | `demos32` + filtered rescue (`TRAIN8`) | 1 | 39 | `10/20` | `5/20` | `15/40` (37.5%) | regressed vs `demos32` (`+5/-17`) |
| ORCD `Job 4` | `warm18` + all rescue (`TRAIN3`) | 1 (`235` st) | 31 | `2/20` | `3/20` | `5/40` (12.5%) | reference for filter |
| ORCD `Job 4` | **`warm18` + filtered rescue (`TRAIN3`)** | 1 | 26 | `5/20` | **`8/20`** | **`13/40` (32.5%)** | **`+10/-2` vs unfiltered ($p = 0.0386$)**; `+9/-6` vs `warm18` ($p = 0.607$) |
| ORCD `Job 4` | `demos32` + filtered rescue (`TRAIN3`) | 1 | 40 | `2/20` | `0/20` | `2/40` (5.0%) | regressed vs `demos32` |
| ORCD `Job 4` | `warm18` + rescue + Shaurya `nll_lepig` | 1 | 31 | `1/20` | `0/20` | `1/40` (2.5%) | `+0/-9` vs `warm18` ($p = 0.0039$) |
| ORCD `Job 6` | `0_warm18` (Round 0) | 0 | 18 | `4/20` | `5/20` | `9/40` (22.5%) | reference |
| ORCD `Job 6` | **`1_online_r1_33st`** (+R1 `TRAIN3` rescue) | 1 (`232` st) | 33 | **`8/20`** | `5/20` | **`13/40` (32.5%)** | `+10/-6` vs `0_warm18` ($p = 0.455$); also solved `2/4 vs 0/4` on `TRAIN6–9` |
| ORCD `Job 6` | `2_online_r2_48st` (+R2 `TRAIN6` rescue) | 2 (`243` st) | 48 | `0/20` | `1/20` | `1/40` (2.5%) | **`+0/-8` vs `0_warm18` ($p = 0.0078$)** — Round-2 continual collapse |

### Table 3B: Optimization, Anchoring, Trust-Region KL & Matched Controls (ORCD `Jobs 7–10`)

| Job | Arm | Regime | `30–49` | `10–29` | Combined `N = 40` | Scientific Takeaway |
|---|---|---|---:|---:|---:|---|
| **Control (`Job 9`)** | **`2_ctrl_warm18_upd400_fb`** | `warm18` **demos ONLY**, `400` full-batch upd | **`8/20`** | **`9/20`** | **`17/40` (42.5%)** | **`warm18` was under-converged under minibatch `bs=16` (`10/40 → 17/40`)!** |
| **Control (`Job 8`)** | **`2_ctrl_warm18_upd1600`** | `warm18` **demos ONLY**, `1600` full-batch upd | `4/20` | `2/20` | **`6/40` (15.0%)** | `warm18` alone overfits by `1600` steps |
| `Job 8` + `Job 1` | `1_gate_upd1600_exact` | `opd32` minus `trial 5`, `parent`, `1600` upd | `8/20` | `9/20` | **`17/40` (42.5%)** | **Beats matched `1600`-upd control (`6/40`, $+14/-3$, $p = 0.0127$)**; ties `400`-upd control |
| `Job 8` | `opd32_all32_parent_u1600` (`s7` / `s11`) | **ALL 32** `opd32` (adds `idx 31`), `1600` upd | `2/20` / `0/20` | `2/20` / `1/20` | `4/40` / `1/40` | Adding `idx 31` (`17.7 cm` contradiction) crashes both seeds |
| `Job 8` | `5_opd32_all32_fresh_u1600_s7` | ALL 32 `opd32`, fresh init, `1600` full-batch | `6/20` | `6/20` | `12/40` (30.0%) | Better than Phase 3 `7/40`, below `17/40` control |
| `Job 9` + `Job 1` | `R5_replay__recent_half` (`s7` / `s11`) | `warm18` + `5` recent `opd32`, `400` full-batch | `11/20` / `7/20` | `12/20` / `5/20` | **`23/40` / `12/40`** | High seed variance (`23/40` vs `12/40`, mean `17.5/40` ≈ `17/40` control) |
| `Job 9` | `5_opd32_anchor4x_u400` | ALL 32 `opd32`, `4×` demo anchor, `400` upd | `10/20` | `5/20` | `15/40` (37.5%) | Rescues all-32 `opd32` (`7/40 → 15/40`); below `17/40` control |
| `Job 7` | `6_tr_demo32_opd_b30` | Trust-Region KL (`β=3.0`) from `demos32` + OPD | **`16/20`** | `6/20` | **`22/40` (55.0%)** | **Stops catastrophic forgetting** (`7/40 → 22/40`; `+2/-2` on `30–49`); `-5` vs `demos32` (`27/40`) |
| `Job 7` | `7_fresh_pb_clean_demos53` | Drop `5` `empty_closed` from `TRAIN2` + phase-bal | `6/20` | `3/20` | `9/40` (22.5%) | Improves raw `demos53` (`3/20 → 6/20`), still far below `16/20` |
| `Job 10` (`opd-prox`) | Proximal filter (`\|\|a_p - a_t\|\| ≤ 10–16 cm`) | `opd32` (`s7, s11, 10cm`) & `opd53` (`10cm`), `400` upd | `6, 5, 6, 6 / 20` | `4, 3, 5, 5 / 20` | **`10, 8, 11, 11 / 40`** | Eliminates `0–2/20` collapse across all 4 arms; matches `warm18` (`10/40`), below `17/40` full-batch control |
| `Job 11` (`opd-dual`) | Zero-forgetting dual-head (`demos32` frozen + step-155 switch) | Switch to `j4filt` / `trb30` / `u1600` / `ctrl_warm` | `17/20` (all 4) | `11/20` (all 4) | **`28/40` (`0/36` rescued)** | **Clean negative proof:** switching after a missed grasp (`step ≥ 155`) rescues `0/36` displaced-object failures |
| `Job 11` (`opd-dual`) | Continuous Heteroscedastic Product-of-Experts (PoE) | Precision-weighted `demos32` + `trb30` / `j4filt` | `13/20` / `10/20` | `10/20` / `10/20` | `23/40` / `20/40` | Continuous two-head fusion dilutes `demos32` pre-grasp precision (`27/40 → 20–23/40`) |
| `Job 12` (`opd-d32dag`) | `demos32`-seeded DAgger on `TRAIN2–9` | `demos32` solves `7/8` (`TRAIN5` only failure) | — | — | `0/3` PEAR rescues | PEAR itself failed all 3 boundary rescue attempts on `TRAIN5` (`162, 191, 224` steps) |
| `Job 2` (`Object2`) | 2nd-task transfer (`1` clean PEAR demo, `14` st) | `22b-mse` / `22b-nll` on `Object2 30–49` | `0/20` / `0/20` | — | — | PEAR solved only `1/6` training starts on `Object2` (insufficient demo coverage) |
| `Job 13` (`Object0`) | 2nd-task `Object0` PEAR demo collection (`train0–4`) | `Qwen3.8-27B-PEAR-NVFP4` on L40S (`task_id=0`) | — | — | `1/5` clean (`train3`, `125` st) | Confirms teacher trajectory-collection bottleneck generalizes beyond `Object1` (`1/6` on `Object2`, `1/5` on `Object0`) |

### Table 3C: End-to-End Validation Through Humaid's PR #1 Evaluation Harness (`Job 14`, `evaluation/`)

Ran Humaid's unmodified PR #1 evaluation suite (`18/18` unit tests passing in `0.79 s`, `evaluation/experiment.py` + `evaluation/analyze.py`, `pear_waypoint`, `Object1` `val 10–14` + `test 30–49`) bridged to our real `.venv-cu130` `SmolVLM2-2.2B` CUDA student on ORCD L40S:

| Condition (Humaid `outcomes-and-compute.csv`) | `test 30–49` Success | Median Episode Wall Time | Student Commands | Median Action Latency *(incl. PNG HTTP IPC)* |
|---|---:|---:|---:|---:|
| `warm18-nll` (`18` labels) | `8/20` (40%) | `9.12 s` | 323 | `259.3 ms` |
| **`demos32-nll` (`32` labels)** | **`14/20` (70%)** | **`4.39 s`** *(>2× faster)* | 285 | `260.8 ms` |
| `j4-handoff-filtered` (`26` labels) | `4/20` (20%) | `8.89 s` | 343 | `260.2 ms` |

*(Note: Action latency here includes cross-process PNG encoding + localhost HTTP IPC between the Python 3.10 LIBERO env and Python 3.11 `.venv-cu130` VLM server; in-process CUDA control latency is `44.2 ms` p50 / `48.6 ms` p99 on L40S and `74.5 ms` p50 / `91.7 ms` p99 concurrent on RTX 4090. `evaluation/replay.py` verified deterministic `matched_actions = true` across all 4 repeats; auto-generated figures `learning.png` and `latency.png` are archived in `docs/assets/orcd-runbook-r1-r7/humaid_eval/`.)*

---

## Pillar 4 — Mechanistic Diagnosis & Shaurya `R1–R7` Systems Summary

1. **Physical failure localization (4090 `Phase 3` + `Phase 5B`):**
   - Once the `2.2B` student lifts the cream cheese, task completion is **`94–100%`** (`demos32: 16/17`, `demos53: 3/3`, `opd53: 2/2`).
   - Failure is almost entirely a **`2–4 cm` pre-grasp XY drift before `first_close`**: `demos32` (`2.63 cm` XY gap, `29/40` sustained lift) vs `warm18` (`3.82 cm`, `14/40` lift) vs `opd32` (`6.1 cm` median XY gap) vs `opd53` (`7.0 cm`).
2. **Closed-loop vs open-loop gap (`R1` + `7301a18` parent-preservation & nullspace protection):**
   - In `R1` (`gate_check.py`), open-loop fresh-label NLL had **`Spearman ρ = 0.14`** with closed-loop native Δ, missed 4 native regressions (`baseline`, `no_replay`, `per_label16`, `per_label4`), and false-alarmed on both improvements.
   - In Codex's bounded parent-preservation test (`7301a18`), exact parent-KL anchoring reduced open-loop XYZ drift on all 28 successful-parent states to **`0.117 cm` mean (`0.375 cm` max)** with zero gripper switches — gaining 3 new TRAIN starts (`6, 7, 8`) yet **still losing 2/3 parent starts (`2, 3`)** under closed-loop visual feedback.
   - In Codex's exact nullspace output-protection probe (`7301a18`), freezing the MLP bodies and projecting residuals strictly onto the exact nullspace of all 28 successful-parent hidden vectors reduced opening XYZ command drift to **`2.61 × 10⁻⁷ cm`** (`3.58 × 10⁻⁷` max normalized diff!) — yet by native step `21`, **69 pixels** (2 agent + 67 wrist) differed by 1 intensity level → VLM semantic features shifted `0.07434` → by steps `50–65` XYZ diverged `0.955 cm` → **still lost `TRAIN2` and `TRAIN3` (`1/8` vs `3/8` parent)**. Static open-loop preservation cannot guarantee closed-loop trajectory preservation under visual feedback.
3. **Complete `R1–R7` runbook outcomes (committed in `b2adc3a` at `docs/orcd-runbook-r1-r7-results.md`):**
   - `R1`: Open-loop deploy gate **UNSAFE** (`ρ = 0.14`) → requires closed-loop rollout check.
   - `R2`: Update count non-monotonic (`40→1600`); matched warm-only controls essential (`400` full-batch `17/40` > `1600` `6/40`).
   - `R3`: **`two_draw_half_states (7/20)` > `one_draw_all_states (1/20)` ($p = 0.03125$)** at matched PEAR call budget.
   - `R4`: Selection weights (`error: 0/20`, `lepig: 0/20`, `nll_lepig: 1/20`, `nll: 0/20`; `Job 4` rescue `nll_lepig: 1/40`) do not rescue single-head OPD interference.
   - `R5`: `no_replay` collapses (`0/20`) → replay is mandatory.
   - `R6`: `laplace` strongest (`AUROC = 0.74`, `ρ = 0.62`, `12% → 22%`, 2% shy of 24% floor) → pre-registered decision `adaptive_audit`.
   - `R7`: Unscheduled CPU `fit_arm` fails (`8.10×`, `393.9 ms` p99); 4090 paced GPU shadow scheduler passes (`91.7 ms` p99 < 10 Hz).

---

## Ready-to-Use Poster Figures & Presentation Videos (Already on `origin/main`)

- **Learning curves & multi-budget PDF/PNG:**
  - `docs/assets/multi-budget-opd/` (Phase 3 curves PNG/PDF + paired videos)
  - `docs/assets/handoff-rescue-opd/filter-ablation.pdf` (and `.png`)
  - `docs/assets/handoff-rescue-opd/rescue-learning.pdf` (and `.png`)
- **Side-by-side robot demo videos (for tomorrow's presentation!):**
  - `docs/assets/handoff-rescue-opd/demos/22b-start37-rescue-learning.mp4` (`warm18` & `demos32` fail `start37` at step 280; rescue-trained `22b-rescue29` solves natively at step 117)
  - `docs/assets/handoff-rescue-opd/demos/adaptive-train8-pear-rescue.mp4` (adaptive PEAR rescue of `TRAIN8` after 2 student actions → success at step 179 vs student-only fail 280)
  - `docs/assets/handoff-rescue-opd/parent-preservation/demos/train6-before-after.mp4`, `train7-before-after.mp4`, `train8-before-after.mp4` (three newly learned robot demos with parent-KL anchoring)
- **Systems & Runbook docs:**
  - `docs/orcd-runbook-r1-r7-results.md` + `docs/assets/orcd-runbook-r1-r7/` (commit `b2adc3a`)
  - `docs/simple-opd-handoff.md` + `docs/assets/simple-handoff/concurrent-scheduler-profile.json` (commit `0df6878`)
  - `docs/assets/handoff-rescue-opd/README.md` (commits `3e71ac0`, `7301a18`)
