# Real-Hardware Validation of `docs/agent-runbook.md` (`R1–R7` + Separate-GPU PEAR Latency)

**Date:** December 2, 2026  
**Environment:** MIT ORCD (`NVIDIA L40S 48 GB` & `NVIDIA H200 141 GB`) + Local `NVIDIA RTX 4090 24 GB`  
**Runtime Verification:** All ORCD `R1–R7` evaluations ran in `.venv-cu130` (`torch 2.13.0+cu130`, `transformers 5.22.2`, `pillow 13.0.0`, `numpy 2.2.6`), verified to reproduce the 4090 encoder (`VLM_semantic_cur` cosine `0.999998`, `Spatial_RGB_cur` diff `0.00000`) and exact closed-loop step counts (`start30: 114`, `start31: 112`, `start32: 115`; `Object1 10–29` `warm18 = 5/20` and `demos32 = 11/20` exact match across both machines). Earlier `torch 2.11+cu128 / transformers 4.57.6` runs (`0/625`) were discarded as invalid runtime-mismatch artifacts.  
**Base VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (`be92141c8d0ceb98596a923c308ac2bbb4a7c466`), frozen encoder + 128-wide heteroscedastic Gaussian action head (`StableMacroHead`, 1.89M params).  
**Labels Used for `R1–R5`:** Real Phase 3 `2.2B` on-policy features (`docs/assets/multi-budget-opd/budget50/22b-on-policy-forward_kl-features.pt`, 18 warm demos + 14 student-visited PEAR two-draw labels) initialized from `parent` (`docs/assets/multi-budget-opd/warm/22b-forward_kl.pt`).  
**Evaluation Splits:** `Object1` starts `10–29` (`N=20`; note starts `10–19` have historical numerical-teacher project use; starts `20–29` untouched), plus `Object0` starts `10–19` (`N=10`) for old-task forgetting, and `Object1` starts `30–49` (`N=20`) for controlled follow-up verification (`Job 8` & `Job 9`).

---

## Executive Summary (`R1–R7` Decisions)

| Check | Question | Hardware & Script | Result | Recommendation |
|---|---|---|---|---|
| **R1** | Does open-loop `paired_gate` predict closed-loop native success? | ORCD L40S, `fit_arm.py` + `gate_check.py` | **FAIL (UNSAFE):** `Spearman(fresh NLL Δ, native Δ) = 0.14`; missed 4 native regressions, false-alarmed on both improvements. Also missed both 4090 Phase 3 regressions (`5/20→2/20`, `16/20→3/20`). | **Do not rely on open-loop NLL alone.** Require a short closed-loop rollout gate (or tight KL anchor + rollout check) before deploying. |
| **R2** | Optimal update count per round (`40 → 1600`)? | ORCD L40S, `fit_arm.py` (`Job 1` + `Job 8` controls) | Non-monotonic on `opd32`: `per_label4 (40): 1/20`, `upd100: 6/20`, `per_label16 (160): 3/20`, `baseline (400): 1/20`, **`upd1600: 9/20`** (`17/40` across `10–49` vs matched `1600`-upd `warm18` control `6/40`, $p = 0.0127$). | **Calibrate update count with replay-only controls:** on `warm18` alone, `400` full-batch updates hit `17/40` while `1600` overfits to `6/40`; on `opd32` without `trial 5`, `1600` beat its control `17/40 vs 6/40`. |
| **R3** | Objective & 1-draw vs 2-draw at matched PEAR call budget? | ORCD L40S, `fit_arm.py` (`Job 5`) | `mse: 0/20`, `one_draw_all_states: 1/20`, `baseline: 1/20`, `accept_self: 2/20`, **`two_draw_half_states: 7/20`** (`+6/-0` vs `one_draw_all_states`, exact McNemar **$p = 0.03125$**). | **Use 2-draw distributional NLL (`forward_kl`).** At identical total PEAR calls, 2 draws on 50% of states decisively beat 1 draw on 100% of states (`7/20 vs 1/20`), corroborated by `demos32` 2-draw NLL `27/40` vs MSE `11/40`. |
| **R4** | Do state-selection weights (`error`, `lepig`, `nll_lepig`, `nll`) beat uniform? | ORCD L40S, `fit_arm.py` (`Job 5`) | All collapsed on single-step `opd32` at `400` upd: `baseline: 1/20`, `nll_lepig: 1/20`, `error: 0/20`, `lepig_only: 0/20`, `nll: 0/20`. | **Reweighting alone cannot rescue contradictory single-step OPD labels.** Fix data/update regime first (no benefit from `error` / `lepig` / `nll_lepig` over uniform on this pool). |
| **R5** | Replay policy & old-task forgetting (`Object0`)? | ORCD L40S, `fit_arm.py` (`Job 1` + `Job 9`) | `no_replay: 0/20` (total collapse); `recent_half (seed 7): 12/20` on `10–29` (`23/40` total), but **`seed 11: 5/20`** (`12/40` total; 2-seed mean `17.5/40` ≈ `17/40` matched `400`-upd `warm18` control). `Object0 10–19`: all arms `0/10` (parent already `0/10`). | **Keep demonstration replay (`no_replay` collapses to `0/20`).** High seed variance on small subsets (`23/40` vs `12/40`) means single-seed subset gains must not be overclaimed. |
| **R6** | Which OOD takeover signal qualifies (`AUROC`, `fire_in`, `fire_ood`, `ρ`)? | ORCD L40S, `signal_check.py` (`Object1 10–29` vs unseen `Object2 10–19`) | `laplace`: `AUROC = 0.74`, `ρ = 0.62`, `fire_in = 12%`, `fire_ood = 22%` (2% shy of 24% gate); `spread`: `0.68`, `35%`, `ρ = 0.26`; `ensemble`: `0.68`, `24%`, `ρ = 0.38`. | **Strict pre-registered decision: `adaptive_audit`** (`none qualifies`). `laplace` is the strongest signal (`ρ = 0.62` with student error) and borderline on OOD separation (`0.74`). |
| **R7** | Does concurrent training break real-time student control? | ORCD L40S (`Job 1`) vs RTX 4090 (`Phase 4`) | **Unscheduled CPU `fit_arm` (L40S): FAIL (`8.10×`)** — solo `48.6 ms` p99 → concurrent `393.9 ms` p99. **Paced GPU shadow scheduler (4090): PASS** — `76.7 ms` → `91.7 ms` p99 (< 10 Hz, `4.31 GiB`). | **Do NOT run unscheduled CPU `fit_arm` alongside the control loop.** Use paced GPU shadow-student updates with atomic swaps (or isolate CPU cores/process priority). |
| **Teacher** | Separate-GPU PEAR server latency (zero offload)? | ORCD **H200 141 GB** (`Job 2`) | `n = 87` completed calls (`Qwen3.8-27B-PEAR-NVFP4`): **`p50 = 68.7 s`, `p95 = 214.5 s`**, `min = 15.6 s`, `max = 428.2 s`. | **Teacher must be fully asynchronous/off-path.** Even on a dedicated H200, PEAR reasoning is ~1,000× slower than the 13–20 Hz student control loop. |

---

## Detailed Check-by-Check Evidence

### R1 — Promotion Gate & Native Safety (`experiments/real/gate_check.py`)

Direct output from `orcd_results/job1_scheduler/gate_check/gate_check.md` (`Object1 10–29` vs `parent = 5/20`, `Object0 10–19` vs `parent = 0/10`):

| Arm | Gate Decision | Reason | Fresh `t` | Retention `t` | `Object1` Native Δ | `Object0` Native Δ | Native Verdict |
|---|---|---|---:|---:|---:|---:|---|
| `baseline` | deploy | (counterfactual) fresh-label loss improved | `+1.62` | `-1.89` | `-4/20` (`1/20`) | `0/10` | **regressed** |
| `fixed_gate` | reject | old-task retention: child reliably worse | `-1.89` | `-1.89` | `-4/20` (`1/20`) | `0/10` | regressed |
| `gate_upd1600` | reject | old-task retention: child reliably worse | `-4.37` | `-4.37` | **`+4/20` (`9/20`)** | `0/10` | **improved** |
| `no_replay` | deploy | (counterfactual) fresh-label loss not reliably worse | `-0.61` | `-3.05` | `-5/20` (`0/20`) | `0/10` | **regressed** |
| `per_label16` | deploy | (counterfactual) fresh-label loss improved | `+1.75` | `-1.05` | `-2/20` (`3/20`) | — | **regressed** |
| `per_label4` | deploy | (counterfactual) fresh-label loss improved | `+1.46` | `-1.93` | `-4/20` (`1/20`) | — | **regressed** |
| `recent_half` | reject | (counterfactual) fewer than 4 fresh labels | — | `-4.11` | **`+7/20` (`12/20`)** | `0/10` | **improved** |
| `upd100` | deploy | (counterfactual) fresh-label loss not reliably worse | `-0.34` | `-0.88` | `+1/20` (`6/20`) | — | no clear change |
| `upd1600` | deploy | (counterfactual) fresh-label loss improved | `+1.35` | `-4.37` | **`+4/20` (`9/20`)** | — | improved |

- **Gate Diagnostics:** `Spearman(fresh-label improvement, native Δ) = 0.14`. Missed regressions: `['baseline', 'no_replay', 'per_label16', 'per_label4']`. False alarms: `['gate_upd1600', 'recent_half']`.
- **Independent 4090 Phase 3 check (same conclusion):** Evaluating `paired_gate` on published Phase 3 checkpoints (`088b1eb`) also returned `promote=True` on both major closed-loop regressions: `warm18 (5/20) → opd32 (2/20)` (fresh NLL `-0.89 → -2.93`) and `demos32 (16/20) → demos53 (3/20)` (fresh NLL `-2.08 → -2.98`).

---

### R2 — Update Count Sweep & Matched Replay-Only Controls (`Job 1` + `Job 8` + `Job 9`)

| Arm | Dataset & Init | Updates | `Object1 10–29` | `Object1 30–49` | Combined `N = 40` |
|---|---|---:|---:|---:|---:|
| `parent` (`warm18` Phase 3) | 18 warm demos, minibatch `bs=16` | 400 | `5/20` | `5/20` | `10/40` (25.0%) |
| `R2_updates__per_label4` | `opd32` (28 fit / 4 held out), `parent` | 40 | `1/20` | — | — |
| `R2_updates__upd100` | `opd32` (28 fit / 4 held out), `parent` | 100 | `6/20` | — | — |
| `R2_updates__per_label16` | `opd32` (28 fit / 4 held out), `parent` | 160 | `3/20` | — | — |
| `baseline` / `fixed_gate` | `opd32` (28 fit / 4 held out), `parent` | 400 | `1/20` | — | — |
| **`gate_upd1600` / `R2_upd1600`** | `opd32` (28 fit / 4 held out), `parent` | **1600** | **`9/20`** *(×2)* | **`8/20`** | **`17/40` (42.5%)** |
| **Matched control (`Job 8`)** | **`warm18` demos ONLY**, `parent` full-batch | **1600** | `2/20` | `4/20` | **`6/40` (15.0%)** |
| **Matched control (`Job 9`)** | **`warm18` demos ONLY**, `parent` full-batch | **400** | `9/20` | `8/20` | **`17/40` (42.5%)** |
| `opd32_all32_parent_u1600` (`s7`/`s11`) | **ALL 32** `opd32` (includes `trial 5`), `parent` | 1600 | `2/20` / `1/20` | `2/20` / `0/20` | `4/40` / `1/40` |

- **Key nuance:** `gate_upd1600` (`17/40`) beat its matched `1600`-update `warm18`-only control (`6/40`; `+14/-3`, exact two-sided McNemar **$p = 0.0127$**), and adding `trial 5` (`idx 31`, a `17.7 cm` student-vs-teacher phase jump) collapsed both seeds (`4/40`, `1/40`). However, running `400` full-batch updates on `warm18` demos *alone* (`Job 9` control) also achieved `17/40`, showing that `warm18` was under-converged under minibatch `bs=16` (`10/40 → 17/40`) before overfitting by `1600` steps (`6/40`).

---

### R3 & R4 — Objectives, 1-Draw vs 2-Draw, and Selection Weights (`Job 5`, `Object1 10–29`)

| Check | Arm | Fitted States (`new`) | `accepted_self` | `Object1 10–29` | Paired vs `one_draw` / `baseline` |
|---|---|---:|---:|---:|---|
| Reference | `parent` (`warm18` NLL) | 18 (0) | 0 | `5/20` (25%) | — |
| R3 | `baseline` (2-draw NLL, `uniform`, 10 new) | 28 (10) | 0 | `1/20` (5%) | — |
| R3 | `mse_baseline` (MSE, 10 new) | 28 (10) | 0 | `0/20` (0%) | — |
| R3 | `one_draw_all_states` (1 draw × 10 new states) | 28 (10) | 0 | `1/20` (5%) | — |
| **R3** | **`two_draw_half_states`** (2 draws × 5 new states) | **23 (5)** | 0 | **`7/20` (35%)** | **`+6/-0`, $p = 0.03125$** (vs `one_draw` & `baseline`) |
| R3 | `accept_self` (speculative self-distill, `tol=1.5 cm`) | 28 (10) | 19 | `2/20` (10%) | `+1/-0` vs `baseline` |
| R4 | `error_weights` | 28 (10) | 0 | `0/20` (0%) | — |
| R4 | `lepig_only` | 28 (10) | 0 | `0/20` (0%) | — |
| R4 | `nll_lepig_weights` | 28 (10) | 0 | `1/20` (5%) | tied `baseline` |
| R4 | `nll_weights` | 28 (10) | 0 | `0/20` (0%) | — |

- **Honest note on `two_draw_half_states` (`7/20`):** Under matched total PEAR calls (`10` calls on new states), `two_draw_half_states` beat `one_draw_all_states` (`1/20`, $p = 0.03125$) and slightly edged `parent` (`5/20`, `+5/-3`, $p = 0.727$). Note that subsampling to `5` new states also increased the demo-to-correction ratio (`18/23` vs `18/28`) and dropped half of the noisy `opd32` states, so both two-draw variance estimation and lower correction dilution likely contributed.

---

### R5 — Replay Policy & Old-Task Forgetting (`Job 1` + `Job 9`)

- `R5_replay__no_replay` (dropping demonstrations): **`0/20`** on `Object1 10–29` (total collapse).
- `R5_replay__recent_half` (`18` demos + `5` newest non-held-out `opd32` states):
  - `seed=7`: **`12/20`** on `10–29`, **`11/20`** on `30–49` = **`23/40` (57.5%)** (`+16/-3` vs `warm18` $p = 0.0044$; `+10/-4` vs matched `400`-upd `warm18` control `17/40`, $p = 0.180$).
  - `seed=11`: **`5/20`** on `10–29`, **`7/20`** on `30–49` = **`12/40` (30.0%)** (`+5/-10` vs matched control `17/40`, $p = 0.302$).
  - **2-seed mean:** `17.5/40` ≈ `17/40` matched control (high variance on 5-state subsets).
- `Object0` starts `10–19` (`N = 10`): `parent = 0/10`, `baseline = 0/10`, `fixed_gate = 0/10`, `gate_upd1600 = 0/10`, `no_replay = 0/10`, `recent_half = 0/10` (note: because `parent` itself scored `0/10` on `Object0`, native `Object0` success was at floor even though open-loop retention NLL degraded on `Object0` features).

---

### R6 — OOD Takeover Signal (`experiments/real/signal_check.py`, `Job 1`)

Evaluated on `demos32` (`2.2B` NLL) across `20` in-distribution `Object1` starts (`10–29`) vs `10` unseen `Object2` starts (`10–19`), with a 5-member ensemble (`head-0..4.pt`):

| Signal | AUROC (OOD vs in-dist) | Fires In-Dist | Fires OOD | OOD / In-Dist Ratio | Spearman `ρ` w/ Student Error | Qualifies |
|---|---:|---:|---:|---:|---:|---|
| **`laplace`** | **0.74** | 12% | 22% | 1.83× | **0.62** | no *(2% below 24% floor)* |
| `spread` | 0.68 | 12% | **35%** | 2.92× | 0.26 | no *(AUROC < 0.70, low `ρ`)* |
| `ensemble` | 0.68 | 12% | 24% | 2.00× | 0.38 | no *(AUROC < 0.70)* |

**Pre-registered verdict:** `none qualifies -- use audits + regression only` (`adaptive_audit`).

---

### R7 — Concurrency Latency & Separate-GPU Teacher Timing (`Job 1`, `Job 2`, 4090 `Phase 4`)

| Setup | Hardware | Student Backbone | Control Solo `p50 / p95 / p99` | Concurrent `p50 / p95 / p99` | Ratio / Status |
|---|---|---|---|---|---|
| **R7 Unscheduled CPU `fit_arm`** (`Job 1`) | ORCD `NVIDIA L40S` | `2.2B` (GPU) + `fit_arm` (CPU) | `44.2 / 47.2 / 48.6 ms` | **`317.4 / 389.2 / 393.9 ms`** | **`8.10×` p99 (FAIL 1.1×)** |
| **Paced GPU Shadow Scheduler** (`Phase 4`) | Local `RTX 4090` | `500M` (GPU) + shadow (GPU) | `50.0 / 51.0 / 51.7 ms` | **`59.6 / 68.7 / 70.1 ms`** | `1.36×` p99 (< 10 Hz, `1.065 GiB`, swap `18.2 ms`) |
| **Paced GPU Shadow Scheduler** (`Phase 4`) | Local `RTX 4090` | `2.2B` (GPU) + shadow (GPU) | `74.4 / 76.1 / 76.7 ms` | **`74.5 / 90.5 / 91.7 ms`** | **`1.20×` p99 (< 10 Hz, `4.307 GiB`, swap `9.0 ms`)** |
| **Separate-GPU PEAR Server** (`Job 2`) | ORCD `NVIDIA H200` | `Qwen3.8-27B-PEAR-NVFP4` (0 offload) | `n = 87` requests | **`p50 = 68.7 s`, `p95 = 214.5 s`** | `min = 15.6 s`, `max = 428.2 s` (async mandatory) |

---

## Committed Receipts (`docs/assets/orcd-runbook-r1-r7/`)

- Runtime verification (`.venv-cu130` vs 4090): `verify_cu130_summary.json`
- R1 deploy gate (`gate_check.py`): `gate_check.md`, `gate_check.json`
- R1/R2/R5 native scores: `job1_summary.json`, `job8_summary.json`, `job9_summary.json`
- R3/R4 objectives & selection weights: `job5_summary.json`
- R6 OOD takeover signal (`signal_check.py`): `signal_check.md`, `signal_check.json`
- R7 concurrency latency (L40S): `r7_timing.json` (compare with 4090 `docs/assets/simple-handoff/concurrent-scheduler-profile.json`)
- Separate-GPU H200 PEAR latency & `Object2`: `job2_summary.json`
- Supporting ORCD ablations (`Job 3b` 3-seed `demos32`, `Job 6` 2-round online, `Job 7` Trust-Region KL): `job3b_summary.json`, `job6_summary.json`, `job7_summary.json`
