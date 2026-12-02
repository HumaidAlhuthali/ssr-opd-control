# Team Poster Synthesis & Agent Handoff Guide (MIT 6.5940)

**Last updated:** December 2, 2026 (`origin/main`)  
**Scope:** Unified index of **all verified real-hardware results** across the local `RTX 4090` (Phases 1–5B + parent-preservation + nullspace visual-feedback trace) and MIT ORCD (`L40S 48 GB` & `H200 141 GB`, Jobs 1–14, including complete `R1–R7` validation of `docs/agent-runbook.md` and an end-to-end real-checkpoint run of Humaid's PR #1 `evaluation/` harness).  
**Total cloud / Modal spend:** `\$0`.

---

## 1. Quick Reading Order for Teammate Agents

If you are an agent picking up this repository for **poster/slide generation**, **scheduler integration (`edge_scheduler/`)**, or **evaluation harness expansion (`evaluation/` in PR #1)**, read these in order:

1. **Master Verified Numbers & Statistical Tables:** [`docs/orcd-final-results-summary.md`](orcd-final-results-summary.md)
2. **Shaurya's `R1–R7` Real-Hardware Runbook Report:** [`docs/orcd-runbook-r1-r7-results.md`](orcd-runbook-r1-r7-results.md) (backed by 20+ receipts in [`docs/assets/orcd-runbook-r1-r7/`](assets/orcd-runbook-r1-r7/))
3. **4090 Local Phases 1–5 & Supplemental Checks:** [`docs/phased-opd-status.md`](phased-opd-status.md)
   - Phase 3 multi-budget curves & checkpoints: [`docs/assets/multi-budget-opd/README.md`](assets/multi-budget-opd/README.md)
   - Phase 4 concurrent GPU shadow-student profile: [`docs/simple-opd-handoff.md`](simple-opd-handoff.md) & [`docs/assets/simple-handoff/concurrent-scheduler-profile.json`](assets/simple-handoff/concurrent-scheduler-profile.json)
   - Phase 5A/5B filtering & rescue learning: [`docs/assets/handoff-rescue-opd/README.md`](assets/handoff-rescue-opd/README.md)
   - Parent-KL continuation & nullspace visual-feedback trace: [`docs/assets/handoff-rescue-opd/parent-preservation/README.md`](assets/handoff-rescue-opd/parent-preservation/README.md) & [`docs/assets/handoff-rescue-opd/protected-outputs/README.md`](assets/handoff-rescue-opd/protected-outputs/README.md)
4. **Shaurya's Scheduler & Parametric Sim Pre-Screen:** [`docs/edge_scheduler.md`](edge_scheduler.md), [`docs/opd-sim-results.md`](opd-sim-results.md), [`docs/agent-runbook.md`](agent-runbook.md)
5. **Humaid's Evaluation Suite Real-Hardware Run (PR #1 `1d4528a`):** [`docs/assets/orcd-runbook-r1-r7/humaid_eval/README.md`](assets/orcd-runbook-r1-r7/humaid_eval/README.md)

---

## 2. How All Three Tracks Connect (Poster Narrative)

| Track | Key Evidence (Committed Receipts) | What It Establishes |
|---|---|---|
| **1. Distributional NLL + VLM Capacity** | Phase 3 (`088b1eb`), `Job 3b` (`job3b_summary.json`), `Job 5 R3` (`job5_summary.json`) | `SmolVLM2-2.2B` + **2-draw forward-KL (NLL)** on `demos32` reaches **`25.7/40` (64.2%, 3-seed mean: `27/40, 28/40, 22/40`; all 3 seeds $p < 0.005$ vs `warm18 = 10/40`)**, vs `2.2B` MSE **`11/40` (27.5%)** and `500M` (`1–5/20`). On matched total PEAR calls (`R3`), **`two_draw_half_states` (`7/20`) beats `one_draw_all_states` (`1/20`, $p = 0.03125$)**. |
| **2. Real-Time Async Systems & Scheduling** | `Job 2` (`job2_summary.json`), `Job 1 R7` (`r7_timing.json`), Phase 4 (`concurrent-scheduler-profile.json`), `edge_scheduler` | Dedicated H200 `PEAR-27B-NVFP4` takes **`68.7 s` p50 / `214.5 s` p95** (`n = 87`, 0 offload) — ~1,000× slower than `2.2B` student (`48.6–76.7 ms` p99). Unscheduled concurrent CPU `fit_arm` (`R7`) blows up student p99 **`8.10×`** (`48.6 → 393.9 ms`, FAIL); paced GPU shadow-student scheduling with atomic swaps (`Phase 4`) holds `2.2B` at **`91.7 ms` p99 (< 10 Hz, `4.31 GiB`)**, validating `edge_scheduler`'s `ResourceGate` architecture. |
| **3. Sim-to-Real OPD & Scheduler Diagnosis** | `opd_sim` vs `Job 1–13`, Phase 5A/5B, `7301a18` (`protected-outputs/`) | **Confirmed from sim:** 2-draw NLL > MSE/1-draw, replay is mandatory (`no_replay = 0/20`), per-step predictors are noisy. **Sim-to-real failure mechanisms uncovered:** (a) open-loop fresh-label NLL deploy gates are **UNSAFE** (`R1`, `Spearman ρ = 0.14`, missed 4 regressions); (b) even exact nullspace output protection (`2.61 × 10⁻⁷ cm` opening diff!) drifted via 69 1-level pixel changes by step 21 and lost 2/3 parent starts (`7301a18`); (c) no OPD variant reliably beat clean `demos32` (`27/40`) or the matched `400`-step full-batch `warm18` control (`17/40`) across seeds due to `2–4 cm` pre-grasp XY interference from `17–25 cm` teacher contradictions and fumbling trajectories (`TRAIN2`, Round-2 `train6`). |
| **4. Mitigations, Localized Gains & Evaluation Harness** | `Job 4`, `Job 6`, `Job 7`, `Job 8`, `Job 10`, `Job 11`, `Job 14` (`humaid_eval/`) | Rescue filtering significantly improved handoff OPD (`2/40 → 10/40` on 4090; `5/40 → 13/40` on ORCD `Job 4`, $p = 0.0386$) and newly solved individual starts (`start37` at step 117); tight Trust-Region KL (`β=3.0`, `Job 7`) stopped catastrophic collapse (`7/40 → 22/40`, holding `16/20` on `30–49`); `gate_upd1600` beat its matched `1600`-upd control (`17/40 vs 6/40`, $p = 0.0127$); dual-head late step-155 switching (`Job 11`) rescued `0/36` already-missed grasps. Humaid's unmodified PR #1 harness (`Job 14`) passed `18/18` unit tests and reproduced `demos32 (14/20, 4.39 s) > warm18 (8/20, 9.12 s)` end-to-end on real LIBERO + `SmolVLM2-2.2B`. |

---

## 3. Complete Catalog of Ready-to-Use Figures & Hero Videos

### Figures (PDF / PNG — all committed on `origin/main`)
- **Multi-budget success curve (`500M` & `2.2B`, MSE vs NLL, `18→32→53` states):**
  `docs/assets/multi-budget-opd/success-curve.pdf` (and `.png`)
- **Sustained-lift curve (proves `94–100%` completion once lifted):**
  `docs/assets/multi-budget-opd/sustained_lift-curve.pdf` (and `.png`)
- **Phase 5A disagreement-filter ablation:**
  `docs/assets/handoff-rescue-opd/filter-ablation.pdf` (and `.png`)
- **Phase 5B handoff-rescue learning (`N = 40`):**
  `docs/assets/handoff-rescue-opd/rescue-learning.pdf` (and `.png`)
- **Humaid PR #1 `analyze.py` auto-generated plots (real `Object1` `2.2B`):**
  `docs/assets/orcd-runbook-r1-r7/humaid_eval/learning.png` & `docs/assets/orcd-runbook-r1-r7/humaid_eval/latency.png`
- **Failure-mode visuals (teacher disagreement & `TRAIN8` rescue frames):**
  `docs/assets/multi-budget-opd/teacher-disagreement-agent.png`, `docs/assets/multi-budget-opd/teacher-disagreement-wrist.png`, `docs/assets/handoff-rescue-opd/diagnostics/train8-recovery-frames.png`

### Hero Robot Demo Videos (MP4 — all committed on `origin/main`)
- **Main `2.2B` NLL win (`start30`: `warm18` fail 280 → `demos32` success 114):**
  `docs/assets/multi-budget-opd/demos/22b-nll-val30-before-after.mp4`
- **Newly solved start from rescue training (`start37`: `warm18` & `demos32` fail 280 → `rescue29` success 117, with honest aggregate overlay):**
  `docs/assets/handoff-rescue-opd/demos/22b-start37-rescue-learning.mp4`
- **Live adaptive PEAR teacher takeover (`TRAIN8`: 2 student actions + 11 PEAR actions → success 179 vs student fail 280, assisted):**
  `docs/assets/handoff-rescue-opd/demos/adaptive-train8-pear-rescue.mp4`
- **Parent-KL continuation learning (3 newly solved student-only starts `TRAIN6/7/8` at `117/122/137` steps, with `-2` losses disclosed):**
  `docs/assets/handoff-rescue-opd/parent-preservation/demos/train6-before-after.mp4`, `train7-before-after.mp4`, `train8-before-after.mp4`
- **`500M` own-policy single-start gain (`start33`: step 103 vs `warm`/`demos32` fail 280):**
  `docs/assets/multi-budget-opd/demos/500m-nll-val33-opd-comparison.mp4`

---

## 4. Strict Guardrails & Reproduction Notes for Agents

1. **Exact CUDA runtime pinning is mandatory for frozen-VLM action heads:**
   - Verified production env (`.venv-cu130` on ORCD & `.venv-smolvla` on 4090): **`torch==2.13.0+cu130`**, **`transformers==5.22.2`**, **`torchvision==0.28.0+cu130`**, **`pillow==13.0.0`**, **`numpy==2.2.6`**, `num2words`, `scipy`, `peft`.
   - **Hazard:** Evaluating 4090-trained heads under `torch 2.11+cu128 / transformers 4.57.6` shifted `VLM_semantic_cur` (`cos = 0.9942`, max abs diff `2.455`) on bit-identical pixels and collapsed every head to `0/625`. Always check `verify_cu130_summary.json` (`cos = 0.999998`, exact step match `114/112/115`) before trusting cross-machine rollouts.
2. **Never conflate `opd_sim` with real LIBERO robot performance:**
   - Cite `docs/opd-sim-results.md` strictly as "parametric simulator pre-screen", and real LIBERO + PEAR + SmolVLM2 numbers from `docs/orcd-final-results-summary.md` & `docs/phased-opd-status.md`.
3. **Never mislabel splits or cherry-pick single seeds:**
   - `Object1 30–49` is reused development/held-out data; `Object1 10–29` is an additional frozen split where `10–19` had historical numerical-teacher use (`20–29` untouched). Neither should be called "globally virgin".
   - Always report matched replay-only controls (`warm18` + `400` full-batch = `17/40`; `warm18` + `1600` full-batch = `6/40`) alongside OPD arms (`recent_half` `seed 7 = 23/40` vs `seed 11 = 12/40` shows high seed variance).
4. **Do not claim unverified aggregate OPD wins:**
   - Be explicit: no single-step or handoff OPD method reliably beat clean `demos32` (`25.7/40`, 3-seed mean) or the `400`-step full-batch `warm18` control (`17/40`) across seeds. Present partial/localized gains (`start37`, `Job 4` filter `5/40→13/40`, `Job 7` Trust-Region `7/40→22/40`, `R3` 2-draw `7/20 vs 1/20`) accurately with their paired McNemar $p$-values.
5. **Notes for Humaid's agent (PR #1 `evaluation/`):**
   - PR #1 (`refs/pull/1/head`, commit `1d4528a`) merges cleanly into `main` without conflicts (this handoff intentionally did not touch `README.md`).
   - See [`docs/assets/orcd-runbook-r1-r7/humaid_eval/README.md`](assets/orcd-runbook-r1-r7/humaid_eval/README.md) for the exact Python 3.10 LIBERO vs Python 3.11 SmolVLM2 split, `LIBERO_CONFIG_PATH`, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, `hashlib.file_digest` shim, and the 1-line `StableMacroHead.loss` fix needed if re-running `replay.py` with live background training contrast.
6. **Notes for Shaurya's agent (`edge_scheduler/` & `experiments/real/`):**
   - All `R1–R7` real-hardware receipts live in [`docs/assets/orcd-runbook-r1-r7/`](assets/orcd-runbook-r1-r7/) and [`docs/orcd-runbook-r1-r7-results.md`](orcd-runbook-r1-r7-results.md).
   - Key actionable updates to `edge_scheduler` / `fit_arm.py` design from real hardware: (a) replace open-loop fresh-label NLL deploy gate (`R1`, `ρ = 0.14`) with a short closed-loop rollout check or tight KL trust-region + rollout gate; (b) keep 2-draw NLL (`R3`, `p = 0.031`) and full demonstration replay (`R5`); (c) do not run unscheduled CPU `fit_arm` concurrently with GPU control (`R7`, `8.10×` p99 regression) — pace shadow updates on GPU (`Phase 4`, `91.7 ms` p99); (d) under `R6`, `laplace` (`AUROC = 0.74`, `ρ = 0.62`, `12% → 22%`) fell 2% short of the 24% gate → `adaptive_audit`.
7. **Complete ORCD Scratch Archive (for any deep follow-up):**
   - Full checkpoints, raw episode traces, SLURM scripts (`orcd_scripts/job1..14*.sbatch`), and Humaid HTTP policy server (`orcd_humaid_eval/`) remain preserved on MIT ORCD at `/orcd/scratch/orcd/012/surajrdy/ssr-opd-control/`.
   - Local untracked diagnostic files (`scripts/diagnose_pear_goal_teacher.py`, `tests/test_pear_goal_teacher.py`) were intentionally left unstaged outside `main`.
