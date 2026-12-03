# Final Poster Package for Shaurya (`final-poster-for-shaurya`)

Everything from our completed RTX 4090 + off-device Modal B200 PEAR full-system runs ([docs/full-system-4090.md](../docs/full-system-4090.md)) and ORCD `R1–R7` validation runs, packaged in one self-contained folder for the MIT 6.5940 final poster.

---

## Folder Contents

- **`figures/`** — Matching-palette (`FIG 1` theme) poster figures ready to drop straight into Figma (`.svg`, `.pdf`, `.png`) + generator scripts:
  - `fig1-system.svg` / `fig1-system-preview.png` — System overview diagram
  - `fig-robot-hero-strip.{png,pdf}` — Real LIBERO Franka Panda 4-step rollout strip on held-out Object1 start 30 (`warm18 FAIL ✗` vs `After Distillation SUCCESS ✓` at step 114, `77 ms/decision`, 100% student-only)
  - `fig6a-stress-test.{svg,png,pdf}` — **P1** full-loop on-device stress & energy test (`solo`, `scheduled`, `unscheduled`, `unscheduled_cpu`)
  - `fig6b-learning-curve.{svg,png,pdf}` — **P2** live 2-round continual learning curve (`10/40 → 24/40 → 31/40`) & closed-loop deploy gate blocking regressions (`2/20` in R1, `9/20` in R2)
  - `fig6d-tinyml-extras.{svg,png,pdf}` — **P4** 500M vs 2.2B footprint scaling & `fp32 / fp16 / int8` compressed replay memory
  - `fig-p3-fair-corrections.{svg,png,pdf}` — **P3** `F_fair` matched-recipe 3-seed comparison (`corr_fresh` vs `demos32`)
- **`reports/`** — Complete written results and updated poster text:
  - `full-system-4090-results.md` — Full report for tonight's RTX 4090 + Modal B200 runs (`P0–P4`)
  - `poster-baseline.md` — Updated poster text with all pending slots filled
  - `orcd-runbook-r1-r7-results.md`, `orcd-final-results-summary.md`, `team-poster-and-agent-handoff.md` — Earlier validated ORCD `R1–R7`, 3-seed `demos32`, Trust-Region KL, and Humaid PR #1 real-hardware eval reports
- **`receipts/`** — Every raw JSON / JSONL / MD / PNG receipt (`full-system-4090/` and `orcd-r1-r7/`) backing every number below.

---

## Headline Verified Numbers (Copy-Paste Tables)

### 1. P2 · Live 2-Round Continual Distillation + Closed-Loop Gate (RTX 4090 + Off-Device Modal B200 PEAR)
*Setup: pinned `mit-han-lab/Qwen3.8-27B-PEAR-NVFP4` (`550e58fc-low`) served asynchronously on a separate Modal B200 GPU (`13.0–15.6 s` median/turn); student rollouts, Laplace tiering (`tier_requests.py`), pool merging (`demo_share ≥ 0.75`), 2:1 NLL refits, and closed-loop `VAL 10–29` gating (`margin=2`) on the RTX 4090.*

| Round | Pool (demos / corr, `demo_share`) | Candidates on `VAL 10–29` | Gate Decision | Deployed `VAL 10–29` | Deployed `30–49` | Combined (`/40`) | Teacher Macro Share |
|---|---:|---|---|---:|---:|---:|---:|
| **R0 (`warm18`)** | 18 / 0 (`100%`) | baseline | — | `5/20` (25%) | `5/20` (25%) | **`10/40` (25.0%)** | — |
| **R1** | 18 / 3 (`85.7%`) | `u400_s7`: `10/20` (`p=0.090`)<br>`u400_s11`: `2/20` (**blocked**)<br>**`u1600_s7`: `11/20`** (`+8/−2`, `p=0.055`) | **DEPLOY `u1600_s7`** | **`11/20`** (55%) | **`13/20`** (65%) | **`24/40` (60.0%)** | `33.2%` |
| **R2** | 18 / 6 (`75.0%` guard!) | `u400_s7`: `9/20` (**blocked**)<br>**`u1600_s7`: `14/20`** (`+4/−1`, `p=0.188`) | **DEPLOY `u1600_s7`** | **`14/20`** (70%) | **`17/20`** (85%) | **`31/40` (77.5%)** | **`13.4%`** |

- **Monotonic improvement across 2 live rounds:** `10/40 → 24/40 → 31/40` (`+21/40`, **77.5%** combined — highest score in the project) while teacher macro share dropped **2.5×** (`33.2% → 13.4%`) and `TRAIN 2–9` student success rose `3/8 → 4/8`.
- **Every safeguard fired live:** in R2, merging all 6 accepted Tier C corrections would have dropped `demo_share` to `66.7%`, so `merge_features.py` automatically dropped the lowest-scored `train4` corrections to hold `demo_share = 75.0%`; the closed-loop gate blocked a regression in **both** rounds (`2/20` in R1, `9/20` in R2).

### 2. P1 · Full-Loop On-Device Stress & Energy Test (`stress.md`, RTX 4090, 800 ms period, 100 ms deadline)

| Mode | Decisions | Misses (>100 ms) | p50 / p99 / max (ms) | p99 vs solo | Swaps (p50 ms) | Updates/h | Gate dec/h | Rounds | Power W avg | J/dec | J/upd > solo | GPU MiB max |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **solo** | 375 | 7 (1.9%) | 84.6 / 103.7 / 112.5 | 1.00× | 0 (—) | 0 | 0 | 0 | 62.3 | 49.67 | — | 5,461 |
| **scheduled (`ResourceGate`)** | 750 | **38 (5.1%)** | **86.4 / 106.9 / 124.2** | **1.03×** | **8 (6.6)** | **43,252** (90%) | **30,018** (89%) | **8** (80%) | **202.8** | **162.03** | **11.70** | 7,831 |
| **unscheduled (GPU)** | 750 | 340 (45.3%) | 97.5 / 152.1 / 168.1 | 1.47× | 10 (6.4) | 48,057 | 33,640 | 10 | 217.7 | 173.93 | 11.64 | 5,792 |
| **unscheduled_cpu** | 375 | 219 (58.4%) | 107.4 / 164.9 / 170.3 | 1.59× | 4 (7.4) | 48,096 | 31,599 | 4 | 207.8 | 165.85 | 10.89 | 5,735 |

- **`ResourceGate` cuts misses 8.9× vs `unscheduled` GPU (`5.1%` vs `45.3%`) and 11.5× vs `unscheduled_cpu` (`58.4%`)**, keeps p99 within `1.03×` of `solo`, preserves `80%` of rounds (`90%` updates/h) at lower avg power (`202.8 W` vs `217.7 W`), `6.6 ms` p50 atomic swap, and `+147.2 MB` training VRAM overhead above inference.

### 3. P3 · Fair Matched-Recipe Corrections Rerun (`F_fair`, `VAL 10–29`, 32 states each)
- `corr_fresh` (3 seeds: 7, 11, 23): **`5, 0, 3 / 20` (mean `2.67/20 = 13.3%`)**
- `corr_parent` (2 seeds: 7, 11): **`6, 5 / 20` (mean `5.50/20 = 27.5%`)**
- `demo_fresh_s7` (`fit_arm.py` recipe check): **`8/20`**
- `demos32` (3-seed ref, §6): **`11, 15, 9 / 20` (mean `11.67/20 = 58.3%`)**
- **Verdict (§6 bar = `10.67/20`):** Demonstration-heavy (`≥75%` demos) decisively stays.

### 4. P4 · TinyML Footprint & Compressed Replay Memory
- **Capacity vs footprint (Phase 3/4, RTX 4090):** SmolVLM2-500M (`1.10 GB`, `70.1 ms` conc p99) = `5/20` vs SmolVLM2-2.2B (`4.56 GB`, `91.7 ms` conc p99) = **`16/20`** (`+3.2×` success under `<100 ms`).
- **Compressed replay (`demos32`, seed 7, discrete gripper/history kept exact):**
  - `fp32`: `27.46 MB / 1k states` (`1.00×`) → `8/20` VAL (team ref `11/20`)
  - **`fp16`**: **`15.31 MB / 1k states` (`1.79×` smaller)** → **`11/20` VAL (zero closed-loop loss)**
  - **`int8`**: **`9.24 MB / 1k states` (`2.97×` smaller, ~3 cm drift)** → **`0/20` VAL (total collapse)**

---

## Required Honesty Caveats (§9 of `docs/full-system-4090.md`)
1. **P1 (`stress.md`):** Archived-observation replay with replayed PEAR latencies on a desktop RTX 4090 (`solo` itself had `1.9%` misses at `103.7 ms` p99; do not claim "0 misses").
2. **P2 (live continual rounds):** Real LIBERO episodes + live off-device Modal B200 PEAR, run as separate ordered processes per round (full single-process scheduler integration is future work).
3. **Evaluation splits:** `n = 20` starts per split (`VAL 10–29` gate, `30–49` report); starts `30–49` were reused from earlier development (not confirmatory).
4. **PEAR demos in P2:** Both R1 (`0/3` on starts `9,8,6`) and R2 (`0/2` on starts `6,8`) ran cleanly to `native_horizon` without succeeding and were excluded by the clean-success filter; all new pool states added in R1–R2 were Laplace Tier C corrections guarded at `≥75%` demonstration share (`85.7%` in R1, `75.0%` in R2).
