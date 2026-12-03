# Full On-Device System on RTX 4090: Poster Results (`poster-runs-20261202`)

Execution report for [docs/full-system-4090.md](full-system-4090.md) run on December 2, 2026.

- **On-device control, scheduling, encoding, fitting, and closed-loop gating:** Local RTX 4090 (24 GB, `.venv-smolvla`: PyTorch `2.13.0+cu130`, `transformers 5.22.2`, exact Phase 3–5 runtime).
- **Off-device asynchronous teacher (PEAR):** Pinned `mit-han-lab/Qwen3.8-27B-PEAR-NVFP4` (`550e58fc944fce57739253a9a880b7615177acc5`, served as `pear-27b-nvfp4-550e58fc-low`, `vllm 0.28.0`, `transformers 5.10.4`, `max_num_seqs=8`) running on a separate **Modal NVIDIA B200** GPU and reached asynchronously from the 4090 via authenticated localhost proxy `http://127.0.0.1:8000/v1`. PEAR never ran on the 4090.
- **Object1 split hygiene:** `TRAIN 2–9` for student rollouts & Laplace tiering; `VAL 10–29` for closed-loop deploy gating (`gate_decide.py --margin 2`); `30–49` strictly for reporting deployed heads only.

---

## P0 · Preflight & Exact Reproduction Check

- Checked `warm18` (`docs/assets/multi-budget-opd/warm/22b-forward_kl.pt`) on `VAL 10–29`: **`5/20`** (exact match to prior 4090 & ORCD runs; median inference `77.1–77.5 ms`, ~9 s/episode wall clock).

---

## P1 · Full-Loop On-Device Stress & Energy Test (Headline TinyML Table)

*Scope caveat (§1.5 / §9): archived-observation replay with replayed PEAR latencies on a desktop RTX 4090 (800 ms macro period, 100 ms control deadline, 2 candidates × 400 updates + 280 gate decisions/candidate per replayed arrival).*

Source: [docs/assets/full-system-4090/stress/stress.md](assets/full-system-4090/stress/stress.md), [stress_summary.json](assets/full-system-4090/stress/stress_summary.json), [FIG 6a](poster/fig6a-stress-test.png).

| Mode | Decisions | Misses (>100 ms) | Response p50 / p99 / max (ms) | Slowdown p99 vs solo | Swaps (p50 ms) | Updates / h | Gate dec / h | Rounds done | Power avg (W) | J / decision | J / update above solo | GPU MiB max | Training alloc above inf (MB) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **solo** | 375 | 7 (1.9%) | 84.6 / 103.7 / 112.5 | 1.00× | 0 (—) | 0 | 0 | 0 | 62.3 | 49.67 | — | 5,461 | 49.0 |
| **scheduled (`ResourceGate`)** | 750 | **38 (5.1%)** | **86.4 / 106.9 / 124.2** | **1.03×** | **8 (6.6)** | **43,252** | **30,018** | **8** | **202.8** | **162.03** | **11.70** | 7,831 | **147.2** |
| **unscheduled (GPU)** | 750 | 340 (45.3%) | 97.5 / 152.1 / 168.1 | 1.47× | 10 (6.4) | 48,057 | 33,640 | 10 | 217.7 | 173.93 | 11.64 | 5,792 | 163.6 |
| **unscheduled_cpu** | 375 | 219 (58.4%) | 107.4 / 164.9 / 170.3 | 1.59× | 4 (7.4) | 48,096 | 31,599 | 4 | 207.8 | 165.85 | 10.89 | 5,735 | 57.1 |

**Key findings & honest caveats:**
- **Deadline protection:** `ResourceGate` cuts control deadline misses **8.9×** vs `unscheduled` GPU (`5.1%` vs `45.3%`) and **11.5×** vs `unscheduled_cpu` (`58.4%`), keeping p99 latency within **`1.03×` (`+3.2 ms`)** of `solo`.
- **Throughput preservation:** `scheduled` completes **`8/10 = 80.0%`** of `unscheduled`'s rounds (`90.0%` of training updates/h and `89.2%` of gate decisions/h), passing §4's ≥80% threshold directly at lower average GPU power (`202.8 W` vs `217.7 W`) and lower energy per decision (`162.0 J` vs `173.9 J`).
- **Atomic swap & VRAM overhead:** Head swap takes **`6.6 ms` p50** between macro boundaries; shadow training adds **`+147.2 MB`** PyTorch allocated GPU memory above inference (~3.2% of the 4.56 GB encoder).
- **Honest miss-rate note:** On this desktop RTX 4090 (sharing display output with Xorg/Firefox), even `solo` had `1.9%` misses (`103.7 ms` p99 vs `100 ms`), so we report `5.1%` vs `45.3%` rather than claiming zero misses.

---

## P2 · Live Continual Learning Rounds (Demonstration-Heavy, Laplace-Tiered OPD + Closed-Loop Gate)

*Scope caveat (§1.5 / §9): real LIBERO episodes on the RTX 4090 + live off-device PEAR on Modal B200 (`13.0–15.6 s` median per 2-draw turn), executed as separate ordered processes per round. Starts `30–49` were reused from earlier development (not confirmatory).*

### Deployed Learning Curve & Gate Decisions (`TABLE 6c`)

| Round | Pool (demos / corr, `demo_share`) | PEAR calls (demos ok/att, corr acc/att) | Candidates on `VAL 10–29` (vs current) | Gate Decision (`margin=2`) | Deployed `VAL 10–29` | Deployed `30–49` |
|---:|---|---|---|---|---:|---:|
| **R0 (`warm18`)** | 18 / 0 (`100%`) | — | baseline | — | **5/20** | **5/20** *(Phase 3)* |
| **R1** | 18 / 3 (`85.7%`) | 66 (`0/3` demos on starts 9,8,6; `3/3` Tier C corr on starts 5,7) | `fresh_u400_s7`: **10/20** (`+7/−2`, $p=0.090$)<br>`fresh_u400_s11`: **2/20** (`+1/−4`, $p=0.969$, blocked)<br>**`fresh_u1600_s7`: 11/20** (`+8/−2`, $p=0.055$) | **DEPLOY `fresh_u1600_s7`** | **11/20** | **13/20** (`24/40`) |
| **R2** | 18 / 6 (`75.0%` guard!) | 46 (`0/2` demos on starts 6,8; `6/6` Tier C corr on starts 7,4; lowest-scored `train4` dropped to hold `demo_share=75%`) | `fresh_u400_s7`: **9/20** (`+3/−5`, $p=0.855$, blocked)<br>**`fresh_u1600_s7`: 14/20** (`+4/−1`, $p=0.188$) | **DEPLOY `fresh_u1600_s7`** | **14/20** | **17/20** (`31/40`) |

- **Headline 2-round continual learning result (`R0 → R1 → R2`):**
  - **Deployed `VAL 10–29` (gate split):** **`5/20 (25%) → 11/20 (55%) → 14/20 (70%)`** (two consecutive `+2/20` gate deployments; zero collapse!).
  - **Deployed `30–49` (report split):** **`5/20 (25%) → 13/20 (65%) → 17/20 (85%)`** (**`10/40 → 24/40 → 31/40 = 77.5%` combined**, `+21/40` over `warm18`, using only `24` training states: `18` demos + `6` Laplace Tier C corrections!).
  - **Every system component worked together live:** (1) `75%` demo-share guard automatically dropped lower-scored Round 2 `train4` corrections (`66.7% → 75.0%`); (2) closed-loop deploy gate blocked a regression in **both** rounds (`R1: 2/20`, `R2: 9/20`) while deploying the best head (`11/20`, `14/20`); (3) teacher macro share fell **2.5×** (`33.2% → 13.4%`) as student autonomy improved (`TRAIN 2–9`: `3/8 → 4/8`).
  - Raw receipts: [rounds.jsonl](assets/full-system-4090/live/rounds.jsonl), [r1_gate.json](assets/full-system-4090/live/r1_gate.json), [r2_gate.json](assets/full-system-4090/live/r2_gate.json), [r1_report_30_49_summary.json](assets/full-system-4090/live/r1_report_30_49_summary.json), [r2_report_30_49_summary.json](assets/full-system-4090/live/r2_report_30_49_summary.json), [FIG 6b](poster/fig6b-learning-curve.png).

---

## P3 · Fair Matched-Recipe Corrections Rerun (`F_fair` on `VAL 10–29`)

*Question (§6): With the exact team 2:1 NLL recipe across 3 seeds, do single-step corrections (`opd32`, 32 states) match full demonstrations (`demos32`, 32 states)? Fixed decision bar: `mean(corr_fresh) ≥ demos32_mean − 1 = 10.67/20`.*

Source: [eval_g1_summary.json](assets/full-system-4090/fair/eval_g1_summary.json), [eval_g2_summary.json](assets/full-system-4090/fair/eval_g2_summary.json), [FIG P3](poster/fig-p3-fair-corrections.png).

| Arm | Features | Init | Seed | `VAL 10–29` | Group Mean |
|---|---|---|---:|---:|---:|
| `corr_fresh_s7` | `opd32` (corrections) | fresh | 7 | **5/20** | |
| `corr_fresh_s11` | `opd32` (corrections) | fresh | 11 | **0/20** | **2.67/20 (13.3%)** |
| `corr_fresh_s23` | `opd32` (corrections) | fresh | 23 | **3/20** | |
| `corr_parent_s7` | `opd32` (corrections) | `warm18` | 7 | **6/20** | **5.50/20 (27.5%)** |
| `corr_parent_s11` | `opd32` (corrections) | `warm18` | 11 | **5/20** | |
| `demo_fresh_s7` *(recipe check)* | `demos32` (demos) | fresh | 7 | **8/20** | 8.0/20 |
| `demos32` *(team 3-seed ref, §6)* | `demos32` (demos) | fresh | 7, 11, 23 | **11, 15, 9 / 20** | **11.67/20 (58.3%)** |

- **Verdict:** `corr_fresh` mean (`2.67/20`) falls `9.0` starts short of `demos32` (`11.67/20`) and `8.0` starts below the fixed `10.67/20` competitive bar. Even parent-initialized corrections (`5.5/20`) stay flat vs `warm18` (`5/20`). **Demonstration-heavy design (`≥75%` demos) is confirmed under a matched 3-seed recipe.**

---

## P4 · TinyML Footprint Scaling & Compressed Replay Memory

Source: [demo32_fp16.pt.json](assets/full-system-4090/extras/demo32_fp16.pt.json), [demo32_int8.pt.json](assets/full-system-4090/extras/demo32_int8.pt.json), [eval_fp16_summary.json](assets/full-system-4090/extras/eval_fp16_summary.json), [eval_int8_summary.json](assets/full-system-4090/extras/eval_int8_summary.json), [FIG 6d](poster/fig6d-tinyml-extras.png).

### P4a · Model Capacity vs On-Device Footprint (Phase 3/4, RTX 4090)

| Student Encoder | Peak GPU Memory | Solo p99 | Concurrent Shadow p99 | `demos32` NLL on `30–49` |
|---|---:|---:|---:|---:|
| SmolVLM2-500M | 1.10 GB | 51.7 ms | 70.1 ms | **5/20 (25%)** |
| **SmolVLM2-2.2B** | **4.56 GB** | **76.7 ms** | **91.7 ms** | **16/20 (80%)** |

### P4b · Replay Buffer Feature Compression (`demos32`, seed 7, discrete gripper/history columns kept exact)

| Format | Stored Bytes / State | MB / 1,000 States | Compression | Max / Mean Abs Feature Error | Closed-Loop `VAL 10–29` |
|---|---:|---:|---:|---:|---:|
| `fp32` (`demo_fresh_s7`) | 28,792 B | 27.46 MB | 1.00× | 0 / 0 | **8/20** *(team ref 11/20)* |
| **`fp16` (`demo32_fp16_s7`)** | **16,056 B** | **15.31 MB** | **1.79×** | `9.4e-4` / `3.0e-5` | **11/20** *(zero loss)* |
| **`int8` (`demo32_int8_s7`)** | **9,692 B** | **9.24 MB** | **2.97×** | `0.112` / `0.049` | **0/20** *(total collapse)* |

- **Takeaway:** `fp16` cuts replay memory by **1.79×** with zero closed-loop loss (`11/20`), whereas per-state `int8` feature quantization (~3 cm action drift) collapses closed-loop grasping completely (`0/20`).
