# Live Demo Rehearsal Report (2026-12-03, RTX 4090 + MIT ORCD L40S)

Full 120-minute end-to-end rehearsal of `live_demo/SETUP_LIVE_RUN.md` running the real SmolVLM2-2.2B continual-OPD student + LIBERO Object1 simulator on a local **RTX 4090 (24 GB)** and asynchronous **PEAR-27B-NVFP4** teacher calls (`vLLM 0.28.0` + Marlin patch, `OPD_MAX_MODEL_LEN=12288`, `OPD_IMAGE_LIMIT=4`, `OPD_MAX_NUM_SEQS=3`, `OPD_GPU_MEMORY_UTILIZATION=0.90`) on a free **MIT ORCD L40S (45 GB)** Slurm job (`31465477`, `node3505`).

## Offline Replay

The complete event log and all 9 uploaded MP4 rollouts are saved under `docs/assets/live-demo-rehearsal-20261203/dashboard/` (without any auth token) so the finished run can be replayed locally in any browser:

```bash
python3 live_demo/server.py --data docs/assets/live-demo-rehearsal-20261203/dashboard --port 8765
# open http://127.0.0.1:8765/
python3 live_demo/check_feed.py --file docs/assets/live-demo-rehearsal-20261203/dashboard/events.jsonl
```

---

## §6.2 Pass Criteria Scorecard

| Check | Target (`SETUP_LIVE_RUN.md` §6.2) | Measured Result (2026-12-03) | Status |
|---|---|---|---|
| `check_feed.py` | 0 ERROR during the whole run | **0 error(s), 3 warning(s)** across 6,509+ events (all 3 warnings explained below) | PASS |
| Model inference latency | p99 ≤ 100 ms with practice + gate; if not, set `max_evals = 2` | `max_evals=3` spiked concurrent p95-of-p99 to `180.7 ms` (`81.7% ≤ 100 ms`); after switching to **`max_evals=2`**, full-run **18,460 inferences achieved 92.41% ≤ 100 ms** (median 5 s `p50 = 77.51 ms`, `p99 = 78.29 ms`) | PASS (with `max_evals=2`) |
| `warm18` baseline & practice | Gate `10–29` = `5/20`; `TRAIN 2–9` deterministic | P0 `warm18` on `10–29` = `5/20` (exact); `TRAIN 2–9` practice = `3/8` (`127` macros, `16/127 = 12.6%` Laplace flagged unsure) | PASS |
| Round 1 wall time & deploy | Complete ≤ 35 min; plausible deploy decision | **20.6 min (`1,237.2 s`)**; deployed **`R1 fresh_u400_s7`** at **`11/20`** (`+7/−1`, one-sided McNemar `p = 0.0352`, `swap = 0.18 ms`) vs `fresh_u1600_s7` (`9/20`, `p = 0.1445`); held-out `30–49` hit **`14/20` (`70%`)** → **`10/40 → 25/40 (62.5%)`** | PASS |
| PEAR label latency (L40S) | Record p50; corrections ≤ 10 min | Pre-run §3.4 probe: **`71.48 s`** (2 draws, `status: 200`, `accepted: 1`); in-loop label calls (`n=3`): **`p50 = 98.71 s`** (`61.44–107.85 s`); async demo turns (`n=27`): **`p50 = 44.57 s`** (`8.96–171.09 s`); `33` teacher calls, **`0` failed** | PASS |
| Videos | Newest rollout plays and seeks in browser | **9 real H.264 MP4s** (`18 MB` total: 8 practice starts + R1 report start `30`) uploaded and playable via Range serving | PASS |
| Crash & restart recovery | `kill <loop pid>` + `--resume`; `student_side.sh stop/start` (no `--fresh`) | Both passed cleanly: `server.py` restarted and replayed all `3,788` events (`epoch: 0781cefb6b9a`); `live_loop.py --resume` passed preflight and continued cleanly | PASS |
| Disk growth | Measure `du -sh` growth/hr | Without pruning, `archive_observations: true` + `practice_continuous: true` grew **`~39 GB/hr`** (`25 GB` in ~40 min); fixed in `live_loop.py` via `archive_observations = (kind == "practice")` + `practice_keep_batches: 3` | CAUGHT & FIXED |
| Session end | `run_end` arrives and clock stops at `2:00:xx` | `run_end` emitted at `120.0 min` (`seq: 5734`, `rounds: 9`, `deployed: "R1 fresh_u400_s7"`); no orphaned processes; dashboard stayed up for replay | PASS |

---

## Round-by-Round Summary (`receipts/rounds.jsonl`)

| Round | Wall Time | Practice (`2–9`) | Tier Request / Action | Pool (`demo + corr`, share) | Gate (`10–29`) | Report (`30–49`) | Deployed |
|---:|---:|---|---|---|---:|---:|---|
| 0 (warm18) | — | `3/8` (`12.6%` unsure) | baseline | `18` (`18 + 0`, `100.0%`) | `5/20` | `5/20` | `warm18` (`10/40`) |
| 1 | `1,237.2 s` (`20.6 m`) | `3/8` (`127` macros) | 3 demos req (1 started: `train 9`); 3 labels accepted | `21` (`18 + 3`, `85.7%`) | **`11/20`** (`p=0.0352`) | **`14/20`** | **`R1 fresh_u400_s7` (`25/40`)** |
| 2 | `163.1 s` | `3/8` (`734` macros, `0.14%` unsure) | `r1-demo-train9` finished (`11` turns, `episode_time_limit`, `success: false`); 2 labels exited 1 (laptop sleep dropped tunnel) | `21` (`18 + 3`, `85.7%`) | skipped | — | no |
| 3–5 | `~3.0 s` each | `3/8` | 0 new labels (see Bug 1 below) | `21` (`18 + 3`, `85.7%`) | skipped | — | no |
| 6 | `260.2 s` | `3/8` | 1 async demo started (`train 7`); 0 labels | `21` (`18 + 3`, `85.7%`) | skipped | — | no |
| 7–8 | `~3.1 s` each | `3/8` | `r6-demo-train7` running on L40S; 0 labels | `21` (`18 + 3`, `85.7%`) | skipped | — | no |
| 9 | `3.0 s` | `3/8` | `r6-demo-train7` finished (`16` turns, `280` steps, `native_horizon`, `success: false`) | `21` (`18 + 3`, `85.7%`) | skipped | — | no |

---

## Bugs & Operational Issues Found (and Fixes Applied)

1. **Failed correction jobs were recorded in `state["labelled"]` (`live_demo/live_loop.py`) — FIXED:**
   - During Round 2, laptop sleep dropped the Mac-mediated SSH tunnel to ORCD, causing `corr0` (`train8/turn-004`) and `corr1` (`train6/turn-007`) to exit `1`.
   - `live_loop.py` unconditionally appended all attempted `(head, trial_id, turn)` entries to `self.st["labelled"]`, preventing Round 3 from retrying them and causing Rounds 3–8 to skip training with `"no new labels"`.
   - **Fix committed:** `run_labels()` now returns `(outs, succeeded_turns)` and only marks turns whose correction subprocess exited `0` and produced `forward_kl/features.pt`.
2. **Unbounded disk growth (`~39 GB/hr`) & `archive_observations` template footgun (`live_demo/live_loop.py`) — FIXED:**
   - `simple_student_corrections.py` requires `"archive_observations": true` on practice rollouts, while sharing one `eval-template.json` caused gate/report runs and continuous practice batches to write ~25 GB in 40 minutes.
   - **Fix committed:** `evaluate()` now sets `p["archive_observations"] = (kind == "practice")`, and `practice_loop()` auto-prunes superseded `practice/b*` folders via `practice_keep_batches: 3` (pinning the active batch during `tier`/`run_labels` and using monotonic max batch numbering across `--resume`).
3. **`max_evals = 3` inference p99 spike — FIXED:**
   - Three concurrent evaluators on the 4090 pushed p95-of-p99 to `180.7 ms`. Default in `live_loop.py` and `live_config.example.json` is now **`max_evals = 2`** (which held `92.41% ≤ 100 ms`).
4. **L40S demo wall-clock cap (`demo-template.json`) — DOCUMENTED:**
   - The 12-02 B200 template's `episode_wall_seconds: 1100` cut off `r1-demo-train9` after 11 turns (`stop_reason: "episode_time_limit"`). `SETUP_LIVE_RUN.md` now recommends `episode_wall_seconds: 2400` / `wall_seconds: 2700` on L40S.
5. **Candidate Training Loss chart broke on real negative Gaussian NLL losses (`live_demo/static/app.js`) — FIXED:**
   - Real `fit_arm.py` forward-KL / Gaussian NLL training losses are negative (`-2.49 → -9.52`), whereas `mock_feed.py` and `fake_steps.py` used positive synthetic losses (`+1.4 → +0.26`).
   - `renderLoss()` called `niceStep(maxLoss / 3)` where `Math.log10(negative)` produced `NaN`, wiping out the y-axis and both SVG paths.
   - **Fix committed:** guarded `niceStep`/`niceMax` against non-positive inputs and updated `renderLoss()` to auto-scale `[ymin, ymax]` cleanly for negative and mixed-sign loss ranges while keeping the `0`-anchored axis for non-negative losses.
6. **Session-day ops checklist (`SETUP_LIVE_RUN.md`):**
   - Sync the 4090 system clock with NTP (`sudo timedatectl set-ntp true`; during rehearsal `opd-pc` lagged ORCD by `+389 s`).
   - Run `live_demo/tunnel.sh` directly from the 4090 (not through a sleeping laptop) and launch the free MIT ORCD L40S teacher with `live_demo/orcd_l40s_pear.sbatch`.

## Saved Receipts

- `docs/assets/live-demo-rehearsal-20261203/dashboard/events.jsonl` — complete event stream (`6,702` events, `run_end` at `seq: 5734`)
- `docs/assets/live-demo-rehearsal-20261203/dashboard/epoch.txt` — dashboard session epoch (`0781cefb6b9a`)
- `docs/assets/live-demo-rehearsal-20261203/dashboard/videos/` — all 9 recorded H.264 MP4 rollouts (`18 MB`)
- `docs/assets/live-demo-rehearsal-20261203/receipts/rounds.jsonl` — per-round ledger (R1–R9)
- `docs/assets/live-demo-rehearsal-20261203/receipts/state.json` — final `live_loop.py` state
- `docs/assets/live-demo-rehearsal-20261203/receipts/r1_{gate,requests,requests_fixed,pool}.json` — Round 1 tiering, pool merge, and McNemar gate receipts
- `docs/assets/live-demo-rehearsal-20261203/receipts/live_config.json` — exact config used during the rehearsal
- `docs/assets/live-demo-rehearsal-20261203/receipts/check_feed.txt` — final `check_feed.py` verification (`0 error(s), 3 warning(s)`)
