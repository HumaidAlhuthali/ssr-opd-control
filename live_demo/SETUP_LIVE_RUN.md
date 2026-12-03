# Live poster demo on the real machines: setup and run guide

**Audience:** the coding agent (or person) setting up the live demo on Suraj's machines.
- Follow the sections in order.
- Every step ends with a check. Do not move on until the check passes.
- Where this guide and the code disagree, the code wins. Read the named file before changing anything.

**What you are building:** the continual-OPD loop from the 2026-12-02 ("12-02") run, made to run unattended until the student reaches a steady state, and streamed to the dashboard in `live_demo/`. There is no fixed end time (§5, session end).
- The student, training, and the whole loop run on the **RTX 4090**.
- The PEAR teacher runs on the **L40S**.
- Visitors watch the dashboard in a browser on a laptop at the poster.

**Nothing in the dashboard may be simulated during the session.** `mock_feed.py` and `preview.sh` exist only to preview the page. Never point them at the session's dashboard.

---

## 0. Picture

```
 L40S (teacher machine)                  RTX 4090 (student machine)                      laptop at the poster
 ───────────────────────                 ───────────────────────────────────────        ──────────────────────
 vLLM: PEAR-27B NVFP4  :8000  ◄── ssh -L 8000 ─┐                                         browser
 gpu_agent.py --src l40s ─── ssh -R 8765 ──►   │  live_demo/server.py :8765  ◄── ssh -L 8765 ─┘
   (posts GPU load + PEAR health)              │    (dashboard, event log, videos)
                                               └─ live_demo/live_loop.py
                                                    ├─ practice: evaluate warm/deployed head on starts 2–9, nonstop
                                                    ├─ round: tier → labels/demos (call PEAR) → merge → fit → gate → swap → report
                                                    └─ watches the files those scripts write → events → server
                                                  gpu_agent.py --src rtx4090
```

- **One SSH connection carries both directions:** `live_demo/tunnel.sh`, run on the 4090.
- **Both servers bind to 127.0.0.1 only.** Nothing is exposed to the network.

---

## 1. What runs where, and what it costs

The loop runs the same scripts and arguments as 12-02 (`docs/full-system-4090.md` §5.1). `live_loop.py` only orchestrates them and reads their output files.

**Student acting (one "model inference")**
- Script: `scripts/simple_vlm_experiment.py evaluate` (:194–262).
- Device: 4090. SmolVLM2-2.2B encoder in fp16 on the GPU (two forward passes per decision). The head runs on CPU.
- 12-02 numbers:
  - p50 77–78 ms per decision.
  - About 4.6 GB GPU per process.
  - About 9 s per successful episode. Failures run to 280 native steps.

**Simulator**
- PEAR's LIBERO subprocess, rendered by CPU Mesa EGL.
- Device: 4090 machine's CPU.
- This is the main CPU load.

**Pick what to ask**
- Script: `experiments/real/tier_requests.py`. Scores states with last-layer Laplace variance.
- Device: CPU.
- 12-02 number: about 1 s.

**Teacher labels (Tier C)**
- Script: `scripts/simple_student_corrections.py`, one process per trajectory. One PEAR call per labelled state.
- Device: 4090 CPU (it runs `CUDA_VISIBLE_DEVICES=""`) plus PEAR on the L40S.
- Latency per 2-draw call:
  - Modal B200: 13–16 s.
  - Local 4090: about 54 s.
  - L40S: **measure it** (§3.4).

**Teacher demos (Tier D)**
- Script: `scripts/collect_pear_trajectories.py`. One PEAR call per macro; 10–27 calls per demo.
- Device: 4090 CPU (simulator) plus PEAR on the L40S.
- 12-02 number: **all 5 demos failed** (native horizon).

**Merge the pool**
- Script: `experiments/real/merge_features.py`.
- Device: CPU.
- 12-02 number: seconds.

**Fit candidates**
- Script: `experiments/real/fit_arm.py`, using `arms/live/fresh_u400_s7` and `fresh_u1600_s7`.
- Device: CPU.
- 12-02 number: 11–15 s for 2–3 fits.

**Gate test**
- Script: `evaluate` on starts 10–29, one process per candidate, then `gate_decide.py --margin 2`.
- Device: 4090 GPU and CPU.
- 12-02 numbers: 440 s (2 candidates) to 1312 s (3 weak candidates).

**Report test**
- Script: `evaluate` of the new head on starts 30–49.
- Device: 4090 GPU and CPU.
- 12-02 numbers: 168–379 s.

**PEAR server**
- Script: `scripts/serve_pear_4090_vllm.sh` (vLLM 0.28.0, NVFP4 rev 550e58fc).
- Device: **L40S**.

**Splits.** Object1, `task_id` 1:
- **Practice:** TRAIN starts 2–9. Teacher questions also come only from here.
- **Gate:** VAL 10–29.
- **Report only:** 30–49.
- The dashboard's X/40 = gate + report.

`check_feed.py` raises an ERROR if a practice or demo episode ever runs on a start outside 2–9.

### What is new compared with 12-02, and why

All of these are logged in `rounds.jsonl` and visible on the page. Say so if asked.

1. **Continuous practice.**
   - 12-02 ran 8 practice episodes per round. Here the deployed head practices on starts 2–9 nonstop, which is the dashboard's "Student practicing" row.
   - The simulator and the student are deterministic, so **repeated practice with the same head gives the same episodes**. The practice line is therefore flat between deploys. That is correct, not a bug.
   - Tiering uses the latest batch of the deployed head. States already sent to the teacher for that head are never asked again.
2. **Teacher demos run in the background.**
   - 12-02 waited 15–25 min per round for demos on a B200.
   - The L40S is slower, so the round no longer waits. A demo that finishes cleanly is encoded into the pool of the next round that merges after it.
   - Bookkeeping that follows from this: a demo's PEAR calls count in the "Teacher calls" bar of the round that started the demo, including calls it makes after that round has ended. Its moves count in "Teacher's share of moves" for the round that collects the finished demo, the same per-round macro count as 12-02's `rounds.jsonl`. So round 1 can show teacher calls but a 0% share.
   - At most `demos_in_flight` demos (default 1) run at once.
   - As in 12-02, a start whose demo failed can be demoed again (`demo_retry_same_start: true`; PEAR samples, so a retry can succeed). 12-02 retried starts 6 and 8, and every demo it ran failed. Set it to `false` to spend fewer teacher calls on starts that already failed.
3. **Label cap counts only finished demos.**
   - 12-02 kept demonstrations ≥ 75% of the pool, enforced by hand.
   - `tier_requests.py` sizes the label budget assuming requested demos will add states. Since demos are now asynchronous, `live_loop.py` caps labels using only demos that have already finished cleanly. This avoids paying for labels the merge would drop.
   - It then enforces the 75% rule at merge automatically, dropping the lowest-scored correction files first. That is the manual 12-02 rule.
4. **Skip identical refits.**
   - If the pool did not grow, new fresh fits with the same seeds would reproduce the last candidates. Train and gate are skipped and the page shows "skipped: no new labels".
5. **"Flagged unsure" per round.**
   - This is the share of that round's practice states whose Laplace score is above **round 1's** correction threshold (`tau_corr`, the 0.88 quantile in round 1), held fixed for the session.
   - It is produced by `tier_requests.py --count-above`.

### What the dashboard will honestly show

Expect the following, and explain it this way at the poster:
- **Labels are capped by the 75% demo-share rule.**
  - The warm pool has 18 demo states, so at most 6 correction states fit unless a teacher demo succeeds.
  - In 12-02, round 1 used 3 corrections and round 2 used 6 (one file was dropped).
  - So **after about two rounds, label requests drop to zero unless a demo succeeds**. Train and gate are then skipped and the deployed model holds.
  - The falling "Teacher calls" bars after that point come from the budget rule as much as from the student needing less help. Say so.
- **Teacher demos count as teacher calls** in the round that started them, 10–27 calls each.
  - A round that starts a demo will usually have more than 10 calls, which postpones "Steady".
- **The steady-state rule** (2 rounds without a better model, ≤ 10 teacher calls in the last round, success within ±2/40) is a rule for this demo, not part of the method. It also **ends the session**: once it has held for more than `stop_after_steady_rounds` (5) rounds in a row, that is at the 6th steady round, the loop ends the run. That can be before or after two hours.
- **Teacher demos can keep the session from ending.** A round whose demo makes more than 10 calls is not steady, and calls count toward the round that started the demo. With `demo_retry_same_start: true` and `demos_in_flight: 1`, a new 10–27-call demo can start every round on a start that keeps failing, so the rule may never hold. If the rehearsal shows this, set `demo_retry_same_start: false` (each start is demoed at most once, so demos run out), or set `max_minutes` as a safety cap.

---

## 2. Prerequisites (both machines)

1. **Code.**
   - Check out the branch that contains `live_demo/` and these three small, additive patches:
     - `scripts/serve_pear_4090_vllm.sh`: `max_num_seqs` reads `OPD_MAX_NUM_SEQS` (default 1, unchanged).
     - `experiments/real/fit_arm.py`: `fit.json` gains `loss_curve`. Training is unchanged.
     - `experiments/real/tier_requests.py`: new optional `--count-above`. Output is unchanged without it.
   - Check: `git diff origin/main -- scripts/serve_pear_4090_vllm.sh experiments/real/fit_arm.py experiments/real/tier_requests.py` shows only those lines.
2. **The 12-02 environment on the 4090** (`docs/full-system-4090.md` §3, and `docs/team-poster-and-agent-handoff.md` for the student env):
   - Student env: the Python used for the 12-02 evaluations (`.venv` or `.venv-smolvla`, with torch 2.13.0+cu130 and transformers 5.22.2). This becomes `python` in the config.
   - LIBERO env: `external/pear-work/envs/libero/bin/python` (PEAR 31fd1cf, LIBERO 8f1084e).
   - SmolVLM2-2.2B-Instruct rev be92141c at the path in the eval template.
   - PEAR tokenizer snapshot under `external/huggingface/hub`, and `.venv-vllm` as `tokenizer_python`. The 4090 checks every prompt's token count locally.
   - Warm start: `docs/assets/multi-budget-opd/warm/22b-forward_kl.pt` and `22b-forward_kl-features.pt`.
3. **Templates.** Build them exactly as in `docs/full-system-4090.md` §3 step 2:
   - `runs/live/eval-template.json` (`live_loop.py` automatically sets `archive_observations: true` for practice plans and `false` for gate/report plans)
   - `runs/live/demo-template.json`, with `server_ready` pointing at `runs/live/ready.json`. On an L40S (~60–90 s/turn), bump `episode_wall_seconds` / `wall_seconds` from the B200 values (`1100` / `1200`) to `2400` / `2700` so multi-turn demos do not stop early at `episode_time_limit` (the loop now also applies 2880 / 3180 as floors, see `demo_native_steps` in §5)
   - `runs/live/corr-template.json`, likewise
   - Reuse the 12-02 ones if they still exist on the 4090: `runs/fullsystem-20261202/runs/live/*.json`.
4. **Clock sync and clean 4090 GPU.**
   - Ensure the 4090 clock is NTP-synced (`sudo timedatectl set-ntp true`) so event timestamps match the L40S host (`check_feed.py` warns on skew).
   - The PEAR server must not run on the 4090 any more.
   - Check: `nvidia-smi` shows no other processes.

---

## 3. L40S: serve PEAR

1. **Environment.** Same as the 4090 teacher setup:
   - `.venv-vllm` from `requirements/teacher-vllm-4090.txt`.
   - Weights from `python scripts/download_pear_teacher.py --variant nvfp4`.
   - The Marlin patch from `scripts/patch_vllm_marlin_memory.py`. The L40S is Ada, like the 4090, so the same NVFP4→Marlin path applies.
   - The launcher refuses to start if the patch manifest is missing (`serve_pear_4090_vllm.sh` :129–167).
2. **Start it** (in tmux):
   ```bash
   OPD_MAX_MODEL_LEN=12288 OPD_IMAGE_LIMIT=4 OPD_MAX_NUM_SEQS=3 bash scripts/serve_pear_4090_vllm.sh
   ```
   - `12288` and `4` images are required by one-transition requests. The defaults, 8192 and 2, fail the client's health check.
   - `OPD_MAX_NUM_SEQS=3` lets 1 demo and 2 label jobs run at once. If vLLM runs out of KV cache at 3, use 2 and set `labels_in_flight: 1`.
   - Do **not** use `scripts/pear_local_lease.py`. It assumes the teacher shares the student's GPU and asserts `max_num_seqs == 1`.
3. **Check:**
   ```bash
   curl -s 127.0.0.1:8000/v1/models | python -m json.tool | head -30
   ```
   The output must show all of these:
   - id `pear-27b-nvfp4-550e58fc-low`
   - root `mit-han-lab/Qwen3.8-27B-PEAR-NVFP4` at revision `550e58fc…`
   - `max_model_len` ≥ 12288

   The client (`src/ssr_opd/pear.py` `healthcheck()` :326–364) rejects anything else.
4. **Measure latency.** After the tunnel (§4) is up, run one correction job from the 4090 on any archived 12-02 student trajectory and note `http.json` `elapsed_seconds`.
   - Write the p50 in `rounds.jsonl` notes.
   - It decides the round time (§6).
5. **GPU agent.** After the tunnel is up and the token exists (§4):
   ```bash
   LIVE_DEMO_TOKEN=<contents of runs/live_demo/token on the 4090> bash live_demo/teacher_side.sh start
   ```
   - It prints "dashboard reachable".
   - It reports `teacher_up` from `/v1/models` every 5 s. The dashboard's status strip shows "L40S … GPU x%".

---

## 4. RTX 4090: dashboard, tunnel, ready file

```bash
cd ~/ssr-opd-control
bash live_demo/student_side.sh start --fresh   # dashboard on 127.0.0.1:8765 + GPU agent; creates runs/live_demo/token
source live_demo/env.sh                        # LIVE_DEMO_URL / LIVE_DEMO_TOKEN / LIVE_DEMO_SPOOL for this shell
tmux new -s tunnel 'bash live_demo/tunnel.sh <user>@<l40s-host>'      # add "-J <user>@<login-host>" if needed
```

**Checks:**
- **On the 4090:**
  - `curl -s 127.0.0.1:8000/v1/models` lists the PEAR model. That is the `-L` direction.
- **On the L40S:**
  - `curl -s 127.0.0.1:8765/api/health` answers `{"ok": true, ...}`. That is the `-R` direction.
- **Ready file, created only after PEAR answers.** It must outlast the session:
  ```bash
  python - <<'EOF'
  import json, time; t = time.time()
  json.dump(dict(ready_epoch=t, dispatch_deadline=t + 12*3600, cleanup_deadline=t + 12*3600 + 60),
            open("runs/live/ready.json", "w"))
  EOF
  ```
- **Plumbing test, no GPU:**
  ```bash
  python live_demo/selftest.py
  ```
  It must end with `0 error(s)`. It uses its own throwaway server, so it never touches the session's log.
- **Laptop:**
  ```bash
  ssh -N -L 8765:127.0.0.1:8765 <user>@<4090-host>
  ```
  Open `http://127.0.0.1:8765/` in Chrome, full screen (⌃⌘F). The layout is designed for 1920×1080; it scrolls a little on shorter screens.

Restart rules:
- `student_side.sh start` **without** `--fresh` restarts the dashboard and replays the full event log, so nothing is lost.
- Use `--fresh` exactly once, at the start of the session.

---

## 5. Configure the loop

```bash
cp live_demo/live_config.example.json live_demo/live_config.json
```

Edit it. These keys matter; the defaults are the 12-02 values.

**Paths**
- `python`: the student env Python that ran the 12-02 evaluations.
- `eval_template`, `demo_template`, `corr_template`, `ready_json`: from §2 and §4.
- `warm_head`, `warm_features`, `warm_demo_states` (18): warm18.
- `run_dir`: a **new** folder per session. `runs/live_demo_run` for the session; something else for rehearsals.

**Baseline (`baseline_gate_dir`, `baseline_gate_succ` 5, `baseline_report_succ` 5)**
- The P0 reproduction check from `docs/full-system-4090.md` §3 step 3 (warm18 on 10–29 must score **5/20**).
- Run it once in rehearsal. Its folder (`runs/live/eval/gate-r0/warm18`) is the gate's round-0 "current".
- The page's starting point is 5 + 5 = 10/40.

**Learning settings**
- `candidates`: `fresh_u400_s7` and `fresh_u1600_s7`. These are the two R2 used; u1600_s7 won both 12-02 rounds.
- `margin`: 2.
- `max_demos_round1` / `max_demos`: 3 and 2.
- `demo_share`: 0.75.
- `demos_in_flight`: 1. Set 0 for labels only.
- `demo_retry_same_start`: true (12-02 behavior). With new layouts (§5b) set it to false: every batch brings new failed starts, so a demo never needs to repeat one.
- `demo_native_steps`: 336. Teacher demos may run up to 336 simulator steps, 20% past the 280-step student limit, so a teacher that is close to finishing is not cut off. Student practice, gate and report keep 280. A demo that succeeds after step 280 shows a slower path than the student is scored on; set null to keep demos at 280.
- `demo_max_macros` (30), `demo_episode_wall_s` (2880), `demo_wall_s` (3180): floors applied over `demo_template`, sized for 336 steps at L40S speed. The template's own values win if they are larger.
- `labels_in_flight`: 2. `demos_in_flight + labels_in_flight` must be ≤ PEAR `max_num_seqs`.

**4090 load**
- `max_evals`: 2 (default after the 2026-12-03 rehearsal; 3 spiked concurrent p99 above 180 ms, while 2 kept >92% of inferences within 100 ms).
- Practice yields to gate, report and encode work.
- `practice_continuous`: true. Set false to run one practice batch per deployed head.
- `practice_keep_batches`: 3 (auto-prunes superseded `practice/b*` archives so continuous practice stays ~3–4 GB instead of growing ~39 GB/hr; set 0 to keep all batches).

**Session timing and end**
- `stop_after_steady_rounds`: 5. The session ends after the round at which the page's steady-state rule has held for more than 5 rounds in a row (6 steady rounds). The loop computes the rule exactly as the page does, then sends `run_end` with the reason, stops practice and freezes the page clock. The loop prints and notes the current streak after each round.
- `max_minutes`: null, meaning no time limit. Optional safety cap: `--minutes N` sets it. With a cap, the loop stops starting rounds `no_new_round_if_left_min` (12) minutes before it, or when less than 0.8 × the median round time remains, and ends at the cap.
- `min_round_s`: 480, so an idle round still lasts 8 minutes. Reaching steady state takes at least 2 rounds, and ending takes 6 steady rounds, so after the last change the session runs at least about 50 more minutes.
- `chart_min`: 120. This is only the page's time axis at the start; it stretches once the run goes longer. (Older configs with `planned_min` are read as `chart_min`.)
- To end early by hand: Ctrl-C the loop. The page keeps the last state but gets no `run_end`, so its clock keeps running.

### 5b. More practice starts: new layouts (optional, recommended)

LIBERO has 50 starting layouts per task. Gate and report use 10–49 and the warm start used 0–1, which leaves practice only 2–9. The student's practice is deterministic, so after round 1 it fails the same few starts every time: the 2026-12-03 runs asked nothing new after round 1, and every demo after round 1 went to start 4.

`scripts/make_fresh_starts.py` makes more layouts the way LIBERO made its 50: LIBERO places the objects at random in the task's allowed regions, one seed per layout. Start 1000+k is layout k. Only practice and teacher demos use them; gate and report stay on 10–49, so the page's numbers are measured exactly as before.

1. Make 200 layouts and check them (about 5–15 min, CPU; the PEAR server is not needed):
   ```bash
   .venv/bin/python scripts/make_fresh_starts.py --template runs/live/eval-template.json --task 1 \
       --count 200 --out runs/live/fresh-starts/object1.npy
   ```
   It must print `check passed`. The check confirms that start 3 is identical with the new layouts switched on, and that starts 1000–1004 open and differ from each other and from 0–9. If it fails, stop and report: PEAR's `LiberoEnv` then reads layouts some other way than LIBERO's `Benchmark.get_task_init_states`, which `use_fresh_starts` in `src/ssr_opd/robot_sim.py` relies on. Open `runs/live/fresh-starts/check/trial-1000.mp4` and `trial-1001.mp4` and confirm they show the same table with the objects moved.
2. In `live_config.json`:
   ```json
   "practice_starts": "2-9,1000-1199",
   "practice_batch_size": 8,
   "fresh_starts": "runs/live/fresh-starts/object1.npy",
   "demo_retry_same_start": false
   ```
   Each practice batch is the next 8 starts of the pool in a fixed shuffled order, so one batch still takes as long as before and every round sees starts it has not seen yet. Preflight refuses practice starts that overlap 10–49, starts 50–999, and a layouts file whose check did not pass.
3. Run the dry run (§6.1) once with this config, then the rehearsal.

What to expect, and what this does not change:
- Teacher demos and labels now go to many different starts instead of start 4 over and over.
- Demos still run one at a time on the L40S, about 15–40 min each, so a session gets about the same **number** of demos. This changes where they are, not how many.
- Practice success on the page is now over different starts each batch, so it moves around more. The success-rate chart (gate + report) is unaffected.

---

## 6. Dry run (no GPU, about 8 min) → rehearsal (until it ends on its own) → session

### 6.1 Dry run

This runs `live_loop.py` with `fake_steps.py` in place of the heavy scripts. The file layouts are identical; `make_plan.py` and `gate_decide.py` are the real ones. Run it against a scratch dashboard:

```bash
python live_demo/server.py --data runs/dry_dash --port 8766 --token t --fresh &
LIVE_DEMO_URL=http://127.0.0.1:8766 LIVE_DEMO_TOKEN=t python live_demo/live_loop.py --dry-run --preflight   # preflight ok
LIVE_DEMO_URL=http://127.0.0.1:8766 LIVE_DEMO_TOKEN=t python live_demo/live_loop.py --dry-run             # about 8 min
python live_demo/check_feed.py --url http://127.0.0.1:8766      # 0 errors; open the page on :8766 too
```

### 6.2 Rehearsal

This is mandatory, the day before, full length, on the real machines.
- Use a separate `run_dir` (e.g. `runs/live_demo_rehearsal`) and `--fresh` on the dashboard.
- Watch it with:
  ```bash
  python live_demo/check_feed.py --watch 60
  ```

Pass criteria. Write the numbers down.

| Check | Pass |
|---|---|
| `check_feed.py` | 0 ERROR during the whole run |
| Model inference p99 (stage table and timeline) | ≤ 100 ms with practice and gate running together. If not, set `max_evals` to 2 |
| warm18 practice on 2–9 | Close to the 12-02 R1 rollouts. Deterministic, so the same every batch |
| Round 1 | Tier, labels, fit, gate and decision complete in ≤ 35 min. The deploy decision is plausible against 12-02 (u1600_s7 11/20 vs 5) |
| PEAR label latency p50 | Recorded. Corrections finish in ≤ 10 min |
| Videos | The newest rollout plays and seeks on the laptop browser |
| Crash test | `kill <loop pid>` mid-gate (plain `kill`/Ctrl-C stops its child jobs too, and does not end the run on the page), then run `python live_demo/live_loop.py --config live_demo/live_config.json --resume`. The page continues. Then `bash live_demo/student_side.sh stop && bash live_demo/student_side.sh start` (no `--fresh`). The page replays and continues |
| Disk | `du -sh <run_dir>` growth per hour. Every practice turn archives `before/after.json` and `features.pt`. Keep 3× the rehearsal's growth free |
| Session end | The loop ends on its own after 6 steady rounds in a row: `session ended: steady state held for 6 rounds in a row` in the notes, `run_end` arrives, the clock stops. Write down how long it took. If it never settles, see the demo note in §1 |

### 6.3 Session day

| When | Do |
|---|---|
| T−60 min | L40S: start PEAR (§3), check `/v1/models` |
| T−40 | 4090: `bash live_demo/student_side.sh start --fresh`; tunnel; `ready.json`; L40S `teacher_side.sh start` |
| T−30 | `python live_demo/selftest.py` gives 0 errors, then `python live_demo/live_loop.py --config live_demo/live_config.json --preflight` prints `preflight ok` |
| T−10 | Laptop tunnel; browser full screen on the page |
| T0 | `tmux new -s loop 'source live_demo/env.sh && python live_demo/live_loop.py --config live_demo/live_config.json'` |
| During | Second tmux pane: `python live_demo/check_feed.py --watch 60`. Read the "notes" lines: the loop reports failed steps there and on the page's feed |
| End | No fixed time. The loop ends itself once steady state has held for more than 5 rounds in a row (or at `--minutes`, if set): it emits `run_end` and stops practice. Keep the dashboard up for questions. It replays from the log |

**Only start the loop once the preflight passes.** It checks:
- the templates, warm files and baseline folder exist;
- `ready.json` lasts the session;
- PEAR serves the right model;
- the candidate recipes exist;
- the dashboard answers.

---

## 7. How the loop reports to the page

`live_loop.py` never changes how the scripts work. It **watches the files they already write** and turns them into events, using `live_demo/hooks.py` and `telemetry.py`:

| File written by the pipeline | Event | Panel |
|---|---|---|
| `<eval out>/<arm>/<case>/` appears | `episode` start (kind practice / gate / report, `start_id` from `object1-s<T>`) | System Overview rows |
| `turn-NNN/action.json` (`inference_seconds`) | `tel.decision(ms)`, sent as 5 s summaries | Model inference time, stage table |
| `<case>/summary.json` (`success`, `trace`) | `episode` end (`success`, `student_steps`) | practice line, test rows, gate progress |
| `<case>/trial-<T>.mp4` (when `video_trial_ids` asks for it) | uploaded, then `video` | Robot rollouts |
| `requests.json` + `requests-fixed.json` | `stage tier` end (`demos`, `labels`, `student_steps`, `states`, `flagged`) | Pick what to ask; flagged-unsure bars |
| `**/started.json`, `**/http.json` in correction and demo folders | `teacher` start/end (`kind` label / demo_turn, `ok`) | Answering requests, teacher calls |
| demo `<case>/summary.json`, `progress-*.json` | demo `episode` end (`success`, `teacher_steps`) | Teacher demonstrating, share of moves |
| `cand/<c>/fit.json` `loss_curve` | `stage train` progress + `loss` | Candidate Training Loss |
| `gate.json` | `stage gate` end (`results`, `current`, `margin`, `deployed`) | gate row, loss status |
| state switch to the new head | `stage swap` (ms) | swap row |
| report evaluation | `stage report` and `deployed` (`val`, `report`) | Student Success Rate |

Video cadence (`hooks.VideoSchedule` logic, built into the loop):
- one practice clip per round, a different start each round;
- the first report episode (start 30) of every newly deployed model.

Recording is the simulator's own `imageio` H.264 writer (1024×512, 20 fps). It costs CPU encoding only.

Other outputs:
- The loop also appends a **`rounds.jsonl`** line per round in `run_dir`, in the 12-02 schema subset: calls, demos, corrections, pool, `gate.json`, deployed scores, and teacher vs student macros.
- It keeps **`state.json`** for `--resume`.
- These are the receipts for the report afterwards.

---

## 8. Troubleshooting

| Symptom | Likely cause → fix |
|---|---|
| `preflight failed: PEAR not reachable` | The tunnel is down or PEAR isn't up. Check the `tunnel.sh` tmux; on the L40S, `curl 127.0.0.1:8000/v1/models` |
| Correction jobs exit non-zero at once | `ready.json` is missing or expired, `corr-template.json` paths are wrong, or the PEAR health check failed (model id, root/revision, `max_model_len` < 12288). Read `run_dir/logs/r<R>-corr<i>.log` |
| `evaluate` exits at once with "Checkpoint and live encoder differ" | The eval template's `model`/`device` differs from the one warm18 was encoded with. Use the 12-02 template |
| warm18 gate check is not 5/20 | Wrong environment (the transformers<5 trap) or plan paths. Stop; every number depends on this (`docs/full-system-4090.md` troubleshooting) |
| Page: "No data for N s" | The loop or the 4090 GPU agent stopped, or (L40S side) the reverse tunnel is down. `bash live_demo/student_side.sh status` |
| Inference p99 above 100 ms | Too many evaluation processes for this CPU/GPU. Set `max_evals` to 2 and resume |
| Rounds keep saying "skipped: no new labels" | Expected once the 75% demo-share cap is reached and no demo succeeds (§1). Not a fault |
| Videos don't appear | `video_trial_ids` was not honored (check the plan in `run_dir/plans`), or the mp4 is still being written. The loop waits for the size to settle |
| Loop crashed | `python live_demo/live_loop.py --config live_demo/live_config.json --resume`. A round in progress is closed as "interrupted" and the loop goes on with the next round number. If the crash came after a new model went live but before its 30–49 report, the report is run first, so the page gets that model's score. The page keeps the history. After a hard crash (`kill -9`, OOM), first stop leftover jobs: `pkill -f 'simple_vlm_experiment.py\|simple_student_corrections.py\|collect_pear_trajectories.py'` |

---

## 9. Files

| File | Role |
|---|---|
| `live_loop.py` | The session driver (this guide). `--dry-run`, `--resume`, `--minutes` |
| `live_config.example.json` | Settings to copy and edit |
| `hooks.py` | Event helpers with the page's exact field names (run start, rounds, gate rule, deploys, timed inference, video schedule) |
| `telemetry.py` | Non-blocking event client (queue, batching, retry, spool) |
| `check_feed.py` | Checks a live or saved run against the page's contract, including the held-out guard |
| `selftest.py` | 15 s end-to-end plumbing test |
| `student_side.sh`, `env.sh`, `teacher_side.sh`, `tunnel.sh` | Start/stop scripts per machine and the SSH link |
| `server.py`, `static/` | The dashboard |
| `fake_steps.py` | Stand-ins used only by `--dry-run` |
| `mock_feed.py`, `preview.sh` | UI preview with invented data. **Never during the session** |
