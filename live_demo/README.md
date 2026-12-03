# Live demo dashboard (poster session)

A local web page that shows the continual-learning loop while it runs: the student acting on the
RTX 4090, the PEAR teacher answering from the L40S, candidate training, the deploy gate, the
deployed success rate, teacher dependence per round, and recorded rollouts.

**To run it on the real machines, follow [`SETUP_LIVE_RUN.md`](SETUP_LIVE_RUN.md).**

## Preview it with simulated data

```bash
bash live_demo/preview.sh            # 120 simulated minutes in 12, opens http://127.0.0.1:8765/
bash live_demo/preview.sh 4 60       # slower, starting at minute 60
```

The preview is for checking the page only; never show it to visitors as a result. The page no longer
marks simulated data, so the only way to tell is the source: `mock_feed.py` sends `simulated: true` in
`run_start`, and `check_feed.py` warns about it. Rounds 1–2 of the mock reuse the 2026-12-02 run's teacher
requests, gate results and deployed successes; later rounds are made up, and the videos are older clips.

## Pieces

| File | What it does |
|---|---|
| `live_loop.py`, `live_config.example.json` | The session driver for the real machines: runs the 12-02 pipeline scripts round after round and turns the files they write into events (`--dry-run`, `--preflight`, `--resume`). |
| `fake_steps.py` | Stand-ins for the heavy scripts, used only by `live_loop.py --dry-run`. |
| `../scripts/make_fresh_starts.py` | Makes and checks extra LIBERO starting layouts (starts 1000+) for practice and teacher demos (SETUP §5b). |
| `server.py` | Stdlib HTTP server. Producers POST events; browsers get them over Server-Sent Events. Appends to `<data>/events.jsonl` so a restart or reload replays the run. Stores uploaded videos and serves them with Range support. |
| `static/` | The page: plain HTML, CSS and JS with hand-built SVG charts, plus the poster's font (Source Sans 3, OFL). No CDN, so it works offline. |
| `telemetry.py` | Client for the run's Python code. Non-blocking: a background thread batches, retries and spools events, so it never slows or breaks the control loop. |
| `emit.py` | One event from a shell script (`python live_demo/emit.py stage name=train phase=start round=3`). Never fails the caller. |
| `gpu_agent.py` | GPU load from `nvidia-smi` (run one per machine). |
| `hooks.py` | Helpers that emit the run's events with the exact fields the page reads (run start, rounds, gate rule, deploys, timed inference, which episodes to film). |
| `check_feed.py` | Checks a live or saved run against the page's contract, panel by panel, including held-out start leaks. |
| `selftest.py` | 15-second end-to-end test of telemetry + hooks + server + checker, no GPU needed. |
| `student_side.sh`, `env.sh` | Start/stop the dashboard and GPU agent on the RTX 4090; export the URL and token. |
| `teacher_side.sh` | GPU agent + PEAR health check on the L40S. |
| `tunnel.sh` | One self-healing SSH link: the 4090 reaches PEAR, the L40S reaches the dashboard. |
| `mock_feed.py`, `preview.sh` | The simulated run used to preview the page. |

## Events (all carry `type`, `t` = unix seconds, `src`)

| type | fields the page uses |
|---|---|
| `run_start` | `planned_min`, `speed`, `simulated`, `machines`, `baseline {succ, n}`, `deadline_ms`, `gate_margin`, `steady {rounds_without_deploy, max_teacher_calls, max_change}` |
| `round_start` / `round_end` | `round`; the end may add `teacher_actions`, `student_actions`, `deployed` |
| `episode` | `phase` start/end, `id`, `kind` practice/demo/gate/report, `start_id`, `round`, `model`, and at the end `success`, `student_steps`, `teacher_steps` |
| `teacher` | `phase` start/end, `id`, `kind` demo_turn/label, `round`, and at the end `ok`, `used` |
| `stage` | `name` tier/train/gate/swap/report, `phase` start/progress/end/skip, `round`, `candidate`; train progress `step`, `steps`, `loss`; gate end `results [{candidate, succ, n}]`, `current {succ, n}`, `margin`, `deployed`; skip `reason` |
| `loss` | `round`, `candidate`, `step`, `loss` |
| `decisions` | 5 s summaries: `n`, `p50_ms`, `p99_ms`, `max_ms`, `late`, `handoffs` |
| `deployed` | `round`, `model`, `succ`, `n`, `val`, `report` |
| `video` | `url` (from `/api/video`), `round`, `kind`, `start_id`, `success`, `model` |
| `gpu`, `hb`, `note`, `run_end` | GPU load, heartbeat, free text, end of run |
