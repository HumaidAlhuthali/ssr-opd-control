#!/usr/bin/env bash
# Dashboard side of the live demo, run on the RTX 4090 machine (the student machine).
#
#   bash live_demo/student_side.sh start --fresh   # first start of the session: archive the old log, new run
#   bash live_demo/student_side.sh start           # restart after a crash: replays the existing log, nothing lost
#   bash live_demo/student_side.sh status          # what is running + the contract check
#   bash live_demo/student_side.sh stop
#
# Starts two background processes, logs in runs/live_demo/logs/:
#   server.py    the dashboard on 127.0.0.1:${LIVE_DEMO_PORT:-8765} (event log + videos in runs/live_demo/)
#   gpu_agent.py GPU load of this machine every 5 s
# The POST token is created once in runs/live_demo/token; `source live_demo/env.sh` exports it with the URL.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$(command -v python || command -v python3)}
DATA=${LIVE_DEMO_DATA:-runs/live_demo}
PORT=${LIVE_DEMO_PORT:-8765}
LOGS=$DATA/logs
mkdir -p "$LOGS"
[ -s "$DATA/token" ] || "$PY" -c "import secrets; print(secrets.token_hex(16))" > "$DATA/token"
TOKEN=$(cat "$DATA/token")
export LIVE_DEMO_URL="http://127.0.0.1:$PORT" LIVE_DEMO_TOKEN="$TOKEN" LIVE_DEMO_SPOOL="$DATA/spool-rtx4090.jsonl"

alive() { [ -s "$LOGS/$1.pid" ] && kill -0 "$(cat "$LOGS/$1.pid")" 2>/dev/null; }

start() {
  local fresh=${1:-}
  if alive server; then echo "server already running (pid $(cat "$LOGS/server.pid"))"
  else
    nohup "$PY" live_demo/server.py --data "$DATA" --port "$PORT" --token "$TOKEN" $fresh >> "$LOGS/server.log" 2>&1 &
    echo $! > "$LOGS/server.pid"
    for _ in $(seq 1 50); do curl -sf "$LIVE_DEMO_URL/api/health" >/dev/null && break; sleep 0.1; done
    curl -sf "$LIVE_DEMO_URL/api/health" >/dev/null || { echo "server did not come up; see $LOGS/server.log"; exit 1; }
    echo "server up: $LIVE_DEMO_URL  (log $LOGS/server.log)"
  fi
  if alive gpu_rtx4090; then echo "gpu agent already running"
  else
    nohup "$PY" live_demo/gpu_agent.py --src rtx4090 --every 5 >> "$LOGS/gpu_rtx4090.log" 2>&1 &
    echo $! > "$LOGS/gpu_rtx4090.pid"
    echo "gpu agent up (log $LOGS/gpu_rtx4090.log)"
  fi
  echo "token: $DATA/token   ->   source live_demo/env.sh   in every shell that runs the loop"
}

stop() {
  for p in gpu_rtx4090 server; do
    if alive "$p"; then kill "$(cat "$LOGS/$p.pid")" && echo "stopped $p"; fi
    rm -f "$LOGS/$p.pid"
  done
}

status() {
  for p in server gpu_rtx4090; do alive "$p" && echo "$p: running (pid $(cat "$LOGS/$p.pid"))" || echo "$p: NOT running"; done
  "$PY" live_demo/check_feed.py --url "$LIVE_DEMO_URL" || true
}

case "${1:-}" in
  start) start "${2:-}" ;;
  stop) stop ;;
  status) status ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
