#!/usr/bin/env bash
# L40S side of the live demo: report this GPU's load and whether PEAR answers, to the dashboard on the RTX 4090.
#
#   LIVE_DEMO_TOKEN=<contents of runs/live_demo/token on the 4090> bash live_demo/teacher_side.sh start
#   bash live_demo/teacher_side.sh stop
#
# The dashboard is reached at http://127.0.0.1:8765 on this machine through the reverse tunnel that
# live_demo/tunnel.sh opens from the 4090 (-R 8765:127.0.0.1:8765). PEAR's health URL defaults to vLLM's
# /v1/models on port ${PEAR_PORT:-8000}; override with PEAR_HEALTH_URL.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$(command -v python || command -v python3)}
LOGS=runs/live_demo/logs
mkdir -p "$LOGS"
export LIVE_DEMO_URL=${LIVE_DEMO_URL:-http://127.0.0.1:8765}
export LIVE_DEMO_SPOOL=${LIVE_DEMO_SPOOL:-runs/live_demo/spool-l40s.jsonl}
HEALTH=${PEAR_HEALTH_URL:-http://127.0.0.1:${PEAR_PORT:-8000}/v1/models}

case "${1:-}" in
  start)
    [ -n "${LIVE_DEMO_TOKEN:-}" ] || { echo "set LIVE_DEMO_TOKEN (cat runs/live_demo/token on the 4090)"; exit 1; }
    if [ -s "$LOGS/gpu_l40s.pid" ] && kill -0 "$(cat "$LOGS/gpu_l40s.pid")" 2>/dev/null; then echo "already running"; exit 0; fi
    nohup "$PY" live_demo/gpu_agent.py --src l40s --every 5 --teacher-url "$HEALTH" >> "$LOGS/gpu_l40s.log" 2>&1 &
    echo $! > "$LOGS/gpu_l40s.pid"
    echo "gpu agent up; posting to $LIVE_DEMO_URL; PEAR health $HEALTH (log $LOGS/gpu_l40s.log)"
    curl -sf "$LIVE_DEMO_URL/api/health" >/dev/null && echo "dashboard reachable" \
      || echo "WARNING: dashboard not reachable at $LIVE_DEMO_URL yet (is live_demo/tunnel.sh running on the 4090?)"
    ;;
  stop)
    [ -s "$LOGS/gpu_l40s.pid" ] && kill "$(cat "$LOGS/gpu_l40s.pid")" 2>/dev/null && echo "stopped"
    rm -f "$LOGS/gpu_l40s.pid"
    ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
