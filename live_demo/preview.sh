#!/usr/bin/env bash
# Preview the dashboard with a simulated run (no GPU, no teacher):
#     bash live_demo/preview.sh [speed=10] [jump_minutes=0]
# speed 10 plays the 120 simulated minutes in 12; jump sends the first N minutes at once.
# Uses its own data folder (runs/live_demo_preview) and stops any other live_demo server on this machine.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
[ -x "$PY" ] || PY=python3
SPEED=${1:-10}
JUMP=${2:-0}
pkill -f "live_demo/server.py" 2>/dev/null || true
pkill -f "live_demo/mock_feed.py" 2>/dev/null || true
sleep 0.5
rm -rf runs/live_demo_preview
"$PY" live_demo/server.py --data runs/live_demo_preview --fresh &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
sleep 1
command -v open >/dev/null && open "http://127.0.0.1:8765/" || echo "open http://127.0.0.1:8765/"
"$PY" live_demo/mock_feed.py --speed "$SPEED" --jump "$JUMP"
echo "simulated run finished; the dashboard stays up at http://127.0.0.1:8765/ (Ctrl-C to stop)"
wait $SERVER
