#!/usr/bin/env bash
# One SSH connection from the RTX 4090 to the L40S that carries both directions, kept alive for the session:
#   -L ${PEAR_PORT:-8000}  the 4090's loop reaches PEAR at http://127.0.0.1:8000 (vLLM on the L40S)
#   -R 8765                the L40S's gpu agent reaches the dashboard at http://127.0.0.1:8765
#
#   bash live_demo/tunnel.sh user@l40s-host                     # direct
#   bash live_demo/tunnel.sh user@l40s-node -J user@login-host  # through a login/jump host (extra args go to ssh)
#
# Reconnects by itself if the link drops. Needs key-based SSH (no password prompt). Stop with Ctrl-C.
set -uo pipefail
[ $# -ge 1 ] || { sed -n '2,10p' "$0"; exit 2; }
HOST=$1; shift
PEAR_PORT=${PEAR_PORT:-8000}
DASH_PORT=${LIVE_DEMO_PORT:-8765}
while true; do
  echo "$(date '+%H:%M:%S') tunnel up: 4090:$PEAR_PORT -> L40S:$PEAR_PORT, L40S:$DASH_PORT -> 4090:$DASH_PORT"
  ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
      -L "127.0.0.1:$PEAR_PORT:127.0.0.1:$PEAR_PORT" -R "127.0.0.1:$DASH_PORT:127.0.0.1:$DASH_PORT" "$@" "$HOST"
  echo "$(date '+%H:%M:%S') tunnel dropped (exit $?); reconnecting in 3 s"
  sleep 3
done
