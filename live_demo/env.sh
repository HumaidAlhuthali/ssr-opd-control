# Source this in every shell on the RTX 4090 that runs part of the live loop:
#     source live_demo/env.sh
# Exports where telemetry.py / emit.py send events, the POST token, and this machine's spool file.
_ld_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
_ld_data="${LIVE_DEMO_DATA:-$_ld_root/runs/live_demo}"
export LIVE_DEMO_URL="http://127.0.0.1:${LIVE_DEMO_PORT:-8765}"
if [ -s "$_ld_data/token" ]; then
  export LIVE_DEMO_TOKEN="$(cat "$_ld_data/token")"
else
  echo "live_demo/env.sh: no token yet; run 'bash live_demo/student_side.sh start --fresh' first" >&2
fi
export LIVE_DEMO_SPOOL="$_ld_data/spool-rtx4090.jsonl"
unset _ld_root _ld_data
