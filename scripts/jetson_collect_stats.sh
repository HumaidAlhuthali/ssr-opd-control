#!/usr/bin/env bash
# Collect tegrastats on a Jetson while a run executes. Parse with edge_scheduler.telemetry.parse_tegrastats.
# Usage: scripts/jetson_collect_stats.sh runs/jetson/tegrastats.log [interval_ms]
set -euo pipefail
OUT=${1:-runs/jetson/tegrastats.log}
INTERVAL=${2:-100}
mkdir -p "$(dirname "$OUT")"
command -v tegrastats >/dev/null || { echo "tegrastats not found (not a Jetson?)" >&2; exit 1; }
echo "# $(date -Iseconds) nvpmodel: $(nvpmodel -q 2>/dev/null | tr '\n' ' ')" > "$OUT"
exec tegrastats --interval "$INTERVAL" | while IFS= read -r line; do
  printf '%s %s\n' "$(date +%s.%N)" "$line"
done >> "$OUT"
