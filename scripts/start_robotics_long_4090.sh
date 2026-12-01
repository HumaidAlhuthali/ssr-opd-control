#!/usr/bin/env bash
# One explicit experiment: isolated setup, OPD training, and full evaluations.
# Use nohup to keep the process independent of a terminal/AnyDesk connection.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 PREFLIGHT_REPORT OUTPUT_DIRECTORY" >&2
  echo "No robotics training starts without measured candidate/pilot evidence." >&2
  exit 2
fi
opd_preflight_report=$1
opd_output_directory=$2
[[ -f "$opd_preflight_report" ]] || { echo "Missing preflight report" >&2; exit 2; }
mkdir -p runs
exec 9>runs/robotics-4090-long-launch.lock
flock -n 9 || { echo "A longer robotics job is already active" >&2; exit 1; }

export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
unset PYTHONPATH LD_LIBRARY_PATH

python3 scripts/setup_robotics_4090.py

# The teacher has its own CUDA environment and is already serving on localhost.
# Both learner and simulator use the CPU, leaving its GPU allocation untouched.
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
exec .venv-learner/bin/python scripts/run_robotics_long.py \
  --config runs/robotics-4090-long-config.json \
  --preflight "$opd_preflight_report" \
  --output "$opd_output_directory"
