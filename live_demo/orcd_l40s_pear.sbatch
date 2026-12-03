#!/usr/bin/env bash
# MIT ORCD Slurm launcher for the live-demo L40S PEAR teacher + GPU telemetry agent.
# Usage:
#   LIVE_DEMO_TOKEN="<4090 runs/live_demo/token>" sbatch --export=ALL live_demo/orcd_l40s_pear.sbatch
#
#SBATCH --job-name=live-demo-l40s-pear
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=orcd_logs/live_demo_l40s_%j.out
#SBATCH --error=orcd_logs/live_demo_l40s_%j.err
set -euo pipefail

REPO_ROOT="${OPD_REPO_ROOT:-$PWD}"
cd "$REPO_ROOT"
mkdir -p orcd_logs runs/live_demo/logs

echo "=== L40S PEAR NODE: $(hostname) ($(hostname -i || true)) at $(date) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [[ -d "${REPO_ROOT}/.tools/python/cpython-3.12.16-linux-x86_64-gnu/include/python3.12" ]]; then
  export C_INCLUDE_PATH="${REPO_ROOT}/.tools/python/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:${C_INCLUDE_PATH:-}"
  export CPATH="${REPO_ROOT}/.tools/python/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:${CPATH:-}"
fi
export TRITON_CACHE_DIR="/tmp/triton_cache_${SLURM_JOB_ID:-local}"
mkdir -p "$TRITON_CACHE_DIR"

# Start L40S GPU agent in background (posts over reverse tunnel 127.0.0.1:8765 -> 4090 dashboard)
export LIVE_DEMO_URL="${LIVE_DEMO_URL:-http://127.0.0.1:8765}"
export LIVE_DEMO_TOKEN="${LIVE_DEMO_TOKEN:?Export LIVE_DEMO_TOKEN from the 4090 runs/live_demo/token before sbatch}"
export LIVE_DEMO_SPOOL="${LIVE_DEMO_SPOOL:-runs/live_demo/spool-l40s-${SLURM_JOB_ID:-local}.jsonl}"
.venv-vllm/bin/python live_demo/gpu_agent.py \
  --src l40s --every 5 --teacher-url http://127.0.0.1:8000/v1/models \
  > "runs/live_demo/logs/gpu_l40s_${SLURM_JOB_ID:-local}.log" 2>&1 &
GPU_AGENT_PID=$!
trap 'kill "$GPU_AGENT_PID" 2>/dev/null || true' EXIT

# Start PEAR-27B-NVFP4 with SETUP_LIVE_RUN.md §3.2 settings
export OPD_MAX_MODEL_LEN="${OPD_MAX_MODEL_LEN:-12288}"
export OPD_IMAGE_LIMIT="${OPD_IMAGE_LIMIT:-4}"
export OPD_MAX_NUM_SEQS="${OPD_MAX_NUM_SEQS:-3}"
export OPD_GPU_MEMORY_UTILIZATION="${OPD_GPU_MEMORY_UTILIZATION:-0.90}"
exec bash scripts/serve_pear_4090_vllm.sh
