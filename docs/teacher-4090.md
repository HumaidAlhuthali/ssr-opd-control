# PEAR teacher on an RTX 4090

## Official compressed checkpoint with vLLM

The first compatibility test uses the official mixed NVFP4/FP8 checkpoint with
standard vLLM 0.28.0. Its Marlin backend supports Ada GPUs; this does not imply
that PEAR's own Blackwell-specific server launcher supports the 4090. Actual
model loading, VRAM headroom, throughput, and robot quality still need testing.

```bash
uv venv --python 3.11 .venv-vllm
uv pip install --python .venv-vllm/bin/python --torch-backend=cu130 -r requirements/teacher-vllm-4090.txt
HF_HUB_DISABLE_XET=1 .venv-vllm/bin/python scripts/download_pear_teacher.py --variant nvfp4
bash scripts/serve_pear_4090_vllm.sh
```

The pinned checkpoint occupies about 20 GiB on disk. The launcher uses loopback
port 8000, one active sequence, eager execution, two capped-resolution images,
low reasoning effort, and 6 GiB of CPU weight offload. The first GPU-only load
exceeded VRAM during Marlin scale conversion; 6 GiB of CPU offload passed model
loading and provides additional inference headroom, at a potential throughput cost.
The launcher configures the environment's pinned CUDA 13.0 compiler and uses
vLLM's native stochastic sampler to avoid the FlashInfer sampling JIT.
It validates the cache before loading offline and
records declared settings and package versions in `runs/teacher-vllm-manifest.json`.
This manifest is not proof of successful inference. The served model name is
`pear-27b-nvfp4-550e58fc-low`; use that name in the learner configuration. Retain
the launch manifest alongside results because ordinary vLLM `/models` responses
do not expose every quantization and sampling setting.

### Tested faster configuration

The initial 6 GiB offload setup generated only about 1.8 tokens/second. A guarded,
reversible vLLM 0.28.0 patch removes an unused packed-weight copy and computes the
same scale reduction in small blocks. It passed 90 exact GPU comparisons and the
CPU test suite. The GPU allocation test reduced temporary peak memory from
100 MiB to about 2.25 MiB for its representative tensor.

With the teacher stopped, apply the patch in the isolated environment:

```bash
.venv-vllm/bin/python scripts/patch_vllm_marlin_memory.py --manifest runs/marlin-memory-patch.json
OPD_CPU_OFFLOAD_GB=0 OPD_GPU_MEMORY_UTILIZATION=0.93 bash scripts/serve_pear_4090_vllm.sh
```

This configuration loaded and began real robot-camera inference on the 4090,
measuring approximately 31 tokens/second in the server log. It retains the same
checkpoint and sampling settings. Record the patch manifest with each run; use
the patcher's `--restore` flag to restore its verified original. This is an
experimental local dependency patch, not an upstream vLLM release.

## Alternative: load the original checkpoint in NF4

This is an experimental NF4 inference route for the official PEAR checkpoint. It
does not use PEAR's Blackwell-only NVFP4 deployment. Quantization and reasoning
settings change the teacher distribution and must be reported with results.

The teacher uses an isolated Transformers 5 environment; the SmolVLM student
currently uses Transformers 4. Keep the student/simulator on a separate machine
for the first memory check. The original checkpoint download occupies about
52 GiB, even though GPU weights are quantized during loading.

From the project directory on the Ubuntu GPU machine:

```bash
uv venv --python 3.11 .venv-teacher
uv pip install --python .venv-teacher/bin/python --torch-backend=cu130 torch==2.13.0 torchvision==0.28.0
uv pip install --python .venv-teacher/bin/python -r requirements/teacher-4090.txt
.venv-teacher/bin/python scripts/download_pear_teacher.py
PYTHONPATH=src .venv-teacher/bin/python -m ssr_opd.teacher_server \
  --model-name pear-27b-nf4 --reasoning-effort low \
  --max-context-tokens 8192 --max-output-tokens 4096 \
  --cache-dir external/huggingface/hub
```

The default server binds to `127.0.0.1:8000`. Connect from the learner through a
verified SSH connection:

```bash
ssh -N -L 127.0.0.1:18080:127.0.0.1:8000 USER@GPU_HOST
curl http://127.0.0.1:18080/v1/models
```

Configure the learner with `teacher_url=http://127.0.0.1:18080/v1`,
`teacher_model=pear-27b-nf4`, `teacher_samples=2`, `teacher_workers=1`,
`max_pending=1`, and `teacher_timeout_seconds=1800` for the initial check. The
server generates samples sequentially to bound GPU memory. Truncated or invalid
actions fail the request; they are never replaced with scripted labels.

Start with a clearly labeled, small integration run. Default experiment settings
evaluate a substantial teacher baseline before the first OPD update. Tiny
validation/test splits and one-step episodes can check execution but cannot
establish task success or justify handoff promotion. Use the full disjoint
evaluation splits and episode budget for research results.

`/v1/models` records the exact checkpoint revision, NF4 format, reasoning effort,
sampling filters, and context limits. The teacher uses a PyTorch fallback when
optional DeltaNet kernels are unavailable; throughput must be measured on the
actual machine before choosing the experiment budget.
