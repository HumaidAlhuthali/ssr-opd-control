#!/usr/bin/env bash
# Experimental Ada serving of the official PEAR mixed NVFP4/FP8 checkpoint.
# Standard vLLM chooses compatible kernels (NVFP4 may use Marlin W4A16).
# This launcher does not assert that loading, inference, or robot evaluation passed.
# Bind only to localhost; access from another machine through an SSH tunnel.
set -euo pipefail

opd_repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
opd_teacher_python=${OPD_TEACHER_PYTHON:-$opd_repo_root/.venv-vllm/bin/python}

exec "$opd_teacher_python" - "$opd_repo_root" "$@" <<'PY'
import importlib.metadata
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import sysconfig
from datetime import datetime, timezone

root = Path(sys.argv[1])
extra_args = sys.argv[2:]
if extra_args not in ([], ["--print-config"]):
    raise SystemExit("Usage: serve_pear_4090_vllm.sh [--print-config]")

revision = "550e58fc944fce57739253a9a880b7615177acc5"
model = "mit-han-lab/Qwen3.8-27B-PEAR-NVFP4"
served_name = "pear-27b-nvfp4-550e58fc-low"
expected = {
    "vllm": "0.28.0",
    "torch": "2.13.0",
    "torchvision": "0.28.0",
    "transformers": "5.10.4",
    "nvidia-cuda-nvcc": "13.0.88",
    "nvidia-nvvm": "13.0.88",
    "nvidia-cuda-cccl": "13.0.85",
}
installed = {}
for package in [*expected, "huggingface-hub", "flashinfer-python", "safetensors"]:
    try:
        installed[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        installed[package] = None

image_limit = os.environ.get("OPD_IMAGE_LIMIT", "2")
if image_limit not in ("2", "4"):
    raise SystemExit("OPD_IMAGE_LIMIT must be 2 (current observation) or 4 (one transition).")

settings = {
    "model": model,
    "revision": revision,
    "tokenizer": model,
    "tokenizer_revision": revision,
    "served_model_name": served_name,
    "quantization": "modelopt_mixed",
    "weight_formats": ["NVFP4", "FP8", "BF16"],
    "linear_backend": "auto",
    "dtype": "bfloat16",
    "max_model_len": int(os.environ.get("OPD_MAX_MODEL_LEN", "8192")),
    "max_num_seqs": int(os.environ.get("OPD_MAX_NUM_SEQS", "1")),   # live demo on the L40S: 3
    "max_num_batched_tokens": 1024,
    "gpu_memory_utilization": float(os.environ.get("OPD_GPU_MEMORY_UTILIZATION", "0.93")),
    "cpu_offload_gb": float(os.environ.get("OPD_CPU_OFFLOAD_GB", "0")),
    "enforce_eager": True,
    "limit_mm_per_prompt": {"image": int(image_limit), "video": 0},
    "mm_processor_kwargs": {"max_pixels": 262144},
    "mm_processor_cache_gb": 0,
    "reasoning_parser": "qwen3",
    "default_chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
    "generation_config": "auto",
    "download_dir": str(root / "external/huggingface/hub"),
    "host": "127.0.0.1",
    "port": 8000,
    "speculative_decoding": False,
}
if not 1024 <= settings["max_model_len"] <= 32768:
    raise SystemExit("OPD_MAX_MODEL_LEN must be between 1024 and 32768; verify GPU cache capacity.")
if not math.isfinite(settings["cpu_offload_gb"]) or settings["cpu_offload_gb"] < 0:
    raise SystemExit("OPD_CPU_OFFLOAD_GB must be finite and nonnegative.")
if (not math.isfinite(settings["gpu_memory_utilization"])
        or not 0 < settings["gpu_memory_utilization"] <= 1):
    raise SystemExit("OPD_GPU_MEMORY_UTILIZATION must be finite and in (0, 1].")
command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model]
for key in (
    "revision", "tokenizer", "tokenizer_revision", "served_model_name", "quantization", "dtype", "max_model_len",
    "max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "cpu_offload_gb",
    "limit_mm_per_prompt", "mm_processor_kwargs", "mm_processor_cache_gb",
    "reasoning_parser", "default_chat_template_kwargs", "generation_config",
    "download_dir", "host", "port",
):
    value = settings[key]
    command.extend(["--" + key.replace("_", "-"), json.dumps(value) if isinstance(value, dict) else str(value)])
command.append("--enforce-eager")
toolkit = Path(sysconfig.get_paths()["purelib"]) / "nvidia/cu13"

manifest = {
    "kind": "teacher_server_launch_configuration",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "runtime_status": "not_verified_by_this_manifest",
    "launch_profile": ("gpu_resident" if settings["cpu_offload_gb"] == 0
                       else "explicit_cpu_offload"),
    "settings": settings,
    "expected_package_versions": expected,
    "installed_package_versions": installed,
    "python": sys.version,
    "command": command,
    "environment": {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_CACHE": settings["download_dir"],
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "MAX_JOBS": "4",
        "CUDA_HOME": str(toolkit),
        "PATH": str(toolkit / "bin") + os.pathsep + os.environ.get("PATH", ""),
        "LD_LIBRARY_PATH": str(toolkit / "lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""),
    },
    "notes": [
        "Declared launch settings; this file is not evidence of successful loading or robot performance.",
        "The checkpoint uses mixed FP8/NVFP4 weights. Ada may execute NVFP4 through Marlin W4A16; inspect startup logs.",
        "Request-level chat_template_kwargs can override the recorded low-reasoning default.",
        "Checkpoint generation defaults apply unless a request overrides sampling parameters.",
        "No DFlash draft, teacher training, or project compute scheduler is enabled.",
        "Default GPU-resident serving requires the verified Marlin memory patch; CPU offload is an explicit override.",
        "The native vLLM sampler preserves top-k/top-p stochastic sampling while avoiding FlashInfer's sampling JIT.",
    ],
}
patch_manifest = root / "runs/marlin-memory-patch.json"
required_patch = settings["cpu_offload_gb"] == 0
approved_patch = {
    "patch_id": "ssr-opd-vllm-0.28.0-marlin-memory-v1",
    "vllm_version": "0.28.0",
    "current_sha256": "ddf19d5377cf8cd12d4c8e9fa41c533fb45b5dc9341670c96943f4dba5835ea0",
    "status": "patched",
}
patch_help = (
    "The reviewed vLLM 0.28.0 Marlin memory patch is required for GPU-resident serving. "
    "With the teacher stopped, run .venv-vllm/bin/python scripts/patch_vllm_marlin_memory.py "
    "--manifest runs/marlin-memory-patch.json, then retry --print-config."
)
manifest["marlin_patch_verification"] = {
    "required": required_patch, "status": "absent_explicit_cpu_offload",
}
if patch_manifest.exists():
    try:
        recorded_patch = json.loads(patch_manifest.read_text())
        if (not isinstance(recorded_patch, dict)
                or any(recorded_patch.get(key) != value for key, value in approved_patch.items())
                or not installed["vllm"]
                or installed["vllm"].split("+", 1)[0] != "0.28.0"):
            raise ValueError("Recorded patch identity/version/hash is not the reviewed patch")
        patched_module = Path(importlib.metadata.distribution("vllm").locate_file(
            "vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py"
        ))
        actual_hash = hashlib.sha256(patched_module.read_bytes()).hexdigest()
        if actual_hash != approved_patch["current_sha256"]:
            raise ValueError("Installed Marlin source hash does not match the reviewed patch")
    except (OSError, ValueError, importlib.metadata.PackageNotFoundError) as exc:
        raise SystemExit(f"Marlin patch verification failed: {exc}. {patch_help}") from exc
    manifest["runtime_patches"] = [recorded_patch]
    manifest["marlin_patch_verification"] = {
        "required": required_patch, "status": "verified",
        "patch_id": approved_patch["patch_id"], "module_sha256": actual_hash,
    }
elif required_patch:
    raise SystemExit("Marlin patch manifest is missing. " + patch_help)
if extra_args == ["--print-config"]:
    print(json.dumps(manifest, indent=2))
    raise SystemExit(0)

for package, version in expected.items():
    actual = installed[package]
    if actual is None or actual.split("+", 1)[0] != version:
        raise SystemExit(f"Expected {package}=={version}; found {actual}. Install requirements/teacher-vllm-4090.txt.")

snapshot = Path(settings["download_dir"]) / ("models--" + model.replace("/", "--")) / "snapshots" / revision
required = [
    "config.json", "tokenizer_config.json", "tokenizer.json", "processor_config.json",
    "chat_template.jinja", "generation_config.json", "hf_quant_config.json", "model.safetensors.index.json",
]
missing = [name for name in required if not (snapshot / name).is_file()]
if missing:
    raise SystemExit(f"Pinned checkpoint is not fully cached at {snapshot}: missing {missing}. Run download_pear_teacher.py --variant nvfp4 first.")
index = json.loads((snapshot / "model.safetensors.index.json").read_text())
shards = sorted(set(index["weight_map"].values()))
for name in shards:
    shard = snapshot / name
    if not shard.is_file() or shard.stat().st_size == 0:
        raise SystemExit(f"Pinned checkpoint shard is missing or empty: {shard}. Finish the checkpoint download first.")
manifest["cache_readiness"] = {"snapshot": str(snapshot), "present_required_files": required, "present_weight_shards": shards}

if not (toolkit / "bin/nvcc").is_file():
    raise SystemExit(f"Missing isolated CUDA compiler: {toolkit / 'bin/nvcc'}")
# Match PEAR's toolkit layout: pip wheels provide lib/ and versioned sonames,
# while FlashInfer's extension linker expects lib64/ and unversioned names.
if not (toolkit / "lib64").exists() and not (toolkit / "lib64").is_symlink():
    (toolkit / "lib64").symlink_to("lib", target_is_directory=True)
for library in sorted((toolkit / "lib").glob("lib*.so.[0-9]*")):
    unversioned = library.with_name(library.name.split(".so.", 1)[0] + ".so")
    if not unversioned.exists() and not unversioned.is_symlink():
        unversioned.symlink_to(library.name)

destination = root / "runs/teacher-vllm-manifest.json"
destination.parent.mkdir(parents=True, exist_ok=True)
temporary = destination.with_suffix(".tmp")
temporary.write_text(json.dumps(manifest, indent=2) + "\n")
temporary.replace(destination)
print(f"Launching {served_name}; configuration written to {destination}", flush=True)
os.chdir(root)
os.environ.update(manifest["environment"])
os.execv(sys.executable, command)
PY
