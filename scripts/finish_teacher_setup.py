"""One-shot continuation of an already-started teacher installation/download."""

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    log = ROOT / "runs/teacher-download-nvfp4.log"
    executable = ROOT / ".venv-vllm/bin/vllm"
    print("Completing the isolated vLLM package installation", flush=True)
    subprocess.run(
        [
            str(ROOT / ".tools/uv"),
            "pip",
            "install",
            "--python",
            str(ROOT / ".venv-vllm/bin/python"),
            "--torch-backend=cu130",
            "-r",
            str(ROOT / "requirements/teacher-vllm-4090.txt"),
        ],
        cwd=ROOT,
        env={**os.environ, "UV_LOCK_TIMEOUT": "7200", "UV_CONCURRENT_DOWNLOADS": "4"},
        check=True,
    )
    deadline = time.monotonic() + 8 * 3600
    print("Waiting for the package installation and pinned checkpoint download", flush=True)
    while True:
        output = log.read_text(errors="replace") if log.exists() else ""
        if "Traceback (most recent call last):" in output:
            raise RuntimeError(f"Checkpoint download failed; see {log}")
        if executable.is_file() and "Completed snapshot:" in output:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("Teacher setup did not finish within eight hours")
        time.sleep(15)
    python = str(ROOT / ".venv-vllm/bin/python")
    check = subprocess.run(
        [
            python,
            "-c",
            "import torch,json; assert torch.cuda.is_available(); "
            "x=torch.randn(64,64,device='cuda'); y=x@x; torch.cuda.synchronize(); "
            "print(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,"
            "gpu=torch.cuda.get_device_name(0),finite=bool(y.isfinite().all()))))",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(check.stdout.strip().splitlines()[-1])
    if not result["finite"]:
        raise RuntimeError("CUDA matrix multiplication returned non-finite values")
    (ROOT / "runs/cuda-check.json").write_text(json.dumps(result, indent=2))
    print(f"CUDA check passed: {result}", flush=True)
    subprocess.run(["bash", str(ROOT / "scripts/serve_pear_4090_vllm.sh")], check=True)


if __name__ == "__main__":
    main()
