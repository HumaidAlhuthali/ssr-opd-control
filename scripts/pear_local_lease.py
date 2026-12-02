#!/usr/bin/env python3
"""One bounded local PEAR server lease; no automatic requests or cloud calls."""

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

REVISION = "550e58fc944fce57739253a9a880b7615177acc5"
MODEL = "mit-han-lab/Qwen3.8-27B-PEAR-NVFP4"
ALIAS = "pear-27b-nvfp4-550e58fc-low"
LAUNCHER_SHA = "5f0fb0658387134f9b56e66628e7e9b537561f488b575dda096f70a67e6d5711"


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--wall-seconds", type=int, required=True)
    parser.add_argument("--context-limit", type=int, choices=(10240, 12288), default=10240)
    parser.add_argument("--gpu-utilization", type=float, choices=(.93, .94), default=.93)
    args = parser.parse_args()
    if not 900 <= args.wall_seconds <= 14400:
        raise ValueError("Local lease must be 900–14400 seconds including startup and shutdown")
    root, out = Path(args.repository).absolute(), Path(args.output).absolute()
    launcher = root / "scripts/serve_pear_4090_vllm.sh"
    if sha(launcher) != LAUNCHER_SHA:
        raise ValueError("Pinned reviewed teacher launcher changed")
    if subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True, timeout=10,
    ).strip():
        raise RuntimeError("GPU is occupied")
    with socket.socket() as sock:
        sock.settimeout(2)
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            raise RuntimeError("Teacher port is already occupied")
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    end = started + args.wall_seconds
    stop = False

    def requested_stop(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, requested_stop)
    process, error, ready = None, None, False
    env = dict(os.environ, OPD_IMAGE_LIMIT="4", OPD_MAX_MODEL_LEN=str(args.context_limit),
               OPD_CPU_OFFLOAD_GB="0", OPD_GPU_MEMORY_UTILIZATION=str(args.gpu_utilization),
               PYTHONUNBUFFERED="1")
    try:
        with (out / "server.log").open("xb") as log:
            process = subprocess.Popen(["bash", str(launcher)], cwd=root, env=env,
                                       stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        save(out / "process.json", dict(supervisor_pid=os.getpid(), server_pid=process.pid,
             started_epoch=started, dispatch_deadline=end - 35, cleanup_deadline=end,
             startup_deadline=started + 600, launcher_sha256=sha(launcher),
             supervisor_sha256=sha(__file__), model=MODEL, revision=REVISION))
        while not stop and process.poll() is None and time.time() < started + 600:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                    if r.status != 200:
                        raise RuntimeError("Teacher health failed")
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2) as r:
                    models = json.load(r)
                items = models.get("data", [])
                if (len(items) != 1 or items[0]["id"] != ALIAS
                        or items[0]["root"] != MODEL
                        or items[0]["max_model_len"] != args.context_limit):
                    raise ValueError("Unexpected live teacher identity/context")
                manifest = json.loads((root / "runs/teacher-vllm-manifest.json").read_text())
                for key, expected in dict(revision=REVISION, cpu_offload_gb=0.,
                        gpu_memory_utilization=args.gpu_utilization,
                        max_num_seqs=1, max_num_batched_tokens=1024,
                        enforce_eager=True, limit_mm_per_prompt={"image": 4, "video": 0}).items():
                    if manifest["settings"][key] != expected:
                        raise ValueError("Teacher serving contract mismatch: " + key)
                save(out / "server-manifest.json", manifest)
                save(out / "ready.json", dict(ready_epoch=time.time(), models=models,
                     server_manifest_sha256=sha(out / "server-manifest.json"),
                     dispatch_deadline=end - 35, cleanup_deadline=end))
                ready = True
                break
            except (OSError, ValueError, KeyError):
                time.sleep(2)
        if not ready:
            raise RuntimeError("Teacher did not become ready within its startup bound")
        while not stop and process.poll() is None and time.time() < end - 35:
            time.sleep(2)
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        if process is not None:
            for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 5)):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=max(0, min(wait, end - time.time())))
                except subprocess.TimeoutExpired:
                    pass
        save(out / "closed.json", dict(closed_epoch=time.time(), ready=ready, error=error,
             server_exit=process.returncode if process else None, stop_requested=stop,
             cleanup_deadline=end, within_bound=time.time() <= end,
             requests_issued_by_supervisor=0))
    if error:
        raise RuntimeError(error)


if __name__ == "__main__":
    main()
