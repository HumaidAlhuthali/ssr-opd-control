"""Prepare a CPU learner and CPU-rendered LIBERO beside the existing GPU teacher.

All environments and renderer libraries live in this project. This does not
install system packages, alter the teacher environment, or start training.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from setup_robotics import LIBERO_SHA, PEAR_SHA, checkout

ROOT = Path(__file__).resolve().parents[1]


def command(*args, env=None):
    print("Running: " + " ".join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pear_libero_long.json")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/robotics-4090-long-config.json"
    )
    parser.add_argument(
        "--skip-simulator-install", action="store_true", help="Check an existing installation"
    )
    args = parser.parse_args()
    args.config = args.config.resolve()
    args.output = args.output.resolve()
    if platform.system() != "Linux":
        raise RuntimeError("This bootstrap is for the Ubuntu GPU PC")
    # Read the requested experiment before downloading any dependencies.
    config = json.loads(args.config.read_text())
    if config.get("environment") != "pear_libero" or config.get("mode") != "opd":
        raise ValueError("Expected the real LIBERO distributional OPD experiment")
    uv = ROOT / ".tools/uv"
    if not uv.is_file():
        found = shutil.which("uv")
        if not found:
            raise RuntimeError("Install uv in .tools/uv before running this bootstrap")
        uv = Path(found)
    missing = [name for name in ("bash", "git", "curl", "getent", "tar", "sha256sum", "patch")
               if shutil.which(name) is None]
    if missing:
        raise RuntimeError("Required existing tools are missing: " + ", ".join(missing))

    (ROOT / "external").mkdir(exist_ok=True)
    pear = checkout("pear", "https://github.com/mit-han-lab/pear.git", PEAR_SHA)
    work = ROOT / "external/pear-work"
    if not args.skip_simulator_install:
        # This pinned upstream target creates its own Python 3.10 environment,
        # LIBERO checkout, Mesa/micromamba prefix, and config under WORK_DIR.
        # Its final checker renders real initial camera observations on the CPU.
        command(
            "bash", pear / "scripts/install.sh", "libero",
            env={**os.environ, "WORK_DIR": str(work)},
        )
    simulator = work / "envs/libero/bin/python"
    if not simulator.is_file():
        raise RuntimeError(f"Simulator installation missing: {simulator}")
    libero = work / "src/LIBERO"
    revision = subprocess.check_output(
        ["git", "-C", str(libero), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != LIBERO_SHA:
        raise RuntimeError(f"Unexpected LIBERO revision: {revision}")

    runtime_env = dict(os.environ)
    for key in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "VIRTUAL_ENV", "PYTHONPATH",
                "LD_LIBRARY_PATH", "CC", "CXX", "CMAKE_PREFIX_PATH"):
        runtime_env.pop(key, None)
    runtime_env.update(
        CUDA_VISIBLE_DEVICES="",
        UV_CACHE_DIR=str(ROOT / ".tools/cache/uv"),
        UV_PYTHON_INSTALL_DIR=str(ROOT / ".tools/python"),
        UV_NO_CONFIG="1",
        UV_LOCK_TIMEOUT="7200",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_XET="1",
    )
    learner = ROOT / ".venv-learner/bin/python"
    if not learner.is_file():
        existing_python = ROOT / ".venv-vllm/bin/python"
        python = str(existing_python) if existing_python.is_file() else "3.11.14"
        command(uv, "venv", "--python", python, ROOT / ".venv-learner", env=runtime_env)
    command(
        uv, "pip", "install", "--python", learner, "--torch-backend=cpu",
        "-r", ROOT / "requirements/learner-cpu.txt", "-e", str(ROOT) + "[vlm]",
        env=runtime_env,
    )
    config.update(
        pear_root=str(pear),
        simulator_python=str(simulator),
        device="cpu",
        teacher_url="http://127.0.0.1:8000/v1",
        vlm_cache_dir=str(ROOT / "external/huggingface/hub"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".checking.json")
    temporary.write_text(json.dumps(config, indent=2) + "\n")
    # Check the actual project adapter, frozen encoder, and a small robot motion.
    # This intentionally never queries or allocates memory on the GPU teacher.
    check = r'''
import json, platform, sys, time
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
from ssr_opd.config import Config
from ssr_opd.pear import PearLibero
from ssr_opd.vlm import FrozenVLMEncoder
config = Config.load(sys.argv[1])
assert torch.version.cuda is None, "Learner must use the CPU-only torch wheel"
torch.set_num_threads(1)
encoder = FrozenVLMEncoder(config.vlm_model, config.vlm_revision, "cpu", config.vlm_cache_dir,
                          spatial_side=config.vlm_spatial_side,
                          state_encoding=config.vlm_state_encoding,
                          history_mode=config.vlm_history_mode,
                          action_contract=config.robot_action_contract)
env = PearLibero(config.pear_root, config.simulator_python, config.suite, config.task_id,
                teacher_context_mode=config.teacher_context_mode,
                action_contract=config.robot_action_contract)
try:
    observation = env.reset(config.train_trials[0])
    started = time.perf_counter()
    features = encoder.encode(observation)
    seconds = time.perf_counter() - started
    assert features.shape == (encoder.feature_dim,) and np.isfinite(features).all()
    after, done, success = env.step(np.array([0, 0, .1, 0, 0, 0, 0], dtype=np.float32))
    assert after.context["state"]["arm"]["z"] > observation.context["state"]["arm"]["z"] + 1
    manifest = dict(
        python=platform.python_version(), device="cpu", torch_cuda=torch.version.cuda,
        packages={p: version(p) for p in ["torch", "torchvision", "transformers", "accelerate"]},
        encoder=encoder.manifest, encoder_seconds=seconds,
        real_camera_views=len(observation.context["images"]), robot_motion_check=True,
        training_started=False,
    )
    Path(sys.argv[2]).write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)
finally:
    env.close()
'''
    runtime_manifest = args.output.parent / "robotics-4090-runtime.json"
    command(learner, "-c", check, temporary, runtime_manifest, env=runtime_env)
    manifest = json.loads(runtime_manifest.read_text())
    manifest.update(pear_revision=PEAR_SHA, libero_revision=revision,
                    simulator_python=str(simulator), learner_python=str(learner))
    runtime_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(args.output)
    print(f"Runtime checks passed. Experiment config: {args.output}", flush=True)
    print("The existing GPU teacher environment was not changed; training has not started.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
