"""Prepare pinned real robotics dependencies without downloading the PEAR teacher."""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEAR_SHA = "31fd1cf2052c6fc989579ee77c8046d47fc0a5eb"
LIBERO_SHA = "8f1084e3132a39270c3a13ebe37270a43ece2a01"


def command(*args, **kwargs):
    subprocess.run(list(args), cwd=ROOT, check=True, **kwargs)


def checkout(name, url, sha):
    path = ROOT / "external" / name
    if path.exists():
        existing = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        if existing != sha:
            raise RuntimeError(
                f"{path} is at {existing}; expected {sha}. Existing checkout preserved."
            )
    else:
        command("git", "clone", "--no-checkout", "--filter=blob:none", url, str(path))
        command("git", "-C", str(path), "fetch", "--depth", "1", "origin", sha)
        command("git", "-C", str(path), "checkout", "--detach", sha)
    return path


def main():
    (ROOT / "external").mkdir(exist_ok=True)
    pear = checkout("pear", "https://github.com/mit-han-lab/pear.git", PEAR_SHA)
    if platform.system() == "Darwin":
        libero = checkout(
            "LIBERO", "https://github.com/Lifelong-Robot-Learning/LIBERO.git", LIBERO_SHA
        )
        command("uv", "venv", "--allow-existing", "--python", "3.11", ".venv-sim")
        python = ROOT / ".venv-sim/bin/python"
        command(
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "-r",
            "requirements/simulator-macos.txt",
        )
        command(
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--no-deps",
            "-e",
            str(libero),
            "-C",
            "editable_mode=compat",
        )
        config_dir = ROOT / ".venv-sim/etc/libero"
        config_dir.mkdir(parents=True, exist_ok=True)
        package = libero / "libero/libero"
        datasets = ROOT / "external/datasets"
        datasets.mkdir(exist_ok=True)
        paths = {
            key: str(package / sub)
            for key, sub in [
                ("benchmark_root", "."),
                ("bddl_files", "bddl_files"),
                ("init_states", "init_files"),
                ("assets", "assets"),
            ]
        }
        paths["datasets"] = str(datasets)
        (config_dir / "config.yaml").write_text(json.dumps(paths))
        device = "mps"
    elif platform.system() == "Linux":
        work = ROOT / "external/pear-work"
        command(
            "bash",
            str(pear / "scripts/install.sh"),
            "libero",
            env={**os.environ, "WORK_DIR": str(work)},
        )
        python = work / "envs/libero/bin/python"
        device = "cuda"
    else:
        raise RuntimeError("Use macOS or Linux for the simulator")
    config = json.loads((ROOT / "configs/pear_libero.json").read_text())
    config.update(
        pear_root=str(pear),
        simulator_python=str(python),
        device=device,
        vlm_cache_dir=str(ROOT / "external/huggingface/hub"),
    )
    output = ROOT / "runs/local-robotics.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(config, indent=2))
    print(f"Simulator prepared. Machine configuration: {output}")
    print("Set teacher_url to your running PEAR server before training.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
