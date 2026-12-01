"""Run one full-horizon OPD experiment with provenance and a duplicate-job lock.

This is a one-shot experiment launcher, not a compute scheduler. Training and
evaluation failures are surfaced; invalid PEAR samples are never substituted.
"""

import argparse
import fcntl
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from ssr_opd.config import Config
from ssr_opd.experiment import run
from ssr_opd.robotics_preflight import validate_preflight

ROOT = Path(__file__).resolve().parents[1]
NATIVE_HORIZONS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def validate(config):
    if config.environment != "pear_libero" or config.mode != "opd":
        raise ValueError("This launcher requires real LIBERO and student-on-policy OPD")
    if config.student_encoder != "smolvlm":
        raise ValueError("The longer experiment requires the pretrained VLM student")
    if config.max_steps < NATIVE_HORIZONS[config.suite]:
        raise ValueError("Macro-step cap would permit truncating the native episode horizon")
    if min(len(config.validation_trials), len(config.test_trials)) < 10:
        raise ValueError("Use at least ten disjoint validation and test trials")
    for location in (config.pear_root, config.simulator_python):
        if not Path(location).exists():
            raise FileNotFoundError(location)


def provenance(output, config):
    """Capture the code and declared settings used before starting the experiment."""
    archive = output / "source-snapshot.tar.gz"
    if archive.exists():
        return
    source_hashes = {}
    files = [ROOT / "pyproject.toml", ROOT / "uv.lock"]
    for directory in ("src", "scripts", "configs", "requirements"):
        files.extend(
            p for p in (ROOT / directory).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        )
    with tarfile.open(archive, "w:gz") as bundle:
        for path in sorted(files):
            relative = str(path.relative_to(ROOT))
            bundle.add(path, arcname=relative)
            source_hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    upstream = {}
    for name, path in {
        "pear": ROOT / "external/pear",
        "LIBERO": ROOT / "external/pear-work/src/LIBERO",
    }.items():
        if name == "LIBERO" and not path.exists():
            path = ROOT / "external/LIBERO"
        if path.exists():
            result = subprocess.run(
                ["git", "-C", str(path), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True,
            )
            upstream[name] = result.stdout.strip()
    manifest = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        host=platform.node(),
        python=sys.version,
        executable=sys.executable,
        pid=os.getpid(),
        configuration=config.to_dict(),
        upstream_revisions=upstream,
        source_sha256=source_hashes,
        source_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        scope="single-task, full-horizon LIBERO OPD and held-out handoff evaluation",
    )
    (output / "launch-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name in ("teacher-vllm-manifest.json", "marlin-memory-patch.json",
                 "marlin-memory-cuda-check.json", "robotics-4090-runtime.json"):
        source = ROOT / "runs" / name
        if source.exists():
            shutil.copy2(source, output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", help="Explicit path to this experiment's checkpoint")
    parser.add_argument(
        "--preflight", required=True, help="Verified candidate/pilot evidence manifest"
    )
    args = parser.parse_args()
    config = Config.load(args.config)
    validate(config)
    verified = validate_preflight(config, args.preflight)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This output directory already has an active experiment") from None
        if (output / "config.json").exists() and not args.resume:
            raise SystemExit("Existing experiment: supply --resume or a fresh output directory")
        (output / "launcher.pid").write_text(str(os.getpid()) + "\n")
        provenance(output, config)
        (output / "verified-preflight.json").write_text(json.dumps(verified, indent=2) + "\n")
        result = run(config, output, args.resume, preflight_report=args.preflight)
        print(json.dumps({
            "event": "long_robotics_run_complete",
            "labels": result["labels"],
            "updates": result["updates"],
            "student_success": result["student"]["success_rate"],
            "teacher_success": result["teacher"]["success_rate"],
            "handoff_success": result["handoff"]["success_rate"],
        }), flush=True)


if __name__ == "__main__":
    main()
