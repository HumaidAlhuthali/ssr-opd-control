#!/usr/bin/env python3
"""Replay the published 500M OPD checkpoint on three LIBERO development starts.

Uses local pinned model assets and the existing bounded evaluation supervisor.
No model download, teacher call or optimizer update is performed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_plan(args, base):
    package = args.package.resolve()
    metadata = package / "delivery.json"
    description = json.loads(metadata.read_text())
    if (description["model_id"], description["revision"]) != base.MODELS["500m"]:
        raise ValueError("The public demonstration requires the exact 500M base VLM")
    checkpoint = package / "checkpoint.pt"
    if base.sha(checkpoint) != description["checkpoint_sha256"]:
        raise ValueError("Published checkpoint digest differs")
    assets = {}
    for name, digest in description["encoder_assets_sha256"].items():
        if Path(name).name != name:
            raise ValueError("Encoder asset names must be local filenames")
        assets[str(args.model_path.resolve() / name)] = digest
    if not assets or not args.native_python.is_file() or not args.pear_root.is_dir():
        raise ValueError("Pinned model assets, native Python and PEAR checkout are required")
    return dict(
        kind=base.KIND, authorized=True, phase="evaluate", wall_seconds=900,
        source_sha256=description["source_sha256"],
        input_sha256={str(metadata): base.sha(metadata),
                      str(checkpoint): description["checkpoint_sha256"]},
        models={"500m": dict(model_id=description["model_id"],
                             revision=description["revision"],
                             path=str(args.model_path.resolve()), asset_sha256=assets)},
        checkpoints={"500m": {"forward_kl": str(checkpoint)}},
        trial_ids=[0, 1, 3], pear_root=str(args.pear_root.resolve()),
        # A venv's bin/python is commonly a symlink. Dereferencing it bypasses
        # pyvenv.cfg and silently selects the system interpreter's packages.
        native_python=str(args.native_python.absolute()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path,
                        default=ROOT / "docs/assets/base-vlm-opd500-demo")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--pear-root", type=Path, required=True)
    parser.add_argument("--native-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "_published_vlm_evaluation", ROOT / "scripts/vlm_distillation_experiment.py")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Choose a new output directory; existing runs are immutable")
    plan = make_plan(args, base)
    base.check_plan(plan)
    output.parent.mkdir(parents=True, exist_ok=True)
    plan_path = output.with_name(output.name + ".plan.json")
    base.save(plan_path, plan)
    code = base.supervise(plan_path, output)
    if code == 0:
        results = json.loads((output / "summary.json").read_text())["results"]
        print(json.dumps(dict(output=str(output), episodes=len(results),
                              successes=sum(r["success"] for r in results),
                              teacher_queries=0, optimizer_updates=0), indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
