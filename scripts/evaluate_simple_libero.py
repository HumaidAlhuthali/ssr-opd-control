"""Evaluate a frozen simple-LIBERO checkpoint, without training or label collection.

Run from the matching frozen training source tree with this script and the latest
simple_handoff_eval.py overlaid. Training environment/model source drift is rejected.
Failed qualification leaves all final test starts untouched. --check-only performs
CPU checkpoint/source validation and never creates a simulator or output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ssr_opd import policy, simple_handoff_eval, simple_libero
from ssr_opd.policy import Student
from ssr_opd.simple_handoff_eval import SimpleHandoffEvalConfig, evaluate_simple_handoff
from ssr_opd.simple_libero import FEATURE_FIELDS, FEATURE_SCHEMA, TASKS, SimpleLibero, SimpleTeacher

ROOT = Path(__file__).resolve().parents[1]
TRAINING_SOURCES = tuple(f"src/ssr_opd/{name}.py" for name in (
    "simple_libero", "simple_libero_worker", "policy", "feature_normalization",
    "hybrid_distribution", "pear",
))


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_candidate(path, task):
    """Consume one immutable checkpoint byte snapshot; never reload weights later."""
    path = Path(path).resolve()
    payload = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if (checkpoint.get("kind") != "controlled_privileged_state_libero_opd"
            or config.get("feature_schema") != FEATURE_SCHEMA or task not in config.get("tasks", [])
            or config.get("task_contracts", {}).get(task) != TASKS[task]):
        raise ValueError("Checkpoint does not match this simple LIBERO task/feature contract")
    for key, expected in (("training_trials", list(range(10))),
                          ("validation_trials", list(range(10, 40))),
                          ("test_trials", list(range(40, 50)))):
        if config.get(key) != expected:
            raise ValueError(f"Checkpoint has incompatible {key}")
    spec = checkpoint["model_spec"]
    configured_gripper_body = config.get("separate_gripper_body", False)
    declared_gripper_body = spec.get("separate_gripper_body", False)
    if (type(configured_gripper_body) is not bool or type(declared_gripper_body) is not bool
            or configured_gripper_body != declared_gripper_body):
        raise ValueError("Checkpoint separate_gripper_body model/config mismatch")
    expected = dict(feature_dim=len(FEATURE_FIELDS), action_dim=7, kind="samples", components=1,
                    hidden=config["hidden"], gripper_mode="categorical",
                    feature_normalization="standardize", covariance_mode="fixed",
                    fixed_action_std=config["action_std"])
    if any(spec.get(key) != value for key, value in expected.items()):
        raise ValueError("Checkpoint model specification disagrees with its training configuration")
    for key in ("labels", "updates", "student_executed_training_moves"):
        if type(checkpoint.get(key)) is not int or checkpoint[key] < 1:
            raise ValueError(f"Checkpoint needs a positive measured {key} count")
    if (type(checkpoint.get("teacher_executed_training_moves")) is not int
            or checkpoint["teacher_executed_training_moves"] != 0
            or checkpoint["student_executed_training_moves"] != checkpoint["labels"]):
        raise ValueError("Checkpoint does not record pure student-controlled collection")
    state = checkpoint["model"]
    if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all()
           for value in state.values()):
        raise ValueError("Checkpoint has nonfinite or invalid model state")
    calibration = checkpoint.get("input_calibration", {})
    mean = torch.zeros(len(FEATURE_FIELDS), dtype=torch.float32)
    scale = torch.tensor([.1 if "_minus_" in name or name.startswith("sin_") else 1.
                          for name in FEATURE_FIELDS], dtype=torch.float32)
    if (calibration.get("kind") != "declared-physical-scales-v1"
            or calibration.get("feature_schema") != FEATURE_SCHEMA
            or calibration.get("estimated_from_data") is not False
            or calibration.get("mean") != mean.tolist()
            or calibration.get("scale") != scale.tolist()
            or not torch.equal(state["input_normalizer.mean"], mean)
            or not torch.equal(state["input_normalizer.scale"], scale)):
        raise ValueError("Checkpoint physical calibration metadata/buffers disagree")
    with torch.random.fork_rng(devices=[]):
        student = Student(**spec)
        student.load_state_dict(state, strict=True)
    if not bool(student.input_normalizer.fitted):
        raise ValueError("Checkpoint normalizer is not fitted")
    student.input_normalizer.calibration_metadata = calibration
    student.eval()
    training_sources_path = path.parent / "source_hashes.json"
    training_sources = json.loads(training_sources_path.read_bytes())
    for relative in TRAINING_SOURCES:
        if training_sources.get(relative) != digest((ROOT / relative).read_bytes()):
            raise ValueError(f"Training source changed: {relative}; use its frozen source tree")
    return (student, SimpleTeacher(arm_std=config["action_std"]), checkpoint, payload,
            training_sources)


def run(args):
    for module in (policy, simple_libero, simple_handoff_eval):
        expected = ROOT / "src/ssr_opd" / (module.__name__.split(".")[-1] + ".py")
        if Path(module.__file__).resolve() != expected.resolve():
            raise ValueError("Mixed runtime imports; set PYTHONPATH to this frozen tree's src")
    student, teacher, checkpoint, payload, training_sources = load_candidate(
        args.checkpoint, args.task,
    )
    if not 1 <= args.max_macros <= 300:
        raise ValueError("max_macros must be in [1, 300]")
    config = SimpleHandoffEvalConfig(max_macros=args.max_macros, seed=checkpoint["config"]["seed"])
    metadata = dict(
        kind="checkpoint_only_simple_libero_evaluation", checkpoint_sha256=digest(payload),
        source_checkpoint=str(Path(args.checkpoint).resolve()), task=args.task,
        task_contract=TASKS[args.task], native_libero_task_score=TASKS[args.task]["native_task"],
        feature_schema=FEATURE_SCHEMA, feature_fields=list(FEATURE_FIELDS),
        model_spec=checkpoint["model_spec"],
        parameter_count=sum(parameter.numel() for parameter in student.parameters()),
        teacher_manifest=teacher.manifest, protocol=asdict(config),
        inherited_labels=checkpoint["labels"], inherited_updates=checkpoint["updates"],
        additional_training_updates=0, additional_training_labels=0,
        training_teacher_moves=checkpoint["teacher_executed_training_moves"],
        training_student_moves=checkpoint["student_executed_training_moves"],
        training_source_sha256=training_sources, runtime_root=str(ROOT),
        python=sys.version, torch=torch.__version__, numpy=np.__version__,
        platform=platform.platform(),
        recovery_challenge="not_run; nominal results do not establish recovery",
    )
    if args.check_only:
        print(json.dumps(dict(valid=True, **metadata), allow_nan=False), flush=True)
        return metadata
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Evaluation requires a fresh empty output directory")
    pear_root = Path(args.pear_root or checkpoint["config"]["pear_root"]).resolve()
    simulator_python = args.simulator_python or checkpoint["config"]["simulator_python"]
    paths = {str(path.relative_to(ROOT)): path for path in (ROOT / "src/ssr_opd").glob("*.py")}
    paths["scripts/evaluate_simple_libero.py"] = Path(__file__).resolve()
    for relative in ("pear/envs/libero/env.py", "pear/envs/libero/controller.py",
                     "pear/agent_loop/protocol.py"):
        paths["upstream/" + relative] = pear_root / relative
    consumed = {relative: path.read_bytes() for relative, path in paths.items()}
    hashes = {relative: digest(value) for relative, value in consumed.items()}
    for relative, value in consumed.items():
        destination = output / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(value)
    (output / "evaluated_checkpoint.pt").write_bytes(payload)
    write_json(output / "source_hashes.json", hashes)
    metadata.update(pear_root=str(pear_root), simulator_python=str(simulator_python),
                    evaluation_source_sha256=hashes)
    write_json(output / "metadata.json", metadata)
    started = time.monotonic()
    instances = 0

    def progress(stage, **details):
        row = dict(stage=stage, task=args.task, checkpoint_sha256=digest(payload),
                   elapsed_seconds=time.monotonic() - started, additional_training_updates=0,
                   additional_training_labels=0, **details)
        write_json(output / "progress.json", row)
        print(json.dumps(row, allow_nan=False), flush=True)

    def unchanged():
        if any(digest(path.read_bytes()) != hashes[relative] for relative, path in paths.items()):
            raise ValueError("Evaluation source changed during the frozen run")

    class ProgressEnvironment:
        def __init__(self, index):
            unchanged()
            self.index = index
            self.env = SimpleLibero(str(pear_root), simulator_python, task=args.task)

        def __getattr__(self, name):
            return getattr(self.env, name)

        def reset(self, trial):
            progress("resetting_evaluation_episode", environment_instance=self.index,
                     trial_id=trial)
            return self.env.reset(trial)

    def factory():
        nonlocal instances
        result = ProgressEnvironment(instances)
        instances += 1
        return result

    torch.set_num_threads(1)
    try:
        progress("qualification_started")
        result = evaluate_simple_handoff(
            factory, student, teacher, checkpoint_sha256=digest(payload), task_id=args.task,
            config=config,
        )
        unchanged()
        write_json(output / "evaluation.json", result)
        progress("complete", student_primary=result["qualification"]["student_primary"],
                 test_evaluation_performed=result["test_evaluation_performed"])
        return result
    except BaseException as exc:
        progress("failed", error_type=type(exc).__name__, error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pear-root")
    parser.add_argument("--simulator-python")
    parser.add_argument("--max-macros", type=int, default=300)
    parser.add_argument("--check-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
