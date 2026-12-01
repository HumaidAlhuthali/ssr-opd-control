"""Separate qualified-checkpoint TRAIN-0 injected-risk drill; never a final test.

Overlay this script/module onto the exact frozen qualification source tree.
The existing nominal evaluator and its results are only read, never rewritten.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

from ssr_opd import simple_handoff_demo, simple_libero
from ssr_opd.simple_handoff_demo import qualified_controller, run_injected_risk_demo
from ssr_opd.simple_libero import TASKS, SimpleLibero

ROOT = Path(__file__).resolve().parents[1]


def _checkpoint_tools():
    path = ROOT / "scripts/evaluate_simple_libero.py"
    spec = importlib.util.spec_from_file_location("frozen_simple_evaluation_loader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(args):
    tools = _checkpoint_tools()
    for module in (simple_libero, simple_handoff_demo):
        expected = ROOT / "src/ssr_opd" / (module.__name__.split(".")[-1] + ".py")
        if Path(module.__file__).resolve() != expected.resolve():
            raise ValueError("Mixed imports; use the qualified frozen tree's PYTHONPATH")
    student, teacher, checkpoint, payload, _ = tools.load_candidate(args.checkpoint, args.task)
    checkpoint_sha = tools.digest(payload)
    qualification_path = Path(args.qualification).resolve()
    original_paths = {
        "evaluation.json": qualification_path,
        "metadata.json": qualification_path.parent / "metadata.json",
        "source_hashes.json": qualification_path.parent / "source_hashes.json",
    }
    originals = {name: path.read_bytes() for name, path in original_paths.items()}
    report = json.loads(originals["evaluation.json"])
    metadata = json.loads(originals["metadata.json"])
    qualified_sources = json.loads(originals["source_hashes.json"])
    qualified_controller(report, student, checkpoint_sha256=checkpoint_sha, task_id=args.task)
    model_spec = checkpoint["model_spec"]
    parameter_count = sum(parameter.numel() for parameter in student.parameters())
    # Older v2 qualification metadata omitted these fields; its checkpoint and
    # actual student digest still bind the shared-body architecture. New branch
    # qualifications must explicitly describe their model and size.
    separate = model_spec.get("separate_gripper_body", False)
    if (metadata.get("model_spec", None if separate else model_spec) != model_spec
            or metadata.get("parameter_count", None if separate else parameter_count)
            != parameter_count):
        raise ValueError("Qualified model specification or parameter count differs")
    if (report.get("backend") != "native_libero"
            or report.get("native_robotics_evidence") is not True
            or metadata.get("checkpoint_sha256") != checkpoint_sha
            or metadata.get("task") != args.task
            or metadata.get("teacher_manifest") != teacher.manifest
            or metadata.get("evaluation_source_sha256") != qualified_sources):
        raise ValueError("Demo requires the complete matching native qualification artifact")
    if type(args.max_macros) is not int or not 1 <= args.max_macros <= 300:
        raise ValueError("max_macros must be an integer in [1, 300]")
    pear_root = Path(metadata["pear_root"]).resolve()
    required = set(tools.TRAINING_SOURCES) | {
        f"src/ssr_opd/{name}.py" for name in
        ("handoff", "handoff_runtime", "simple_handoff_eval", "types", "execution_history",
         "teacher_actions")
    } | {"scripts/evaluate_simple_libero.py", "upstream/pear/envs/libero/env.py",
         "upstream/pear/envs/libero/controller.py", "upstream/pear/agent_loop/protocol.py"}
    if not required <= set(qualified_sources):
        raise ValueError("Qualification lacks required runtime source bindings")
    source_paths = {}
    for relative, expected_sha in qualified_sources.items():
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("Qualification source paths must stay within their declared roots")
        path = (pear_root / relative.removeprefix("upstream/") if relative.startswith("upstream/")
                else ROOT / relative)
        if tools.digest(path.read_bytes()) != expected_sha:
            raise ValueError(f"Qualified runtime source changed: {relative}")
        source_paths[relative] = path
    source_paths.update({
        "src/ssr_opd/simple_handoff_demo.py": Path(simple_handoff_demo.__file__),
        "scripts/demo_simple_libero_handoff.py": Path(__file__),
    })
    source_payloads = {name: path.read_bytes() for name, path in source_paths.items()}
    source_hashes = {name: tools.digest(value) for name, value in source_payloads.items()}
    manifest = dict(
        kind="qualified-checkpoint-injected-risk-demo", checkpoint_sha256=checkpoint_sha,
        evaluated_student_sha256=report["evaluated_student_sha256"], task=args.task,
        task_contract=TASKS[args.task],
        qualification_sha256=tools.digest(originals["evaluation.json"]),
        qualification_artifacts_sha256={name: tools.digest(value)
                                       for name, value in originals.items()},
        source_sha256=source_hashes, trial_id=0, split="train", injected_risk_macro=2,
        model_spec=model_spec, parameter_count=parameter_count,
        injection="One explicit unfamiliar=True flag; measured observations/actions unchanged",
        max_macros=args.max_macros, thresholds_changed=False, additional_training_updates=0,
        additional_training_labels=0, heldout_starts_used=0,
        pear_root=str(pear_root), simulator_python=metadata["simulator_python"],
        teacher_manifest=teacher.manifest, inherited_updates=checkpoint["updates"],
        inherited_labels=checkpoint["labels"], record_video=args.record_video,
    )
    if args.check_only:
        print(json.dumps(dict(valid=True, **manifest), allow_nan=False), flush=True)
        return manifest
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Use a fresh empty demo output directory")
    for name, value in source_payloads.items():
        destination = output / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(value)
    (output / "qualified_evidence").mkdir()
    for name, value in originals.items():
        (output / "qualified_evidence" / name).write_bytes(value)
    (output / "evaluated_checkpoint.pt").write_bytes(payload)
    tools.write_json(output / "manifest.json", manifest)
    started = time.monotonic()
    try:
        tools.write_json(output / "progress.json", dict(stage="train_start_demo", trial_id=0))
        result = run_injected_risk_demo(
            lambda: SimpleLibero(
                str(pear_root), metadata["simulator_python"], task=args.task,
                record_dir=str(output / "video") if args.record_video else None,
            ), student, teacher, report, checkpoint_sha256=checkpoint_sha, task_id=args.task,
            max_macros=args.max_macros,
        )
        if (any(path.read_bytes() != originals[name] for name, path in original_paths.items())
                or any(path.read_bytes() != source_payloads[name]
                       for name, path in source_paths.items())):
            raise ValueError("Qualification evidence or runtime source changed during the demo")
        tools.write_json(output / "demo.json", result)
        tools.write_json(output / "progress.json", dict(
            stage="complete", seconds=time.monotonic() - started,
            exercise_status=result["exercise_status"], success=result["success"],
        ))
        print(json.dumps(dict(exercise_status=result["exercise_status"],
                              success=result["success"], output=str(output))), flush=True)
        return result
    except BaseException as exc:
        tools.write_json(output / "progress.json", dict(
            stage="failed", seconds=time.monotonic() - started,
            error_type=type(exc).__name__, error=str(exc),
        ))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--qualification", required=True)
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-macros", type=int, default=300)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
