"""One explicitly unqualified PEAR one-transition TRAIN episode; no training.

This pilot measures the exact teacher protocol used for student labels without
claiming that the independent three-start reference qualification has passed.
It cannot authorize student labels, handoff, or a long run. The qualified
reference runner and its gates remain unchanged.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import diagnose_pear_reference as reference
from diagnose_teacher_control import digest, write_json

from ssr_opd.config import Config
from ssr_opd.pear import PearLibero, PearTeacher
from ssr_opd.teacher_prompt_budget import BF16_REVISION, LocalPromptBudget
from ssr_opd.teacher_protocol import configured_parameters, sampling_kwargs, sampling_parameters

# Exact reviewed B200 BF16 graph-serving manifest, including weight hashes,
# tokenizer assets, context/image settings, and pinned runtime versions. The
# per-launch endpoint is deliberately recorded separately from these semantics.
SERVER_MANIFEST_SHA256 = "f63a7fc54306b3dbe630f2061ed2498ac96197e850418ec1ac7005dde5735e61"
SAMPLING = {**reference.SAMPLING, "reasoning_effort": "medium"}


def validate_config(config, *, upstream_gripper_contract=False):
    if type(upstream_gripper_contract) is not bool:
        raise ValueError("Gripper-contract selection must be boolean")
    expected = dict(
        environment="pear_libero", suite="libero_object", task_id=1, max_steps=280,
        teacher_model="pear-bf16-65176e4", teacher_samples=2, teacher_max_tokens=8192,
        teacher_context_mode="one_transition", teacher_history_turns=0,
        teacher_context_limit=65536, teacher_control_contract=upstream_gripper_contract,
        robot_action_contract="upstream", vlm_history_mode="one_transition",
    )
    if any(
        type(getattr(config, name)) is not type(value) or getattr(config, name) != value
        for name, value in expected.items()
    ):
        raise ValueError("Pilot requires the exact medium one-transition upstream setup")
    if (
        configured_parameters(config, require_explicit=True)
        != sampling_parameters(max_tokens=8192, **SAMPLING)
        or 0 not in config.train_trials
        or 0 in config.validation_trials
        or 0 in config.test_trials
    ):
        raise ValueError("Pilot requires exact medium sampling and TRAIN start 0")


def bounded_deadline(wall_seconds, hard_deadline_unix):
    if (
        type(wall_seconds) not in (int, float) or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 1200
        or type(hard_deadline_unix) not in (int, float)
        or not math.isfinite(hard_deadline_unix)
    ):
        raise ValueError("Pilot requires a finite deadline and 0 < wall_seconds <= 1200")
    allowance = min(wall_seconds, hard_deadline_unix - time.time())
    if allowance <= 0:
        raise ValueError("Pilot hard deadline has already expired")
    return time.monotonic() + allowance, allowance


def source_hashes(pear_root):
    import ssr_opd.config as config_module

    return {
        **reference.source_hashes(pear_root),
        "protocol_pilot_runner": digest(__file__),
        "config.py": digest(config_module.__file__),
    }


def run(args):
    deadline, allowance = bounded_deadline(args.wall_seconds, args.hard_deadline_unix)
    config = Config.load(args.config)
    clarified = getattr(args, "upstream_gripper_contract", False)
    validate_config(config, upstream_gripper_contract=clarified)
    if digest(args.server_manifest) != SERVER_MANIFEST_SHA256:
        raise ValueError("Pilot server manifest differs from the reviewed BF16 graph server")
    server = json.loads(Path(args.server_manifest).read_text())
    hashes = source_hashes(config.pear_root)
    if any(
        hashes["upstream/" + name] != expected
        for name, expected in reference.UPSTREAM_SHA.items()
    ):
        raise ValueError("Pilot upstream prompt/environment/controller source differs")
    binding = dict(
        config_sha256=digest(args.config),
        server_manifest_sha256=SERVER_MANIFEST_SHA256,
        source_hashes=hashes,
        teacher_url=config.teacher_url,
        model_id=reference.MODEL_ID,
        revision=BF16_REVISION,
        sampling=copy.deepcopy(SAMPLING),
        limits=copy.deepcopy(reference.LIMITS),
        action_contract="upstream",
        context_mode="one_transition",
        suite="libero_object", task_id=1, trials=[0], native_horizon=280,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        kind=("unqualified-actual-pear-gripper-protocol-pilot-v2" if clarified
              else "unqualified-actual-pear-protocol-pilot-v1"),
        binding=binding, episodes=[], teacher_only=True, training_updates=0,
        collected_student_labels=0, teacher_trajectories_used_for_training=False,
        pilot_success=False, full_history_passed=False, one_transition_passed=False,
        student_labels_authorized=False, handoff_authorized=False, long_run_authorized=False,
        qualification_status="unqualified_single_training_start",
        requested_wall_seconds=args.wall_seconds, effective_wall_seconds=allowance,
        hard_deadline_unix=args.hard_deadline_unix, cleanup_errors=[],
    )
    write_json(output / "setup.json", dict(
        config=asdict(config), server=server, binding=binding,
        purpose="Observe the exact label-teacher protocol; does not satisfy qualification",
    ))
    write_json(output / "summary.json", report)
    teacher = env = None
    try:
        reference.remaining(deadline)
        counter = LocalPromptBudget(
            config.teacher_tokenizer_snapshot, 65536, image_limit=4,
            python_executable=config.teacher_tokenizer_python,
        )
        if (
            counter.manifest["model_id"] != reference.MODEL_ID
            or counter.manifest["revision"] != BF16_REVISION
        ):
            raise ValueError("Pilot token counter must use the pinned BF16 checkpoint")
        teacher = PearTeacher(
            config.teacher_url, config.teacher_model, config.pear_root,
            samples=config.teacher_samples, max_tokens=config.teacher_max_tokens,
            temperature=config.teacher_temperature,
            reasoning_effort=config.teacher_reasoning_effort,
            **sampling_kwargs(config),
            context_mode="one_transition", prompt_budget=counter,
            action_contract="upstream", student_history_mode="one_transition",
            control_contract=config.teacher_control_contract,
            timeout=min(600, reference.remaining(deadline)),
        )
        teacher.healthcheck()
        write_json(output / "teacher-model.json", teacher.manifest)
        write_json(output / "teacher-protocol.json", teacher.request_manifest)
        env = PearLibero(
            config.pear_root, config.simulator_python,
            suite="libero_object", task_id=1, teacher_context_mode="one_transition",
            action_contract="upstream", timeout=min(180, reference.remaining(deadline)),
            record_dir=str(output / "one_transition" / "videos"),
        )
        report["episodes"].append(reference.evaluate_episode(
            env, teacher, "one_transition", 0, output, deadline,
        ))
    except Exception as exc:
        report["run_error"] = dict(type=type(exc).__name__, message=str(exc))
    finally:
        for name, resource in (("environment", env), ("teacher", teacher)):
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    report["cleanup_errors"].append(dict(
                        resource=name, type=type(exc).__name__, message=str(exc),
                    ))
    try:
        report["source_unchanged"] = source_hashes(config.pear_root) == hashes
    except Exception as exc:
        report["source_unchanged"] = False
        report["source_check_error"] = dict(type=type(exc).__name__, message=str(exc))
    try:
        report["input_files_unchanged"] = (
            digest(args.config) == binding["config_sha256"]
            and digest(args.server_manifest) == SERVER_MANIFEST_SHA256
        )
    except OSError as exc:
        report["input_files_unchanged"] = False
        report["input_check_error"] = dict(type=type(exc).__name__, message=str(exc))
    episode = report["episodes"][0] if report["episodes"] else {}
    report["pilot_success"] = bool(
        episode.get("success") is True and episode.get("completed") is True
        and episode.get("aborted") is False and episode.get("truncated") is False
        and episode.get("execution_uncertain") is False
        and not report.get("run_error") and not report["cleanup_errors"]
        and report["source_unchanged"] and report["input_files_unchanged"]
    )
    report["artifacts"] = {
        str(path.relative_to(output)): digest(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != output / "summary.json"
    }
    write_json(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "server-manifest", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--hard-deadline-unix", type=float, required=True)
    parser.add_argument("--wall-seconds", type=float, default=600)
    parser.add_argument(
        "--upstream-gripper-contract", action="store_true",
        help="Explicitly test the versioned measured-command/sign/HOLD clarification",
    )
    args = parser.parse_args()
    report = run(args)
    print(json.dumps(report, indent=2))
    # A zero exit status indicates only that this single pilot episode succeeded.
    # The report's qualification/authorization fields always remain false.
    return 0 if report["pilot_success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
