"""Pinned local NVFP4 PEAR pilot, separate from BF16 qualification and student OPD.

dry-validate reads archived observations and runs the offline tokenizer only.
run attempts TRAIN0 using the unchanged reference evaluator and exact raw upstream
macros. Both paths enforce the corrected one-transition gripper context. No
student, labels, optimizer, cloud allocation or scripted task actions are used.
The historical medium4096 profile remains the default (600 seconds maximum).
xhigh7000 is an explicit alternative with a 900-second and 49152-output-token cap.
xhigh_budget6000 separately caps thinking at 6000 of 7000 completion tokens and
wall time at 600 seconds. It never sends a reduced completion allowance.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType

from diagnose_teacher_control import audit_request, digest, write_json

from ssr_opd.config import Config
from ssr_opd.pear import PEAR_ACTION_PARSING_VERSION, PearLibero, PearTeacher
from ssr_opd.teacher_control_contract import (
    UPSTREAM_CONTROL_CONTRACT_TEXT,
    UPSTREAM_OBSERVATION_PREFIX,
)
from ssr_opd.teacher_prompt_budget import REVISION, LocalPromptBudget
from ssr_opd.teacher_protocol import configured_parameters, sampling_kwargs, sampling_parameters

KIND = "unqualified-local-nvfp4-corrected-control-pilot-v1"
MODEL_ID = "mit-han-lab/Qwen3.8-27B-PEAR-NVFP4"
MODEL_ALIAS = "pear-27b-nvfp4-550e58fc-low"
SERVER_PROFILE = dict(
    model=MODEL_ID, revision=REVISION, tokenizer=MODEL_ID, tokenizer_revision=REVISION,
    served_model_name=MODEL_ALIAS, quantization="modelopt_mixed",
    weight_formats=["NVFP4", "FP8", "BF16"], linear_backend="auto", dtype="bfloat16",
    max_model_len=10240, max_num_seqs=1, max_num_batched_tokens=1024,
    cpu_offload_gb=0.0, gpu_memory_utilization=0.93, enforce_eager=True,
    limit_mm_per_prompt={"image": 4, "video": 0},
    mm_processor_kwargs={"max_pixels": 262144}, mm_processor_cache_gb=0,
    reasoning_parser="qwen3", generation_config="auto", speculative_decoding=False,
    host="127.0.0.1", port=8000,
)
RUNTIME_VERSIONS = {
    "vllm": "0.28.0", "torch": "2.13.0+cu130", "torchvision": "0.28.0+cu130",
    "transformers": "5.10.4", "nvidia-cuda-nvcc": "13.0.88",
    "nvidia-nvvm": "13.0.88", "nvidia-cuda-cccl": "13.0.85",
}
MARLIN_PATCH_SHA = "ddf19d5377cf8cd12d4c8e9fa41c533fb45b5dc9341670c96943f4dba5835ea0"
REFERENCE_SHA = "88b880cba3d4a6b7a60cafcf3f91648e51b06fc3ad8074117c242fb680071b93"
REFERENCE_FIX_COMMIT = "fa15a42"
LIMITS = dict(macro_requests=24, completion_tokens_per_request=4096, total_completion_tokens=32768)
SAMPLING = dict(temperature=1., top_p=.95, top_k=-1, repetition_penalty=1.,
                reasoning_effort="medium", enable_thinking=True, preserve_thinking=True)


@dataclass(frozen=True)
class PilotProfile:
    name: str
    reasoning_effort: str
    completion_tokens_per_request: int
    total_completion_tokens: int
    wall_seconds_maximum: int


PROFILES = MappingProxyType({
    "medium4096": PilotProfile("medium4096", "medium", 4096, 32768, 600),
    "xhigh7000": PilotProfile("xhigh7000", "xhigh", 7000, 49152, 900),
    "xhigh_budget6000": PilotProfile("xhigh_budget6000", "xhigh", 7000, 49152, 600),
})
THINKING_BUDGET_PROTOCOL = "local-nvfp4-xhigh-thinking6000-completion7000-v1"


def profile_for(name="medium4096"):
    if not isinstance(name, str) or name not in PROFILES:
        raise ValueError(f"Choose an explicit pilot profile: {', '.join(PROFILES)}")
    return PROFILES[name]


def profile_limits(profile):
    return dict(macro_requests=24,
                completion_tokens_per_request=profile.completion_tokens_per_request,
                total_completion_tokens=profile.total_completion_tokens)


def profile_sampling(profile):
    return {**SAMPLING, "reasoning_effort": profile.reasoning_effort}


def profile_request_extras(profile):
    """An opt-in wire extension, never a mutation of PearTeacher or OPD config."""
    return {"thinking_token_budget": 6000} if profile.name == "xhigh_budget6000" else {}


def request_protocol(teacher, profile):
    return dict(
        version=THINKING_BUDGET_PROTOCOL,
        configured_request_parameters=dict(n=1, **teacher.parameters),
        request_extras=profile_request_extras(profile),
        effective_request_parameters=dict(n=1, **teacher.parameters,
                                          **profile_request_extras(profile)),
        completion_budget_policy="require_full_configured_request_before_http",
        nominal_nonthinking_token_allowance=1000,
        allowance_caveat=("7000 minus 6000; forced reasoning-boundary tokens and parser "
                          "accounting can reduce final-answer room; "
                          "valid output is not guaranteed"),
        action_parsing_version=PEAR_ACTION_PARSING_VERSION,
    )


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def validate_config(config, profile_name="medium4096"):
    profile = profile_for(profile_name)
    expected = dict(
        environment="pear_libero", suite="libero_object", task_id=1, max_steps=280,
        teacher_url="http://127.0.0.1:8000/v1", teacher_model=MODEL_ALIAS,
        teacher_samples=2, teacher_max_tokens=profile.completion_tokens_per_request,
        teacher_context_limit=10240,
        teacher_context_mode="one_transition", teacher_history_turns=0,
        teacher_control_contract=True, robot_action_contract="upstream",
        vlm_history_mode="one_transition",
    )
    if any(type(getattr(config, k)) is not type(v) or getattr(config, k) != v
           for k, v in expected.items()):
        raise ValueError("Local pilot requires the pinned corrected NVFP4 TRAIN0 protocol")
    if (configured_parameters(config, require_explicit=True)
            != sampling_parameters(max_tokens=profile.completion_tokens_per_request,
                                   **profile_sampling(profile))
            or Path(config.teacher_tokenizer_snapshot).name != REVISION
            or 0 not in config.train_trials or 0 in config.validation_trials
            or 0 in config.test_trials):
        raise ValueError("Local pilot sampling/revision/training split differs")


def validate_server_manifest(path, expected_sha256):
    if (not isinstance(expected_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None
            or digest(path) != expected_sha256):
        raise ValueError("Local server manifest differs from the explicitly supplied SHA256")
    server = json.loads(Path(path).read_text())
    settings = server.get("settings", {})
    if server.get("kind") != "teacher_server_launch_configuration":
        raise ValueError("Expected an explicit local server launch configuration")
    for key, expected in SERVER_PROFILE.items():
        actual = settings.get(key)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"Local server differs from the pinned fast NVFP4 profile: {key}")
    if settings.get("kv_cache_memory_bytes") is not None:
        raise ValueError("Local server profile does not permit a separate KV allocation override")
    if any(server.get("installed_package_versions", {}).get(k) != v
           for k, v in RUNTIME_VERSIONS.items()):
        raise ValueError("Local server runtime package versions differ")
    patches = server.get("runtime_patches")
    if (not isinstance(patches, list) or len(patches) != 1
            or patches[0].get("patch_id") != "ssr-opd-vllm-0.28.0-marlin-memory-v1"
            or patches[0].get("vllm_version") != "0.28.0"
            or patches[0].get("status") != "patched"
            or patches[0].get("after_sha256") != MARLIN_PATCH_SHA
            or patches[0].get("current_sha256") != MARLIN_PATCH_SHA):
        raise ValueError("Local server does not bind the reviewed Marlin runtime patch")
    if any(server.get("environment", {}).get(k) != v for k, v in {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }.items()):
        raise ValueError("Local server offline/sampler runtime settings differ")
    return server


def assert_payload(teacher, observation, payload, maximum, profile_name="medium4096"):
    profile = profile_for(profile_name)
    expected = teacher.build_payload(observation, 1)
    expected["max_tokens"] = maximum
    expected.update(profile_request_extras(profile))
    if not 1 <= maximum <= profile.completion_tokens_per_request or payload != expected:
        raise ValueError("Reference request differs from the configured PEAR control payload")
    if profile_request_extras(profile) and maximum != profile.completion_tokens_per_request:
        raise ValueError("Thinking-budget profile requires its full completion allowance")
    contexts = [observation.context]
    if observation.context["previous_transition"] is not None:
        contexts.insert(0, observation.context["previous_transition"]["before"])
    users = [message for message in payload["messages"] if message["role"] == "user"]
    if len(users) != len(contexts):
        raise ValueError("Actual request has inconsistent previous/current observations")
    commands = []
    for message, context in zip(users, contexts, strict=True):
        command = context["gripper_command"]
        text = message["content"][0]["text"]
        suffix = UPSTREAM_OBSERVATION_PREFIX + json.dumps(
            {"gripper_command": command}, allow_nan=False,
        )
        if UPSTREAM_CONTROL_CONTRACT_TEXT not in text or not text.endswith(suffix):
            raise ValueError("Actual request lacks the corrected measured gripper command")
        commands.append(command)
    return dict(configured_payload_sha256=canonical_sha(expected),
                actual_payload_sha256=canonical_sha(payload), exact_configured_payload=True,
                gripper_commands_previous_then_current=commands,
                output_cap_override=maximum != teacher.parameters["max_tokens"])


def reference_module(profile_name="medium4096"):
    """Isolated module constants; no changes to the BF16 runner or its import state."""
    path = Path(__file__).with_name("diagnose_pear_reference.py")
    if digest(path) != REFERENCE_SHA:
        raise ValueError("Reference evaluator differs from the corrected fa15a42 source")
    spec = importlib.util.spec_from_file_location("_local_nvfp4_reference", path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    profile = profile_for(profile_name)
    reference.LIMITS = profile_limits(profile)
    build, request = reference.build_request, reference.request_actions

    def checked_build(teacher, observation, mode, committed, maximum):
        if mode != "one_transition":
            raise ValueError("Local pilot only permits one-transition context")
        if profile_request_extras(profile) and maximum < profile.completion_tokens_per_request:
            raise reference.DiagnosticLimit("completion_token_budget_cannot_fund_full_request")
        payload = build(teacher, observation, mode, committed, maximum)
        payload.update(profile_request_extras(profile))
        teacher._pilot_audit = assert_payload(
            teacher, observation, payload, maximum, profile_name)
        return payload

    def checked_request(teacher, payload, directory):
        if canonical_sha(payload) != teacher._pilot_audit["actual_payload_sha256"]:
            raise ValueError("Actual HTTP payload changed after configuration parity check")
        teacher._pilot_turn_dir = directory
        write_json(directory / "request-parity.json", teacher._pilot_audit)
        if profile_request_extras(profile):
            protocol = request_protocol(teacher, profile)
            if {k: payload[k] for k in protocol["effective_request_parameters"]} != protocol[
                    "effective_request_parameters"]:
                raise ValueError("Effective request parameters differ from the archived profile")
            write_json(directory / "request-protocol.json", protocol)
        return request(teacher, payload, directory)

    reference.build_request, reference.request_actions = checked_build, checked_request
    return reference


def install_wire_audit(teacher):
    def before_post(request):
        if request.method != "POST":
            return
        directory = teacher._pilot_turn_dir
        body = json.loads(request.content)
        if (not request.url.path.endswith("/chat/completions")
                or canonical_sha(body) != teacher._pilot_audit["actual_payload_sha256"]
                or body.get("n") != 1 or (directory / "request-body.json").exists()):
            raise ValueError("Unexpected, changed or repeated teacher inference POST")
        (directory / "request-body.json").write_bytes(request.content)
        teacher._pilot_http_posts += 1

    def after_response(response):
        if response.request.method != "POST":
            return
        response.read()
        directory = teacher._pilot_turn_dir
        (directory / "response-wire.bin").write_bytes(response.content)
        write_json(directory / "wire-binding.json", dict(
            request_sha256=digest(directory / "request-body.json"),
            response_sha256=digest(directory / "response-wire.bin"),
            status_code=response.status_code, model=teacher.model, samples=1,
        ))

    teacher._pilot_http_posts = 0
    teacher.client.event_hooks["request"].append(before_post)
    teacher.client.event_hooks["response"].append(after_response)


def source_hashes(reference, pear_root):
    import ssr_opd.config as config_module
    import ssr_opd.teacher_control_contract as control_module

    return {**reference.source_hashes(pear_root), "local_nvfp4_pilot": digest(__file__),
            "config.py": digest(config_module.__file__),
            "teacher_control_contract.py": digest(control_module.__file__)}


def setup(args):
    profile = profile_for(getattr(args, "profile", "medium4096"))
    config = Config.load(args.config)
    validate_config(config, profile.name)
    validate_server_manifest(args.server_manifest, args.server_manifest_sha256)
    reference = reference_module(profile.name)
    hashes = source_hashes(reference, config.pear_root)
    if any(hashes["upstream/" + k] != v for k, v in reference.UPSTREAM_SHA.items()):
        raise ValueError("Local pilot upstream prompt/environment/controller sources differ")
    counter = LocalPromptBudget(config.teacher_tokenizer_snapshot, 10240, image_limit=4,
                                python_executable=config.teacher_tokenizer_python)
    if counter.manifest["model_id"] != MODEL_ID or counter.manifest["revision"] != REVISION:
        raise ValueError("Offline counter does not bind the local NVFP4 model/revision")
    teacher = PearTeacher(
        config.teacher_url, config.teacher_model, config.pear_root, samples=2,
        max_tokens=profile.completion_tokens_per_request, temperature=config.teacher_temperature,
        reasoning_effort=profile.reasoning_effort, **sampling_kwargs(config),
        context_mode="one_transition",
        prompt_budget=counter, action_contract="upstream", student_history_mode="one_transition",
        control_contract=True, timeout=600,
    )
    install_wire_audit(teacher)
    binding = dict(
        config_sha256=digest(args.config), server_manifest_sha256=args.server_manifest_sha256,
        server_profile=copy.deepcopy(SERVER_PROFILE), profile=asdict(profile),
        source_sha256=hashes, reference_fix_commit=REFERENCE_FIX_COMMIT,
        model_id=MODEL_ID, revision=REVISION, precision="official mixed NVFP4/FP8/BF16",
        sampling=profile_sampling(profile), limits=profile_limits(profile),
        context_limit=10240, image_limit=4,
        serving_weight_attestation=(
            "pinned launch configuration and model metadata, not weight hashes"),
    )
    if profile_request_extras(profile):
        binding["request_protocol"] = request_protocol(teacher, profile)
    return config, reference, teacher, binding


def finish(output, report, reference, config, args, binding):
    report["source_unchanged"] = source_hashes(reference, config.pear_root) == binding[
        "source_sha256"]
    report["inputs_unchanged"] = (digest(args.config) == binding["config_sha256"]
                                  and digest(args.server_manifest)
                                  == binding["server_manifest_sha256"])
    report["artifacts"] = {str(p.relative_to(output)): digest(p)
                           for p in sorted(output.rglob("*"))
                           if p.is_file() and p != output / "summary.json"}
    write_json(output / "summary.json", report)
    return report


def dry_validate(args):
    from ssr_opd.pear_demonstrations import load_pear_demonstrations

    config, reference, teacher, binding = setup(args)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(kind=KIND, mode="offline_dry_validation", binding=binding,
                  teacher_http_posts=0, native_actions=0, loaded_model_weights=False,
                  training_updates=0, collected_student_labels=0,
                  qualification_evidence=False, long_run_authorized=False, rows=[])
    try:
        dataset = load_pear_demonstrations(args.reference_root)
        report["observation_source"] = dataset.provenance
        for index in (0, 4, 7):
            observation = dataset.records[index].observation
            payload = reference.build_request(
                teacher, observation, "one_transition", [],
                binding["profile"]["completion_tokens_per_request"],
            )
            counted = teacher.prompt_budget.validate(payload)
            write_json(output / f"request-{index}.json", audit_request(payload, output))
            report["rows"].append(dict(index=index, uid=dataset.records[index].uid,
                                       parity=teacher._pilot_audit, budget=counted))
    finally:
        teacher.close()
    return finish(output, report, reference, config, args, binding)


def run(args):
    profile = profile_for(getattr(args, "profile", "medium4096"))
    if (type(args.wall_seconds) not in (int, float) or not math.isfinite(args.wall_seconds)
            or not 0 < args.wall_seconds <= profile.wall_seconds_maximum
            or not math.isfinite(args.hard_deadline_unix)):
        raise ValueError("Local pilot requires a finite deadline within its explicit profile cap")
    allowance = min(args.wall_seconds, args.hard_deadline_unix - time.time())
    if allowance <= 0:
        raise ValueError("Local pilot deadline has expired")
    deadline = time.monotonic() + allowance
    config, reference, teacher, binding = setup(args)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "setup.json", dict(config=asdict(config), binding=binding,
        server=json.loads(Path(args.server_manifest).read_text()),
        requested_wall_seconds=args.wall_seconds, effective_wall_seconds=allowance,
        hard_deadline_unix=args.hard_deadline_unix))
    if "request_protocol" in binding:
        write_json(output / "pilot-request-protocol.json", binding["request_protocol"])
    report = dict(kind=KIND, mode="actual_local_teacher_pilot", binding=binding, episodes=[],
                  training_updates=0, collected_student_labels=0, pilot_success=False,
                  qualification_evidence=False, student_labels_authorized=False,
                  handoff_authorized=False, long_run_authorized=False, cleanup_errors=[])
    env = None
    try:
        teacher.client.timeout = min(60, reference.remaining(deadline))
        teacher.healthcheck()
        if teacher.manifest.get("max_model_len") != 10240:
            raise ValueError("Live local model context differs from its pinned launch")
        write_json(output / "teacher-model.json", teacher.manifest)
        write_json(output / "teacher-protocol.json", teacher.request_manifest)
        env = PearLibero(
            config.pear_root, config.simulator_python, suite="libero_object", task_id=1,
            teacher_context_mode="one_transition", action_contract="upstream",
            timeout=min(180, reference.remaining(deadline)),
            record_dir=str(output / "one_transition/videos"))
        report["episodes"].append(reference.evaluate_episode(
            env, teacher, "one_transition", 0, output, deadline))
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
    finally:
        for name, resource in (("environment", env), ("teacher", teacher)):
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    report["cleanup_errors"].append(dict(resource=name, message=str(exc)))
    report["teacher_http_posts"] = teacher._pilot_http_posts
    finish(output, report, reference, config, args, binding)
    episode = report["episodes"][0] if report["episodes"] else {}
    report["pilot_success"] = bool(
        episode.get("success") is True and episode.get("completed") is True
        and episode.get("aborted") is False and episode.get("truncated") is False
        and episode.get("execution_uncertain") is False and not report.get("error")
        and not report["cleanup_errors"] and report["source_unchanged"]
        and report["inputs_unchanged"])
    write_json(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dry-validate", "run"))
    parser.add_argument("--profile", choices=tuple(PROFILES), default="medium4096")
    for name in ("config", "server-manifest", "server-manifest-sha256", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--reference-root")
    parser.add_argument("--wall-seconds", type=float, default=600)
    parser.add_argument("--hard-deadline-unix", type=float)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    profile = profile_for(args.profile)
    if args.mode == "dry-validate":
        if not args.reference_root:
            parser.error("dry-validate requires --reference-root")
        report = dry_validate(args)
    else:
        if (args.hard_deadline_unix is None or not math.isfinite(args.hard_deadline_unix)
                or not math.isfinite(args.wall_seconds)
                or not 0 < args.wall_seconds <= profile.wall_seconds_maximum):
            parser.error("run requires a finite hard deadline within the selected profile wall cap")
        allowance = min(args.wall_seconds, args.hard_deadline_unix - time.time())
        if allowance <= 0:
            parser.error("hard deadline expired")
        if not args.worker:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                        *sys.argv[1:], "--worker"], start_new_session=True)
            try:
                raise SystemExit(process.wait(timeout=allowance))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                if Path(args.output).is_dir():
                    write_json(Path(args.output) / "watchdog-timeout.json", dict(
                        kind=KIND, profile=asdict(profile),
                        completed=False, process_group_killed=True,
                        pilot_success=False, qualification_evidence=False))
                raise SystemExit(2)
        report = run(args)
    print(json.dumps(dict(output=args.output, mode=args.mode,
                         pilot_success=report.get("pilot_success", False))))
    return 0 if args.mode == "dry-validate" or report["pilot_success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
