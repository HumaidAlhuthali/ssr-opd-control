"""Bounded actual-PEAR competence checks; no student, labels, or optimizer.

Full-history reference and restricted one-transition qualification are separate
episodes. Both use original upstream prompts, images and raw macro execution.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import httpx
from diagnose_teacher_control import (
    REMINDER,
    audit_observation,
    audit_request,
    digest,
    request_actions,
    write_json,
)

from ssr_opd.pear import (
    PEAR_ACTION_PARSING_VERSION,
    PearLibero,
    PearTeacher,
    decode_macro_action,
    extract_choice_action_text,
)
from ssr_opd.teacher_prompt_budget import BF16_REVISION, LocalPromptBudget
from ssr_opd.transition_history import (
    observation_binding,
    transition_messages,
    user_message,
    validate_transition_context,
)

MODEL_ID = "mit-han-lab/Qwen3.8-27B-PEAR"
SOURCE_COMMIT = "31fd1cf2052c6fc989579ee77c8046d47fc0a5eb"
SAMPLING = dict(
    temperature=1.0,
    top_p=0.95,
    top_k=-1,
    repetition_penalty=1.0,
    reasoning_effort="xhigh",
    enable_thinking=True,
    preserve_thinking=True,
)
LIMITS = dict(macro_requests=24, completion_tokens_per_request=8192, total_completion_tokens=32768)
UPSTREAM_SHA = {
    "pear/envs/system_prompt.md":
        "de3e97a8829d4027c8f8e362b66292ee9c5183e5a1bcedc71f3bd713f1fbb1e3",
    "pear/envs/libero/environment_prompt.md":
        "cdb6a6c8e13fee0db1e4126ab5d7ff4a7f07178dad5f10212a79d63ae4aef52c",
    "pear/envs/libero/env.py": "42fb2877237521c98e70eafa1f284c6de17e3ec4ea3316c5c486bba7ac6c4310",
    "pear/envs/libero/controller.py":
        "afe823584c456c903a81ec934dfbc7f778ce4069804ee26ea2648cd7cf24011a",
}


class DiagnosticLimit(RuntimeError):
    """Resource exhaustion is an incomplete diagnostic, never a native failure."""


def sha_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def validate_setup(review, server):
    reference = review["teacher_reference_proposal"]
    task = reference["first_task"]
    sampling = reference["sampling"]
    sampling_valid = (
        isinstance(sampling, dict)
        and sampling.keys() == SAMPLING.keys()
        and sampling["reasoning_effort"] in ("xhigh", "medium")
        and all(
            type(value) is type(SAMPLING[key])
            and (key == "reasoning_effort" or value == SAMPLING[key])
            for key, value in sampling.items()
        )
    )
    if (
        reference["model_id"] != MODEL_ID
        or reference["revision"] != BF16_REVISION
        or reference["pear_source_commit"] != SOURCE_COMMIT
        or not sampling_valid
        or reference["reference_episode_resource_caps"] != LIMITS
        or task["suite"] != "libero_object"
        or type(task["task_id"]) is not int
        or task["task_id"] != 1
        or task["training_start_ids"] != [0, 1, 2]
        or type(task["native_horizon"]) is not int
        or task["native_horizon"] != 280
    ):
        raise ValueError("Reference review differs from the approved bounded PEAR setup")
    if (
        server.get("model_id") != MODEL_ID
        or server.get("revision") != BF16_REVISION
        or server.get("precision", "").lower() not in ("bf16", "bfloat16")
        or type(server.get("max_model_len")) is not int
        or server["max_model_len"] != 65536
        or type(server.get("max_images_per_prompt")) is not int
        or server["max_images_per_prompt"] != 64
        or server.get("vllm_version") != "0.28.0"
        or server.get("transformers_version") != "5.10.4"
    ):
        raise ValueError("Serving manifest differs from pinned BF16 reference requirements")
    return reference


def remaining(deadline):
    value = deadline - time.monotonic()
    if value <= 0:
        raise DiagnosticLimit("wall_time_limit")
    return value


def system_message(teacher, observation):
    return teacher.template.replace(
        "{environment}",
        "## ENVIRONMENT\n\n" + teacher.environment + "\n\n",
    ).replace("{instruction}", observation.context["instruction"])


def build_request(teacher, observation, mode, committed, maximum):
    if mode == "one_transition" and getattr(teacher, "control_contract", False):
        # The reference's historical reconstruction predates opt-in control
        # observations. Use the real request path so a configured clarification
        # cannot disappear between offline validation and the actual HTTP POST.
        payload = teacher.build_payload(observation, 1)
        payload["max_tokens"] = maximum
        return payload
    system = system_message(teacher, observation)
    suffix = "\n\n" + REMINDER
    if mode == "full_history":
        messages = [
            {"role": "system", "content": system},
            *copy.deepcopy(committed),
            user_message(observation.context, suffix),
        ]
    elif mode == "one_transition":
        messages = transition_messages(
            observation.context, system, suffix, allow_unbounded_actions=True
        )
    else:
        raise ValueError("Unknown reference context mode")
    return dict(
        model=teacher.model, n=1, **{**teacher.parameters, "max_tokens": maximum}, messages=messages
    )


def verified_completion_tokens(body, expected_prompt_tokens, maximum):
    usage = body.get("usage") if isinstance(body, dict) else None
    if (
        not isinstance(usage, dict)
        or type(usage.get("completion_tokens")) is not int
        or not 0 < usage["completion_tokens"] <= maximum
        or type(usage.get("prompt_tokens")) is not int
        or usage["prompt_tokens"] != expected_prompt_tokens
    ):
        raise ValueError("Server token usage differs from the exact counted request")
    return usage["completion_tokens"]


def verified_exhausted_response_tokens(turn_dir, expected_prompt_tokens, maximum):
    """Classify an archived length response without accepting an executable action."""
    metadata = json.loads((turn_dir / "response-metadata.json").read_text())
    body = json.loads((turn_dir / "response.txt").read_text())
    choices = body.get("choices") if isinstance(body, dict) else None
    if (
        not isinstance(metadata, dict)
        or type(metadata.get("status_code")) is not int
        or not 200 <= metadata["status_code"] < 300
        or not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
        or choices[0].get("finish_reason") != "length"
        or not isinstance(choices[0].get("message"), dict)
        or choices[0]["message"].get("role") != "assistant"
        or not isinstance(choices[0]["message"].get("content"), (str, type(None)))
    ):
        return None
    return verified_completion_tokens(body, expected_prompt_tokens, maximum)


def evaluate_episode(env, teacher, mode, trial, output, deadline):
    directory = output / mode / f"trial-{trial}"
    directory.mkdir(parents=True)
    result = dict(
        trial_id=trial,
        context_mode=mode,
        success=False,
        completed=False,
        aborted=False,
        truncated=False,
        teacher_requests=0,
        executed_actions=0,
        completion_tokens=0,
        native_steps=0,
        native_step_limit=280,
        execution_uncertain=False,
        training_updates=0,
    )
    committed = []
    try:
        env.timeout = min(180, remaining(deadline))
        observation = env.reset(trial)
        if (
            observation.context["native_steps"] != 0
            or observation.context["native_step_limit"] != 280
            or observation.context["instruction"]
            != "pick up the cream cheese and place it in the basket"
        ):
            raise ValueError("Reference reset is not the declared native task/start horizon")
        validate_transition_context(observation.context, allow_unbounded_actions=True)
        for turn in range(LIMITS["macro_requests"]):
            remaining(deadline)
            maximum = min(
                LIMITS["completion_tokens_per_request"],
                LIMITS["total_completion_tokens"] - result["completion_tokens"],
            )
            if maximum < 1:
                raise DiagnosticLimit("completion_token_limit")
            turn_dir = directory / f"turn-{turn:03d}"
            turn_dir.mkdir()
            write_json(turn_dir / "observation-before.json", audit_observation(observation, output))
            payload = build_request(teacher, observation, mode, committed, maximum)
            write_json(turn_dir / "request.json", audit_request(payload, output))
            try:
                counted = teacher.prompt_budget.validate(payload)
            except ValueError as exc:
                if "plus output exceeds" in str(exc):
                    raise DiagnosticLimit("context_token_limit") from exc
                raise
            write_json(turn_dir / "token-budget.json", counted)
            teacher.client.timeout = httpx.Timeout(min(600, remaining(deadline)))
            result["teacher_requests"] += 1
            try:
                _, body = request_actions(teacher, payload, turn_dir)
            except ValueError as exc:
                tokens = verified_exhausted_response_tokens(
                    turn_dir, counted["prompt_tokens"], maximum,
                )
                if tokens is not None:
                    result["completion_tokens"] += tokens
                    raise DiagnosticLimit("completion_token_limit") from exc
                raise
            remaining(deadline)
            tokens = verified_completion_tokens(body, counted["prompt_tokens"], maximum)
            result["completion_tokens"] += tokens
            message = body["choices"][0]["message"]
            action_text, action_source = extract_choice_action_text(body["choices"][0])
            raw = decode_macro_action(action_text)
            reasoning = message.get("reasoning")
            if reasoning is None:
                reasoning = message.get("reasoning_content") or ""
            if not isinstance(reasoning, str):
                raise ValueError("Returned teacher reasoning is not text")
            assistant = dict(role="assistant", content=message["content"], reasoning=reasoning)
            action_record = dict(
                requested_macro=raw,
                action_executed=False,
                execution_status="pending",
                action_contract="upstream",
                action_parsing=dict(version=PEAR_ACTION_PARSING_VERSION, source=action_source),
            )
            write_json(turn_dir / "action.json", action_record)
            env.timeout = min(180, remaining(deadline))
            result["execution_uncertain"] = True
            after, done, success = env.step_macro_with_actor(raw, actor="teacher")
            prior = validate_transition_context(after.context, allow_unbounded_actions=True)
            if (
                prior["executed_action"] != raw
                or prior["actor"] != "teacher"
                or observation_binding(prior["before"]) != observation_binding(observation.context)
                or after.context["native_step_limit"] != 280
                or not observation.context["native_steps"] < after.context["native_steps"] <= 280
                or (success and not done)
                or (done and not success and after.context["native_steps"] != 280)
            ):
                raise ValueError("Native execution did not confirm the exact teacher command")
            # Only confirmed executed actions and their actual answers enter history.
            committed.extend([copy.deepcopy(payload["messages"][-1]), assistant])
            result.update(execution_uncertain=False, native_steps=after.context["native_steps"])
            result["executed_actions"] += 1
            action_record.update(
                action_executed=True, execution_status="confirmed", executed_macro=raw
            )
            write_json(turn_dir / "action.json", action_record)
            write_json(turn_dir / "observation-after.json", audit_observation(after, output))
            write_json(directory / "progress.json", result)
            observation = after
            if done:
                result.update(
                    success=bool(success),
                    completed=True,
                    termination_reason="native_success" if success else "native_horizon",
                )
                break
        else:
            raise DiagnosticLimit("macro_request_limit")
    except DiagnosticLimit as exc:
        result.update(truncated=True, termination_reason=str(exc))
    except Exception as exc:
        result.update(
            aborted=True,
            error_type=type(exc).__name__,
            error=str(exc),
            termination_reason="diagnostic_error",
        )
    write_json(directory / "result.json", result)
    return result


def source_hashes(pear_root):
    import ssr_opd.pear as pear_module

    package = Path(pear_module.__file__).parent
    paths = {
        name: package / name
        for name in (
            "pear.py",
            "robot_sim.py",
            "sim_worker.py",
            "execution_history.py",
            "transition_history.py",
            "teacher_prompt_budget.py",
            "teacher_protocol.py",
        )
    }
    paths.update(
        reference_runner=Path(__file__),
        request_archive=Path(__file__).with_name("diagnose_teacher_control.py"),
    )
    paths.update(
        {
            "upstream/" + name: Path(pear_root) / name
            for name in (
                "pear/envs/system_prompt.md",
                "pear/envs/libero/environment_prompt.md",
                "pear/envs/libero/env.py",
                "pear/envs/libero/controller.py",
            )
        }
    )
    return {key: digest(path) for key, path in paths.items()}


def passed(episodes):
    return (
        len(episodes) == 3
        and [r["trial_id"] for r in episodes] == [0, 1, 2]
        and all(
            r["success"]
            and r["completed"]
            and not r["aborted"]
            and not r["truncated"]
            and not r["execution_uncertain"]
            for r in episodes
        )
    )


def verify_reference(path, binding):
    path = Path(path)
    report = json.loads(path.read_text())
    if (
        report.get("binding") != binding
        or report.get("source_unchanged") is not True
        or not passed(report.get("episodes", {}).get("full_history", []))
        or report.get("kind") != "bounded-actual-pear-reference-v1"
    ):
        raise ValueError("One-transition check requires the successful exact reference protocol")
    artifacts = report.get("artifacts")
    if not artifacts or any(
        digest(path.parent / name) != expected for name, expected in artifacts.items()
    ):
        raise ValueError("Reference evidence is absent or changed")
    return digest(path)


def run(args):
    review = json.loads(Path(args.review).read_text())
    server = json.loads(Path(args.server_manifest).read_text())
    reference = validate_setup(review, server)
    sampling = copy.deepcopy(reference["sampling"])
    if (
        type(args.wall_seconds) not in (int, float)
        or not math.isfinite(args.wall_seconds)
        or not 0 < args.wall_seconds <= 1800
    ):
        raise ValueError("Reference wall time must be positive and at most 1800 seconds")
    hashes = source_hashes(args.pear_root)
    if any(hashes["upstream/" + name] != expected for name, expected in UPSTREAM_SHA.items()):
        raise ValueError(
            "Upstream prompt/environment/controller differ from the pinned PEAR source"
        )
    binding = dict(
        review_sha256=digest(args.review),
        server_manifest_sha256=digest(args.server_manifest),
        source_hashes=hashes,
        model_id=MODEL_ID,
        revision=BF16_REVISION,
        sampling=sampling,
        limits=LIMITS,
        action_contract="upstream",
        suite="libero_object",
        task_id=1,
        trials=[0, 1, 2],
    )
    reference_sha = None
    if args.context_mode == "one_transition":
        if not args.reference_report:
            raise ValueError("One-transition check requires --reference-report")
        reference_sha = verify_reference(args.reference_report, binding)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        kind="bounded-actual-pear-reference-v1",
        binding=binding,
        reference_report_sha256=reference_sha,
        episodes={},
        training_updates=0,
        teacher_only=True,
        full_history_passed=False,
        one_transition_passed=False,
        student_labels_authorized=False,
        wall_seconds=args.wall_seconds,
    )
    write_json(output / "setup.json", dict(review=review, server=server, binding=binding))
    deadline = time.monotonic() + args.wall_seconds
    modes = (
        ["full_history", "one_transition"] if args.context_mode == "both" else [args.context_mode]
    )
    try:
        for mode in modes:
            remaining(deadline)
            counter = LocalPromptBudget(
                args.tokenizer_snapshot,
                65536,
                image_limit=64 if mode == "full_history" else 4,
                python_executable=args.tokenizer_python,
            )
            if counter.manifest["model_id"] != MODEL_ID:
                raise ValueError("Reference token counter must use BF16 checkpoint assets")
            teacher = PearTeacher(
                args.teacher_url,
                args.teacher_model,
                args.pear_root,
                samples=2,
                max_tokens=8192,
                **sampling,
                context_mode="one_transition",
                prompt_budget=counter,
                action_contract="upstream",
                student_history_mode="one_transition",
                timeout=min(600, remaining(deadline)),
            )
            env = None
            try:
                teacher.healthcheck()
                write_json(output / (mode + "-model.json"), teacher.manifest)
                protocol = copy.deepcopy(teacher.request_manifest)
                if mode == "full_history":
                    protocol.update(
                        context_mode="full_history",
                        history_schema="pear-complete-confirmed-conversation-v1",
                        prior_assistant_semantics="actual_returned_answer_and_reasoning",
                        student_conditioning="teacher_only_reference_no_student",
                    )
                write_json(output / (mode + "-protocol.json"), protocol)
                remaining(deadline)
                env = PearLibero(
                    args.pear_root,
                    args.simulator_python,
                    suite="libero_object",
                    task_id=1,
                    teacher_context_mode="one_transition",
                    action_contract="upstream",
                    timeout=min(180, remaining(deadline)),
                    record_dir=str(output / mode / "videos") if args.record_video else None,
                )
                episodes = report["episodes"][mode] = []
                for trial in (0, 1, 2):
                    episodes.append(evaluate_episode(env, teacher, mode, trial, output, deadline))
                    write_json(output / "summary.json", report)
                    if not passed(episodes) and not episodes[-1]["success"]:
                        break
                report[mode + "_passed"] = passed(episodes)
                if not report[mode + "_passed"]:
                    break
            finally:
                try:
                    if env is not None:
                        env.close()
                finally:
                    teacher.close()
    except Exception as exc:
        report["run_error"] = dict(type=type(exc).__name__, message=str(exc))
    report["source_unchanged"] = source_hashes(args.pear_root) == hashes
    report["artifacts"] = {
        str(p.relative_to(output)): digest(p)
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "summary.json"
    }
    write_json(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", default="configs/pear_repair_review.json")
    for name in (
        "output",
        "teacher-url",
        "teacher-model",
        "tokenizer-snapshot",
        "tokenizer-python",
        "pear-root",
        "simulator-python",
        "server-manifest",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument(
        "--context-mode", choices=("both", "full_history", "one_transition"), default="both"
    )
    parser.add_argument("--reference-report")
    parser.add_argument("--wall-seconds", type=float, default=1800)
    parser.add_argument("--record-video", action="store_true")
    args = parser.parse_args()
    report = run(args)
    print(json.dumps(report, indent=2))
    required = (
        "full_history_passed" if args.context_mode == "full_history" else "one_transition_passed"
    )
    return 0 if report[required] and report["source_unchanged"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
