"""Bounded, evaluation-only PEAR control diagnostics; no training or scripted solver.

Control requests draw exactly one action; distributional label/probe callers keep
their configured sample count. ``current`` reproduces PearTeacher's request fields.
``current-history``
adds only actual executed history to those same fields. ``explicit`` pins
upstream sampling defaults and a chosen reasoning effort. ``text-history`` adds
only an actual-execution ledger to that explicit case. Historical camera images
and reasoning are omitted: this is NOT upstream's full conversation protocol,
but it fits a server limited to two images. HTTP/context/truncation failures are
recorded and terminate that episode; no retry or silent context trimming occurs.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ssr_opd.config import Config
from ssr_opd.execution_history import execute_action
from ssr_opd.pear import (
    ARM,
    PEAR_ACTION_PARSING_VERSION,
    SCALE,
    PearLibero,
    PearTeacher,
    decode_action,
    encode_action,
    extract_choice_action_text,
)
from ssr_opd.teacher_control_contract import add_control_observations, control_contract_suffix
from ssr_opd.teacher_protocol import configured_parameters, context_kwargs, sampling_kwargs

REMINDER = (
    "The current camera frames follow. End your response with one json block "
    "containing the next action."
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Settings:
    variant: str = "current"
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    reasoning_effort: str | None = None
    samples: int | None = None
    max_tokens: int | None = None
    history_turns: int = 4

    def request_parameters(self, config, *, purpose="label"):
        if (getattr(config, "teacher_context_mode", "legacy") == "one_transition"
                and self.variant != "current"):
            raise ValueError("One-transition context requires the configured current protocol")
        if purpose not in ("label", "action"):
            raise ValueError("Teacher request purpose must be label or action")
        if purpose == "action" and self.samples is not None and (
            type(self.samples) is not int or self.samples != 1
        ):
            raise ValueError("Teacher action requests require samples=1; alternatives are unused")
        if self.variant not in ("current", "current-history", "explicit", "text-history"):
            raise ValueError("Unknown teacher diagnostic variant")
        if not 1 <= self.history_turns <= 8:
            raise ValueError("history_turns must be in [1, 8]")
        overrides = (
            self.temperature, self.top_p, self.top_k, self.repetition_penalty,
            self.reasoning_effort, self.samples if purpose == "label" else None, self.max_tokens,
        )
        if self.variant in ("current", "current-history"):
            if any(value is not None for value in overrides):
                raise ValueError(
                    "current variants must preserve original config and server defaults"
                )
            parameters = dict(
                n=1 if purpose == "action" else config.teacher_samples,
                **configured_parameters(config),
            )
            return parameters
        result = dict(
            n=1 if purpose == "action" else (
                self.samples if self.samples is not None else config.teacher_samples
            ),
            temperature=self.temperature if self.temperature is not None else 1.0,
            max_tokens=self.max_tokens if self.max_tokens is not None
            else config.teacher_max_tokens,
            top_p=self.top_p if self.top_p is not None else 0.95,
            top_k=self.top_k if self.top_k is not None else -1,
            repetition_penalty=self.repetition_penalty if self.repetition_penalty is not None
            else 1.0,
            chat_template_kwargs={
                "enable_thinking": True, "preserve_thinking": True,
                "reasoning_effort": self.reasoning_effort or "xhigh",
            },
        )
        if (
            not 1 <= result["n"] <= 8 or result["max_tokens"] < 1
            or not 0 < result["temperature"] <= 2
            or not 0 < result["top_p"] <= 1
            or (result["top_k"] != -1 and result["top_k"] < 1)
            or not math.isfinite(result["repetition_penalty"])
            or result["repetition_penalty"] <= 0
            or result["chat_template_kwargs"]["reasoning_effort"]
            not in ("low", "medium", "high", "xhigh")
        ):
            raise ValueError("Invalid explicit teacher sampling settings")
        return result


class ExecutionHistory:
    """Only commit records after env.step; proposed/unselected actions never enter."""

    def __init__(self):
        self.records = []

    def record(self, before, executed_action, after, *, actor, done, success):
        if actor not in ("teacher", "student"):
            raise ValueError("History actor must be teacher or student")
        self.records.append(copy.deepcopy(dict(
            actor=actor, state_before=before.context["state"],
            executed_action=executed_action, state_after=after.context["state"],
            native_steps_before=before.context["native_steps"],
            native_steps_after=after.context["native_steps"],
            motion_outcome=after.context.get("motion_outcome"),
            done=bool(done), success=bool(success),
        )))


def make_payload(teacher, observation, settings, parameters, history):
    if getattr(teacher, "context_mode", "legacy") == "one_transition":
        if (settings.variant != "current"
                or parameters != dict(n=parameters["n"], **teacher.parameters)):
            raise ValueError(
                "One-transition diagnostic requires the exact configured current protocol"
            )
        return teacher.build_payload(observation, parameters["n"])
    context = observation.context
    system = teacher.template.replace(
        "{environment}", f"## ENVIRONMENT\n\n{teacher.environment}\n\n"
    ).replace("{instruction}", context["instruction"])
    text = (json.dumps(context["state"]) + "\n\n" + REMINDER
            + control_contract_suffix(teacher.control_contract,
                                      action_contract=teacher.action_contract))
    if settings.variant in ("text-history", "current-history") and history.records:
        included = history.records[-settings.history_turns:]
        text += (
            "\n\nActual executed trajectory history (oldest first; historical camera "
            "images and reasoning omitted). These actions have already run; choose "
            "the next action for the current state and camera frames.\n"
            + json.dumps(dict(
                omitted_earlier_turns=len(history.records) - len(included), turns=included,
            ))
        )
    content = [{"type": "text", "text": text}]
    for name, data in zip(("agentview", "wrist"), context["images"], strict=True):
        content.extend([
            {"type": "text", "text": f"[{name}]"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
        ])
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    add_control_observations(messages, context, enabled=teacher.control_contract,
                             action_contract=teacher.action_contract)
    return dict(
        model=teacher.model,
        messages=messages,
        **parameters,
    )


def image_artifact(data, output):
    raw = base64.b64decode(data, validate=True)
    sha = hashlib.sha256(raw).hexdigest()
    relative = Path("images") / f"{sha}.png"
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(raw)
    elif digest(destination) != sha:
        raise ValueError("An image artifact was modified")
    return dict(path=str(relative), sha256=sha)


def audit_observation(observation, output):
    context = copy.deepcopy(observation.context)
    context["images"] = [image_artifact(data, output) for data in context["images"]]
    prior = context.get("previous_transition")
    if prior is not None:
        prior["before"]["images"] = [
            image_artifact(data, output) for data in prior["before"]["images"]
        ]
    return context


def audit_request(payload, output):
    """Store exact text/settings and lossless image files, never authorization headers."""
    result = copy.deepcopy(payload)
    for message in result["messages"]:
        if isinstance(message["content"], list):
            for part in message["content"]:
                if part["type"] == "image_url":
                    data = part["image_url"]["url"].removeprefix("data:image/png;base64,")
                    part["image_url"] = image_artifact(data, output)
    return result


def request_actions(teacher, payload, turn_dir):
    """Keep every response before validating it. No filtering invalid samples."""
    started = time.monotonic()
    response = teacher.client.post("chat/completions", json=payload)
    (turn_dir / "response.txt").write_text(response.text)
    write_json(turn_dir / "response-metadata.json", dict(
        status_code=response.status_code, elapsed_seconds=time.monotonic() - started,
        received_utc=datetime.now(timezone.utc).isoformat(),
    ))
    response.raise_for_status()
    body = response.json()
    choices = body["choices"]
    if len(choices) != payload["n"]:
        raise ValueError("Teacher sample count differs from the request")
    if any(choice.get("finish_reason") != "stop" for choice in choices):
        raise ValueError("Teacher response truncated or did not finish normally")
    parsed = [extract_choice_action_text(choice) for choice in choices]
    actions = np.stack([decode_action(text) for text, _ in parsed])
    write_json(turn_dir / "action-parsing.json", dict(
        version=PEAR_ACTION_PARSING_VERSION, choice_sources=[source for _, source in parsed],
    ))
    return actions, body


def raw_macro_action(normalized):
    values = np.asarray(normalized, dtype=np.float64) * SCALE
    return dict(arm=dict(zip(ARM, map(float, values[:6]))), gripper=dict(width=float(values[6])))


def evaluate_trial(env, teacher, trial, config, settings, parameters, output, max_actions, rng):
    if parameters.get("n") != 1:
        raise ValueError("Teacher control evaluation requires exactly one requested action")
    directory = output / f"trial-{trial}"
    directory.mkdir()
    history = ExecutionHistory()
    result = dict(
        trial_id=trial, success=False, completed=False, aborted=False, truncated=False,
        teacher_requests=0, executed_actions=0, native_steps=0, native_step_limit=None,
        clipped_actions=0, variant=settings.variant, execution_uncertain=False,
    )
    turn_dir = None
    try:
        observation = env.reset(trial)
        write_json(directory / "initial-observation.json", audit_observation(observation, output))
        native_limit = observation.context["native_step_limit"]
        if (
            type(native_limit) is not int or native_limit < 1
            or observation.context["native_steps"] != 0
        ):
            raise ValueError("Simulator did not provide a fresh episode with a native horizon")
        result["native_step_limit"] = native_limit
        for turn in range(max_actions):
            turn_dir = directory / f"turn-{turn:03d}"
            turn_dir.mkdir()
            write_json(turn_dir / "observation-before.json", audit_observation(observation, output))
            payload = make_payload(teacher, observation, settings, parameters, history)
            write_json(turn_dir / "request.json", audit_request(payload, output))
            result["teacher_requests"] += 1
            actions, body = request_actions(teacher, payload, turn_dir)
            selected = 0  # The server sampled one action; never select/filter alternatives.
            action = actions[selected]
            executed = encode_action(action)
            clipped = np.flatnonzero(np.abs(action) > 1).tolist()
            decision = dict(
                selected_choice_position=selected,
                selected_choice_index=body["choices"][selected].get("index"),
                requested_normalized=action.tolist(), requested_macro=raw_macro_action(action),
                executed_macro=executed, clipped_component_indices=clipped,
                gripper_mode="open" if action[-1] > 0 else "close" if action[-1] < 0 else "hold",
                action_executed=None, execution_status="submitted_awaiting_confirmation",
            )
            write_json(turn_dir / "action.json", decision)
            before = observation
            result["execution_uncertain"] = True
            observation, done, success = execute_action(env, action, "teacher")
            result["execution_uncertain"] = False
            decision["action_executed"] = True
            decision["execution_status"] = "confirmed"
            write_json(turn_dir / "action.json", decision)
            write_json(turn_dir / "observation-after.json", audit_observation(observation, output))
            result["executed_actions"] += 1
            result["clipped_actions"] += bool(clipped)
            native = observation.context["native_steps"]
            result["native_steps"] = native
            if (
                type(native) is not int
                or not before.context["native_steps"] < native <= native_limit
                or observation.context["native_step_limit"] != native_limit
                or (success and not done)
            ):
                raise ValueError("Simulator produced inconsistent native-step/success accounting")
            history.record(
                before, executed, observation, actor="teacher", done=done, success=success,
            )
            write_json(directory / "executed-history.json", history.records)
            print(json.dumps(dict(event="teacher_diagnostic_step", trial=trial, turn=turn,
                                  native_steps=native, success=success, done=done)), flush=True)
            if done:
                result.update(success=bool(success), completed=True,
                              termination_reason="success" if success else "native_horizon")
                if not success and native != native_limit:
                    raise ValueError("Unsuccessful episode ended before its native horizon")
                break
        else:
            result.update(truncated=True, termination_reason="diagnostic_action_limit")
    except Exception as exc:
        result.update(aborted=True, completed=False, success=False,
                      error_type=type(exc).__name__, error=str(exc),
                      termination_reason="diagnostic_error")
        if turn_dir is not None:
            write_json(turn_dir / "error.json", dict(type=type(exc).__name__, message=str(exc)))
    write_json(directory / "result.json", result)
    return result


def source_hashes(config):
    root = Path(__file__).resolve().parents[1]
    paths = {
        "diagnostic": Path(__file__), "adapter": root / "src/ssr_opd/pear.py",
        "simulator": root / "src/ssr_opd/robot_sim.py",
        "teacher_actions": root / "src/ssr_opd/teacher_actions.py",
        "execution_history": root / "src/ssr_opd/execution_history.py",
        "control_contract": root / "src/ssr_opd/teacher_control_contract.py",
        "teacher_protocol": root / "src/ssr_opd/teacher_protocol.py",
        "transition_history": root / "src/ssr_opd/transition_history.py",
        "teacher_prompt_budget": root / "src/ssr_opd/teacher_prompt_budget.py",
        "system_prompt": Path(config.pear_root) / "pear/envs/system_prompt.md",
        "environment_prompt": Path(config.pear_root) / "pear/envs/libero/environment_prompt.md",
        "controller": Path(config.pear_root) / "pear/envs/libero/controller.py",
        "environment": Path(config.pear_root) / "pear/envs/libero/env.py",
    }
    return {
        name: dict(path=str(path.resolve()), sha256=digest(path)) for name, path in paths.items()
    }


def run(config, settings, output, trials, max_actions=220):
    if (
        config.environment != "pear_libero" or not 1 <= len(trials) <= 3
        or len(set(trials)) != len(trials) or not set(trials) <= set(config.train_trials)
        or not 1 <= max_actions <= 520
    ):
        raise ValueError("Use 1–3 unique training trials and an action limit in [1, 520]")
    parameters = settings.request_parameters(config, purpose="action")
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh diagnostic directory")
    output.mkdir(parents=True, exist_ok=True)
    sources = source_hashes(config)
    manifest = dict(
        schema_version=1, kind="teacher_control_diagnostic", training_updates=0,
        started_utc=datetime.now(timezone.utc).isoformat(), configuration=asdict(config),
        settings=asdict(settings), request_purpose="action",
        request_parameters=parameters, trials=trials,
        max_actions=max_actions, source_hashes=sources,
        limitations=[
            "Legacy omissions inherit server defaults; one-transition settings are explicit.",
            "Text history omits old images/reasoning; it is not full upstream conversation parity.",
            "All variants use the adapter's shared action clipping and native environment horizon.",
            "This diagnostic does not authorize student training or establish a benchmark.",
        ],
    )
    write_json(output / "manifest.json", manifest)
    teacher = PearTeacher(
        config.teacher_url, config.teacher_model, config.pear_root,
        samples=config.teacher_samples, temperature=config.teacher_temperature,
        timeout=config.teacher_timeout_seconds, max_tokens=config.teacher_max_tokens,
        reasoning_effort=config.teacher_reasoning_effort,
        control_contract=config.teacher_control_contract,
        **sampling_kwargs(config),
        **context_kwargs(config),
    )
    results = []
    env = None
    run_error = None
    try:
        teacher.healthcheck()
        write_json(output / "teacher-model.json", teacher.manifest)
        if config.teacher_context_mode == "one_transition":
            from ssr_opd.teacher_protocol import configured_manifest, verify_protocol

            verify_protocol(teacher.request_manifest,
                            configured_manifest(config, require_explicit=True))
            write_json(output / "teacher-context.json", teacher.request_manifest)
        env = PearLibero(
            config.pear_root, config.simulator_python, config.suite, config.task_id,
            image_side=config.image_side, record_dir=str(output / "videos"),
            teacher_context_mode=config.teacher_context_mode,
        )
        rng = np.random.default_rng(config.seed + 9187)
        for trial in trials:
            results.append(evaluate_trial(
                env, teacher, trial, config, settings, parameters, output, max_actions, rng,
            ))
    except Exception as exc:
        run_error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        if env is not None:
            env.close()
        teacher.close()
        summary = dict(
            episodes=results, successes=sum(item["success"] for item in results),
            requested_episodes=len(trials), completed_episodes=sum(r["completed"] for r in results),
            aborted_episodes=sum(r["aborted"] for r in results),
            truncated_episodes=sum(r["truncated"] for r in results),
            source_unchanged=source_hashes(config) == sources,
            run_error=run_error,
            training_updates=0, finished_utc=datetime.now(timezone.utc).isoformat(),
        )
        write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trials", nargs="+", type=int, required=True)
    parser.add_argument(
        "--variant", choices=("current", "current-history", "explicit", "text-history"),
        default="current",
    )
    parser.add_argument("--max-actions", type=int, default=220)
    parser.add_argument("--history-turns", type=int, default=4)
    for flag in ("temperature", "top-p", "repetition-penalty"):
        parser.add_argument("--" + flag, type=float)
    for flag in ("top-k", "samples", "max-tokens"):
        parser.add_argument("--" + flag, type=int)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"))
    args = parser.parse_args()
    settings = Settings(**{key: getattr(args, key) for key in Settings.__dataclass_fields__})
    summary = run(Config.load(args.config), settings, args.output, args.trials, args.max_actions)
    print(json.dumps(summary), flush=True)
    if (
        summary["aborted_episodes"] or summary["truncated_episodes"]
        or summary["completed_episodes"] != summary["requested_episodes"]
        or not summary["source_unchanged"] or summary["successes"] == 0
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
