"""Canonical PEAR sampling contract; legacy callers may retain omitted options.

An explicit request contract removes dependence on generation defaults. It is
not an attestation of the weights loaded by a remote server.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .execution_history import HISTORY_SCHEMA
from .teacher_control_contract import control_contract_manifest
from .transition_history import TRANSITION_SCHEMA

OPTIONAL_FIELDS = (
    "top_p", "top_k", "repetition_penalty", "enable_thinking", "preserve_thinking",
)
PROMPT_PATHS = {
    "system": "pear/envs/system_prompt.md",
    "environment": "pear/envs/libero/environment_prompt.md",
}
NEUTRAL_PARAMETERS = {
    "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    "min_tokens": 0, "ignore_eos": False,
}


def sampling_parameters(*, temperature, max_tokens, reasoning_effort=None, top_p=None,
                        top_k=None, repetition_penalty=None, enable_thinking=None,
                        preserve_thinking=None, thinking_token_budget=None, require_explicit=False):
    values = dict(top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty,
                  enable_thinking=enable_thinking, preserve_thinking=preserve_thinking)
    for name, value in (("temperature", temperature), ("top_p", top_p),
                        ("repetition_penalty", repetition_penalty)):
        if value is not None and (
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            or (name == "top_p" and value > 1)
        ):
            raise ValueError(f"teacher_{name} must be finite and positive"
                             + (" and at most 1" if name == "top_p" else ""))
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("teacher_max_tokens must be a positive integer")
    if top_k is not None and (type(top_k) is not int or not (top_k == -1 or top_k >= 1)):
        raise ValueError("teacher_top_k must be -1 or a positive integer")
    for name in ("enable_thinking", "preserve_thinking"):
        if values[name] is not None and type(values[name]) is not bool:
            raise ValueError(f"teacher_{name} must be boolean or None")
    if thinking_token_budget is not None:
        if type(thinking_token_budget) is not int or not 0 < thinking_token_budget < max_tokens:
            raise ValueError("teacher_thinking_token_budget must be a positive integer "
                             "smaller than teacher_max_tokens")
        if enable_thinking is not True:
            raise ValueError("teacher_thinking_token_budget requires teacher_enable_thinking=True")
    if reasoning_effort not in (None, "low", "medium", "xhigh"):
        raise ValueError("teacher_reasoning_effort must be None, low, medium, or xhigh")
    # A reasoning budget is always optional, including fully explicit old protocols.
    unresolved = [name for name, value in values.items() if value is None]
    if reasoning_effort is None:
        unresolved.append("reasoning_effort")
    if require_explicit and unresolved:
        raise ValueError("Teacher protocol requires explicit settings: " + ", ".join(unresolved))
    result = dict(temperature=temperature, max_tokens=max_tokens)
    if thinking_token_budget is not None:
        # vLLM expects this at the request top level, not in chat_template_kwargs.
        result["thinking_token_budget"] = thinking_token_budget
    result.update({name: values[name] for name in ("top_p", "top_k", "repetition_penalty")
                   if values[name] is not None})
    chat = {name: value for name, value in dict(
        reasoning_effort=reasoning_effort, enable_thinking=enable_thinking,
        preserve_thinking=preserve_thinking,
    ).items() if value is not None}
    if chat:
        result["chat_template_kwargs"] = chat
    if not unresolved:
        result.update(NEUTRAL_PARAMETERS)
    return result


def sampling_kwargs(config):
    result = {name: getattr(config, "teacher_" + name) for name in OPTIONAL_FIELDS}
    budget = getattr(config, "teacher_thinking_token_budget", None)
    if budget is not None:
        result["thinking_token_budget"] = budget
    return result


def context_kwargs(config):
    result = dict(context_mode=config.teacher_context_mode,
                  tokenizer_snapshot=config.teacher_tokenizer_snapshot,
                  tokenizer_python=config.teacher_tokenizer_python,
                  context_limit=config.teacher_context_limit)
    if config.robot_action_contract != "bounded":
        result["action_contract"] = config.robot_action_contract
    if config.vlm_history_mode != "none":
        result["student_history_mode"] = config.vlm_history_mode
    return result


def configured_parameters(config, *, require_explicit=False):
    return sampling_parameters(
        temperature=config.teacher_temperature, max_tokens=config.teacher_max_tokens,
        reasoning_effort=config.teacher_reasoning_effort, **sampling_kwargs(config),
        require_explicit=require_explicit,
    )


def request_manifest(*, model, parameters, samples, history_turns, control_contract,
                     system_prompt, environment_prompt, context_mode="legacy", prompt_budget=None,
                     action_contract="bounded", student_history_mode="none"):
    if action_contract not in ("bounded", "upstream"):
        raise ValueError("Unknown robot action contract")
    if student_history_mode not in ("none", "one_transition"):
        raise ValueError("Unknown student history mode")
    if student_history_mode == "one_transition" and context_mode != "one_transition":
        raise ValueError("Student and teacher history must agree")
    result = dict(
        schema_version=1, kind="pear-teacher-request-contract-v1", model=model,
        **parameters, history_turns=history_turns, history_schema=HISTORY_SCHEMA,
        action_samples=1, label_samples=samples,
        context_mode=context_mode,
        prompt_sha256={
            "system": hashlib.sha256(system_prompt.encode()).hexdigest(),
            "environment": hashlib.sha256(environment_prompt.encode()).hexdigest(),
        },
    )
    if context_mode == "one_transition":
        if history_turns or not isinstance(prompt_budget, dict):
            raise ValueError(
                "One-transition protocol requires one visual transition and exact budget"
            )
        result["history_schema"] = TRANSITION_SCHEMA
        result["prompt_budget"] = prompt_budget
        result["prior_assistant_semantics"] = "confirmed_dispatched_action_json_without_reasoning"
        result["student_conditioning"] = "current_observation_only_temporal_asymmetry_declared"
        if student_history_mode == "one_transition":
            result["student_conditioning"] = (
                "previous_and_current_observations_confirmed_action_mask_v5"
            )
    if action_contract != "bounded":
        result["action_contract"] = action_contract
    result.update(control_contract_manifest(control_contract, action_contract=action_contract))
    if control_contract and action_contract == "upstream":
        result["schema_version"] = 2
        result["kind"] = "pear-teacher-request-contract-v2"
    return result


def configured_manifest(config, *, require_explicit=False):
    root = Path(config.pear_root)
    budget = None
    if config.teacher_context_mode == "one_transition":
        from .teacher_prompt_budget import LocalPromptBudget

        budget = LocalPromptBudget(
            config.teacher_tokenizer_snapshot, config.teacher_context_limit, image_limit=4,
            python_executable=config.teacher_tokenizer_python,
        ).manifest
    return request_manifest(
        model=config.teacher_model,
        parameters=configured_parameters(config, require_explicit=require_explicit),
        samples=config.teacher_samples, history_turns=config.teacher_history_turns,
        control_contract=config.teacher_control_contract,
        system_prompt=(root / PROMPT_PATHS["system"]).read_text(),
        environment_prompt=(root / PROMPT_PATHS["environment"]).read_text().strip(),
        context_mode=config.teacher_context_mode, prompt_budget=budget,
        action_contract=config.robot_action_contract, student_history_mode=config.vlm_history_mode,
    )


def protocol_sha256(manifest):
    return hashlib.sha256(json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def verify_protocol(actual, expected):
    if actual != expected:
        raise ValueError("Effective teacher request contract differs from validated evidence")


def observed_model_identity(manifest):
    if not isinstance(manifest, dict) or not isinstance(manifest.get("id"), str):
        raise ValueError("Teacher model discovery response lacks an identity")
    return {name: manifest[name] for name in ("id", "root", "max_model_len") if name in manifest}
