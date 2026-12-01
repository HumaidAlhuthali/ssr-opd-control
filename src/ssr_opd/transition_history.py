"""One immutable, confirmed robot transition; no teacher thoughts or future state.

The prior observation is deliberately flat. It contains no recursively nested
history, features, object poses, success flags, or later student action.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from copy import deepcopy

from .execution_history import _state

TRANSITION_SCHEMA = "pear-previous-executed-transition-v1"
PRIOR_KEY = "previous_transition"
EPISODE_KEY = "robot_episode_id"
OBSERVATION_KEY = "robot_observation_id"
RAW_FIELDS = {
    "instruction", "state", "images", "native_steps", "native_step_limit", "gripper_command",
    EPISODE_KEY, OBSERVATION_KEY,
}
PRIOR_FIELDS = {"schema", "actor", "before", "executed_action", "after_binding"}


def image_hashes(images):
    if not isinstance(images, (list, tuple)) or len(images) != 2:
        raise ValueError("Transition requires exactly two original camera images")
    hashes = []
    for encoded in images:
        if not isinstance(encoded, str):
            raise ValueError("Transition camera images must be immutable PNG base64 strings")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise ValueError("Transition image is not valid base64") from exc
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Transition image must contain original PNG bytes")
        hashes.append(hashlib.sha256(raw).hexdigest())
    return hashes


def raw_observation(context):
    if not RAW_FIELDS <= context.keys():
        raise ValueError("Transition observation lacks measured state or identity")
    result = deepcopy({key: context[key] for key in RAW_FIELDS})
    _state(result["state"])
    if not isinstance(result["instruction"], str) or not result["instruction"]:
        raise ValueError("Transition requires a task instruction")
    episode = result[EPISODE_KEY]
    if not isinstance(episode, str) or not episode or len(episode) > 128:
        raise ValueError("Transition requires an explicit episode identity")
    for field in (OBSERVATION_KEY, "native_steps", "native_step_limit"):
        if type(result[field]) is not int or result[field] < 0:
            raise ValueError("Transition observation IDs/counts must be nonnegative integers")
    if result["native_step_limit"] < 1 or result["native_steps"] > result["native_step_limit"]:
        raise ValueError("Transition native counts exceed the episode horizon")
    command = result["gripper_command"]
    if type(command) not in (int, float) or not math.isfinite(command) or not -1 <= command <= 1:
        raise ValueError("Transition requires the measured native gripper command")
    image_hashes(result["images"])
    return result


def observation_binding(context):
    value = raw_observation(context)
    value["images"] = image_hashes(value["images"])
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def validate_transition_context(context, *, allow_unbounded_actions=False):
    current = raw_observation(context)
    if PRIOR_KEY not in context:
        raise ValueError("One-transition context requires explicit prior presence, including reset")
    prior = context[PRIOR_KEY]
    if current[OBSERVATION_KEY] == 0:
        if prior is not None or current["native_steps"] != 0:
            raise ValueError("Reset must have no previous transition or native actions")
        return None
    if not isinstance(prior, dict) or set(prior) != PRIOR_FIELDS:
        raise ValueError("Non-reset observation requires exactly one confirmed transition")
    if prior["schema"] != TRANSITION_SCHEMA or prior["actor"] not in (
        "student", "teacher", "unknown",
    ):
        raise ValueError("Unknown transition schema or actor")
    if not isinstance(prior["before"], dict) or set(prior["before"]) != RAW_FIELDS:
        raise ValueError("Previous observation must be flat and strictly allowlisted")
    before = raw_observation(prior["before"])
    if (
        before[EPISODE_KEY] != current[EPISODE_KEY]
        or before[OBSERVATION_KEY] + 1 != current[OBSERVATION_KEY]
        or before["instruction"] != current["instruction"]
        or before["native_step_limit"] != current["native_step_limit"]
        or before["native_steps"] >= current["native_steps"]
        or prior["after_binding"] != observation_binding(current)
    ):
        raise ValueError("Prior transition is not bound to this exact current observation")
    _state(prior["executed_action"])
    arm = prior["executed_action"]["arm"]
    if not allow_unbounded_actions and (
        any(abs(arm[name]) > (20 if name in ("x", "y", "z") else math.pi + 1e-6)
            for name in arm)
        or abs(prior["executed_action"]["gripper"]["width"]) > 8
    ):
        raise ValueError("Prior command differs from the clipped robot macro contract")
    return prior


def confirmed_transition(before, executed_action, after, actor, *, allow_unbounded_actions=False):
    prior = dict(
        schema=TRANSITION_SCHEMA, actor=actor, before=raw_observation(before),
        executed_action=deepcopy(executed_action), after_binding=observation_binding(after),
    )
    validate_transition_context({**after, PRIOR_KEY: prior},
                                allow_unbounded_actions=allow_unbounded_actions)
    return prior


def user_message(context, suffix):
    parts = [{"type": "text", "text": json.dumps(context["state"]) + suffix}]
    for name, data in zip(("agentview", "wrist"), context["images"], strict=True):
        parts.extend([
            {"type": "text", "text": f"[{name}]"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
        ])
    return {"role": "user", "content": parts}


def transition_messages(context, system, suffix, *, allow_unbounded_actions=False):
    prior = validate_transition_context(context, allow_unbounded_actions=allow_unbounded_actions)
    result = [{"role": "system", "content": system}]
    if prior is not None:
        result.extend([
            user_message(prior["before"], suffix),
            {"role": "assistant", "content": "```json\n"
             + json.dumps(prior["executed_action"]) + "\n```"},
        ])
    result.append(user_message(context, suffix))
    return result
