"""Bounded, observation-local ledger of confirmed robot macro transitions.

The teacher never keeps a mutable per-client episode history: asynchronous labels
consume the snapshot attached to their own pre-action observation. Unknown actor
attribution is retained honestly, and cannot enter a history-enabled teacher prompt.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy

MAX_HISTORY_TURNS = 8
HISTORY_SCHEMA = "pear-confirmed-executions-v1"
HISTORY_KEY = "executed_history"
ARM_FIELDS = {"x", "y", "z", "roll", "pitch", "yaw"}
TURN_FIELDS = {
    "actor", "state_before", "executed_action", "state_after", "native_steps_before",
    "native_steps_after", "motion_outcome", "done", "success",
}
HISTORY_TEXT = (
    "\n\nActual executed trajectory history (oldest first; historical camera "
    "images and reasoning omitted). These actions have already run; choose "
    "the next action for the current state and camera frames.\n"
)


def validate_history_turns(value):
    if type(value) is not int or not 0 <= value <= MAX_HISTORY_TURNS:
        raise ValueError("teacher_history_turns must be an integer in [0, 8]")


def _state(value):
    if (
        not isinstance(value, dict) or set(value) != {"arm", "gripper"}
        or not isinstance(value["arm"], dict) or set(value["arm"]) != ARM_FIELDS
        or not isinstance(value["gripper"], dict) or set(value["gripper"]) != {"width"}
        or any(type(x) not in (int, float) or not math.isfinite(x)
               for part in value.values() for x in part.values())
    ):
        raise ValueError("History requires finite PEAR arm and gripper state/action")


def validate_execution_history(history, *, allow_unbounded_actions=False):
    """Validate the exact allowlist before archiving or constructing a prompt."""
    if not isinstance(history, dict) or set(history) != {"omitted_earlier_turns", "turns"}:
        raise ValueError("Invalid executed history fields")
    omitted, turns = history["omitted_earlier_turns"], history["turns"]
    if (
        type(omitted) is not int or omitted < 0 or not isinstance(turns, list)
        or len(turns) > MAX_HISTORY_TURNS or (omitted and not turns)
    ):
        raise ValueError("Invalid executed history bounds")
    previous = None
    for turn in turns:
        if not isinstance(turn, dict) or set(turn) != TURN_FIELDS:
            raise ValueError("Invalid executed history turn fields")
        if turn["actor"] not in ("student", "teacher", "unknown"):
            raise ValueError("Invalid executed history actor")
        for field in ("state_before", "executed_action", "state_after"):
            _state(turn[field])
        action = turn["executed_action"]
        if not allow_unbounded_actions and (
            any(abs(action["arm"][name]) > (20 if name in ("x", "y", "z") else math.pi + 1e-6)
                for name in ARM_FIELDS)
            or abs(action["gripper"]["width"]) > 8
        ):
            raise ValueError("History executed action exceeds shared controller bounds")
        before, after = turn["native_steps_before"], turn["native_steps_after"]
        if any(value is not None and (type(value) is not int or value < 0)
               for value in (before, after)) or (
            before is not None and after is not None and after < before
        ):
            raise ValueError("Invalid executed history native step counts")
        if turn["motion_outcome"] is not None and not isinstance(turn["motion_outcome"], str):
            raise ValueError("Invalid executed history motion outcome")
        if type(turn["done"]) is not bool or type(turn["success"]) is not bool:
            raise ValueError("Invalid executed history completion flags")
        if previous is not None and (
            previous["state_after"] != turn["state_before"]
            or previous["native_steps_after"] != before or previous["done"]
        ):
            raise ValueError("Executed history is not one continuous episode")
        previous = turn


def teacher_history_suffix(context, history_turns):
    validate_history_turns(history_turns)
    if history_turns == 0:
        return ""  # Exactly preserve legacy payloads, including legacy observations.
    history = context.get(HISTORY_KEY)
    validate_execution_history(history)
    records = history["turns"]
    if not records:
        return ""
    if (
        records[-1]["state_after"] != context["state"]
        or records[-1]["native_steps_after"] != context.get("native_steps")
    ):
        raise ValueError("Executed history does not end at this observation")
    included = records[-history_turns:]
    if any(turn["actor"] == "unknown" for turn in included):
        raise ValueError("Teacher history requires explicit executed actor attribution")
    if any(turn[field] is None for turn in included
           for field in ("native_steps_before", "native_steps_after")):
        raise ValueError("Teacher history requires confirmed native step counts")
    return HISTORY_TEXT + json.dumps(dict(
        omitted_earlier_turns=history["omitted_earlier_turns"] + len(records) - len(included),
        turns=included,
    ))


class ExecutionLedger:
    def __init__(self, *, allow_unbounded_actions=False):
        self.allow_unbounded_actions = allow_unbounded_actions
        self.clear()

    def clear(self):
        self._turns, self._omitted = [], 0

    def snapshot(self):
        return deepcopy(dict(omitted_earlier_turns=self._omitted, turns=self._turns))

    def record(self, before, executed_action, after, *, actor, done, success):
        record = deepcopy(dict(
            actor=actor, state_before=before.context["state"], executed_action=executed_action,
            state_after=after.context["state"],
            native_steps_before=before.context.get("native_steps"),
            native_steps_after=after.context.get("native_steps"),
            motion_outcome=after.context.get("motion_outcome"),
            done=bool(done), success=bool(success),
        ))
        turns = [*self._turns, record]
        dropped = max(0, len(turns) - MAX_HISTORY_TURNS)
        candidate = dict(omitted_earlier_turns=self._omitted + dropped, turns=turns[dropped:])
        validate_execution_history(candidate, allow_unbounded_actions=self.allow_unbounded_actions)
        self._turns, self._omitted = candidate["turns"], candidate["omitted_earlier_turns"]


def execute_action(env, action, actor):
    """Attribute the chosen actor on real robot adapters; preserve toy env APIs."""
    if actor not in ("student", "teacher"):
        raise ValueError("Execution actor must be student or teacher")
    method = getattr(env, "step_with_actor", None)
    return method(action, actor=actor) if method is not None else env.step(action)
