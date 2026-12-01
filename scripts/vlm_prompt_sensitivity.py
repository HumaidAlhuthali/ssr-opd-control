#!/usr/bin/env python3
"""One prespecified concise prompt sensitivity check, using the same frozen runner.

Original baseline outputs remain intact. This changes prompt presentation, not
camera pixels, state information, decoding, model weights, or action execution.
It supplies no PEAR actions/examples. Previous actions are only the same frozen
student's already executed commands, validated against the current observation.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import vlm_prompt_baseline as baseline

VARIANT = "concise-single-user-exact-contract-v1"
PARSER_VARIANT = "entire-bare-or-fenced-json-v1"
CONTRACT = (
    "Control the robot to complete the task. Robot state XYZ and measured finger gap "
    "are in centimeters; roll, pitch, and yaw are in radians. Each arm action is a "
    "relative change, not an absolute position. The upstream controller receives "
    "these changes without normalized [-1,+1] clipping. It executes until the target "
    "is reached or motion is blocked, then returns a new observation.\n"
    "Gripper width in the action is a SIGNED COMMAND: negative fully closes, "
    "positive fully opens, exactly zero holds the current actuator command "
    "(including continued closing). Magnitude is not a target gap. The measured "
    "actuator command is -1 for close and +1 for open. A nonzero measured gap or "
    "a reached motion target does not prove that an object is grasped.\n"
)
FINAL_REQUEST = (
    "Choose the next action from the current cameras and measured robot state. "
    "Return ONLY one fenced json block, with no text before or after it. The object "
    "must have exactly two keys: arm and gripper. arm must contain exactly x, y, z, "
    "roll, pitch, yaw; gripper must contain exactly width. Every value must be a "
    "finite number. Fill every field with an action change; do not copy observed "
    "absolute positions or describe the image."
)


def build_messages(context, system_template, environment_prompt):
    from ssr_opd.transition_history import raw_observation, validate_transition_context

    prior = validate_transition_context(context, allow_unbounded_actions=True)
    current = raw_observation(context)
    if prior is not None and prior["actor"] != "student":
        raise ValueError("Prompt sensitivity may include only this student's executed history")
    content = []

    def add_observation(observation, label):
        content.append(dict(type="text", text=label + "\nMeasured robot state: "
                            + json.dumps(observation["state"], allow_nan=False)
                            + "\nMeasured actuator command: "
                            + json.dumps(observation["gripper_command"], allow_nan=False)))
        for camera, encoded in zip(("agentview", "wrist"), observation["images"], strict=True):
            content.extend([
                dict(type="text", text=f"\n[{label}: {camera}]"),
                dict(type="image_url", image_url=dict(url="data:image/png;base64," + encoded)),
            ])

    if prior is not None:
        add_observation(prior["before"], "PREVIOUS OBSERVATION")
        content.append(dict(type="text", text="\nAlready executed previous student action: "
                            + json.dumps(prior["executed_action"], allow_nan=False)))
    add_observation(current, "CURRENT OBSERVATION")
    content.append(dict(type="text", text="\nTASK: " + current["instruction"] + "\n\n"
                        + CONTRACT + environment_prompt.strip() + "\n\n" + FINAL_REQUEST))
    return [dict(role="user", content=content)]


def parse_transport_action(text, *, finished):
    """Accept only an entire bare JSON action or an entire fenced JSON action.

    This changes JSON transport acceptance, never numbers or action semantics.
    Arbitrary prose, brackets, duplicate keys, multiple candidates and truncated
    answers remain invalid. The original strict baseline remains preserved.
    """
    if not finished:
        raise ValueError("Generation reached its token bound without EOS")
    payload = text.strip()
    if payload.startswith("```"):
        match = re.fullmatch(r"```json\s*(\{.*\})\s*```", payload, flags=re.DOTALL)
        if match is None:
            raise ValueError("Expected an entire JSON action with optional fencing")
        payload = match[1]
    # Validate the whole bare payload before passing unchanged numeric text to
    # the exact schema/finite/duplicate-key validator shared with the baseline.
    parsed = json.loads(payload)
    if not isinstance(parsed, dict):
        raise ValueError("Robot action must be an object, not an array or scalar")
    return baseline.parse_generated_action("```json\n" + payload + "\n```", finished=True)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--plan", type=Path, required=True)
    args, _ = parser.parse_known_args()
    plan = json.loads(args.plan.read_text())
    if plan.get("prompt_variant") != VARIANT:
        raise ValueError("Explicit prompt sensitivity variant required")
    if plan.get("entrypoint_sha256") != baseline.sha(__file__):
        raise ValueError("Prompt sensitivity entrypoint changed")
    if plan.get("source_hashes", {}).get(str(Path(__file__).absolute())) != baseline.sha(__file__):
        raise ValueError("Prompt sensitivity source must be verified again after evaluation")
    parser_variant = plan.get("parser_variant", "strict-fenced-json-v1")
    if parser_variant not in ("strict-fenced-json-v1", PARSER_VARIANT):
        raise ValueError("Unknown action transport parser")
    baseline.PROVENANCE = {
        **baseline.PROVENANCE,
        "experiment": "frozen_general_vlm_prompt_sensitivity",
        "prompt_variant": VARIANT,
        "changes_original_baseline": False,
        "action_parser": parser_variant,
    }
    baseline.main(
        message_builder=build_messages,
        action_parser=parse_transport_action if parser_variant == PARSER_VARIANT else None,
        entrypoint=str(Path(__file__).absolute()),
    )


if __name__ == "__main__":
    main()
