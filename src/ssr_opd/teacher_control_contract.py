"""Task-independent facts about the adapter's actual robot action semantics."""

import hashlib
import json
import math

CONTROL_CONTRACT_SCHEMA = "pear-bounded-macro-control-v1"
CONTROL_CONTRACT_TEXT = (
    "\n\nRobot control contract: Each requested XYZ displacement is independently "
    "clipped to [-20, +20] centimeters. Each requested roll, pitch, or yaw rotation "
    "is independently clipped to [-pi, +pi] radians. The gripper width action is a "
    "signed command, not a target aperture: negative fully closes, positive fully "
    "opens, and zero holds the current actuator command; magnitude does not set "
    "the opening width. Controller outcome 'reached' refers to the executed motion "
    "target, not a confirmed grasp. Measured gripper gap alone does not prove that "
    "an object is held; use the current camera frames and available executed history "
    "to assess whether an object is held."
)
UPSTREAM_CONTROL_CONTRACT_SCHEMA = "pear-upstream-gripper-control-v1"
UPSTREAM_CONTROL_CONTRACT_TEXT = (
    "\n\nRobot control contract: Arm XYZ commands are changes in centimeters and "
    "roll, pitch, and yaw commands are changes in radians. The upstream macro "
    "controller receives these arm changes without normalized [-1, +1] clipping. "
    "The gripper width action is a signed command, not a target aperture or a "
    "numerical change in measured finger gap: negative fully closes the actuator, "
    "positive fully opens it, and exactly zero holds its current command, including "
    "a closing command. Magnitude does not set the opening width. The observation's "
    "gripper width is the measured finger gap in centimeters. The separate native "
    "gripper actuator command ranges from -1 (fully close) to +1 (fully open). "
    "A nonzero measured gap can persist under a fully closing command when contact "
    "prevents further closure; the gap alone does not mean the actuator is open. "
    "Neither the actuator command nor the gap proves that an object is held. "
    "Controller outcome 'reached' describes the motion, not confirmed grasp or "
    "task success. Use the provided observations and confirmed executed history."
)
UPSTREAM_OBSERVATION_SCHEMA = "pear-measured-gripper-command-v1"
UPSTREAM_OBSERVATION_PREFIX = "\n\nMeasured native actuator state for this observation: "
CONTROL_MANIFEST_FIELDS = (
    "control_contract", "control_contract_sha256", "control_observation_schema",
    "control_observation_prefix_sha256",
)


def control_contract_suffix(enabled=False, *, action_contract="bounded"):
    if type(enabled) is not bool:
        raise ValueError("teacher_control_contract must be boolean")
    if action_contract not in ("bounded", "upstream"):
        raise ValueError("Unknown robot action contract")
    if not enabled:
        return ""
    return (UPSTREAM_CONTROL_CONTRACT_TEXT if action_contract == "upstream"
            else CONTROL_CONTRACT_TEXT)


def control_contract_manifest(enabled=False, *, action_contract="bounded"):
    """Keep historical manifests exact; opt-in upstream facts have separate bindings."""
    text = control_contract_suffix(enabled, action_contract=action_contract)
    if not enabled:
        return {}
    if action_contract == "bounded":
        return {"control_contract": CONTROL_CONTRACT_SCHEMA}
    return dict(
        control_contract=UPSTREAM_CONTROL_CONTRACT_SCHEMA,
        control_contract_sha256=hashlib.sha256(text.encode()).hexdigest(),
        control_observation_schema=UPSTREAM_OBSERVATION_SCHEMA,
        control_observation_prefix_sha256=hashlib.sha256(
            UPSTREAM_OBSERVATION_PREFIX.encode(),
        ).hexdigest(),
    )


def add_control_observations(messages, context, *, enabled=False, action_contract="bounded",
                             context_mode="legacy"):
    """Append measured commands to newly built messages, never to source observations.

    Each prior/current user message gets its own observation's actuator command.
    No grasp flag, task-specific decision, or privileged object state is inferred.
    """
    control_contract_suffix(enabled, action_contract=action_contract)
    if not enabled or action_contract != "upstream":
        return messages
    from .transition_history import PRIOR_KEY

    contexts = [context]
    if context_mode == "one_transition" and context[PRIOR_KEY] is not None:
        contexts.insert(0, context[PRIOR_KEY]["before"])
    users = [message for message in messages if message["role"] == "user"]
    if len(users) != len(contexts):
        raise ValueError("Control observations do not match the teacher's user messages")
    suffixes = []
    for observation in contexts:
        command = observation.get("gripper_command")
        if (type(command) not in (int, float) or not math.isfinite(command)
                or not -1 <= command <= 1):
            raise ValueError("Upstream control facts require a finite measured gripper_command")
        suffixes.append(UPSTREAM_OBSERVATION_PREFIX + json.dumps(
            {"gripper_command": command}, allow_nan=False,
        ))
    for message, suffix in zip(users, suffixes, strict=True):
        message["content"][0]["text"] += suffix
    return messages
