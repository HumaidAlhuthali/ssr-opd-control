"""Task-independent facts about the adapter's actual robot action semantics."""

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


def control_contract_suffix(enabled=False):
    if type(enabled) is not bool:
        raise ValueError("teacher_control_contract must be boolean")
    return CONTROL_CONTRACT_TEXT if enabled else ""
