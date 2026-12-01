"""The concise variant changes presentation while preserving actual observations."""

import base64
import copy
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from ssr_opd.transition_history import confirmed_transition

SCRIPTS = Path(__file__).parents[1] / "scripts"
SPEC = importlib.util.spec_from_file_location(
    "vlm_prompt_baseline", SCRIPTS / "vlm_prompt_baseline.py",
)
baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baseline)
sys.modules.setdefault("vlm_prompt_baseline", baseline)
SPEC = importlib.util.spec_from_file_location(
    "vlm_prompt_sensitivity", SCRIPTS / "vlm_prompt_sensitivity.py",
)
variant = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(variant)


def context(step=0, index=0, color=(10, 20, 30)):
    buffer = io.BytesIO()
    Image.new("RGB", (3, 3), color).save(buffer, format="PNG")
    image = base64.b64encode(buffer.getvalue()).decode()
    return dict(instruction="pick up the cream cheese and place it in the basket",
                state=dict(arm=dict(x=40, y=-2, z=30, roll=3.14, pitch=.06, yaw=0),
                           gripper=dict(width=7.7)), images=[image, image],
                native_steps=step, native_step_limit=280, gripper_command=1.,
                robot_episode_id="e", robot_observation_id=index, previous_transition=None,
                object_pose="PRIVILEGED_POSE", teacher_reasoning="TEACHER_REASONING",
                teacher_action="TEACHER_ACTION")


def action():
    return dict(arm=dict(x=1, y=2, z=-3, roll=0, pitch=0, yaw=0), gripper=dict(width=-8))


def test_one_user_exact_raw_cameras_and_explicit_last_request():
    original = context()
    messages = variant.build_messages(original, "unused template", "camera convention")
    assert len(messages) == 1 and messages[0]["role"] == "user"
    parts = messages[0]["content"]
    urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
    assert urls == ["data:image/png;base64," + x for x in original["images"]]
    assert parts[-1]["type"] == "text" and parts[-1]["text"].endswith(variant.FINAL_REQUEST)
    assert original["instruction"] in parts[-1]["text"]
    assert "camera convention" in parts[-1]["text"]
    assert "PRIVILEGED_POSE" not in json.dumps(messages)
    assert "TEACHER_REASONING" not in json.dumps(messages)
    assert "TEACHER_ACTION" not in json.dumps(messages)


def test_control_contract_keeps_units_relative_motion_and_gripper_signs():
    contract = variant.CONTRACT
    for required in ["centimeters", "radians", "relative change", "without normalized",
                     "negative fully closes", "positive fully opens", "zero holds",
                     "-1 for close and +1 for open", "does not prove"]:
        assert required in contract
    for key in ["arm", "gripper", "x, y, z", "roll, pitch, yaw", "width"]:
        assert key in variant.FINAL_REQUEST


def test_real_student_transition_preserves_four_camera_order_without_mutation():
    before, after = context(), context(10, 1, color=(40, 50, 60))
    after["previous_transition"] = confirmed_transition(
        before, action(), after, "student", allow_unbounded_actions=True,
    )
    original = copy.deepcopy(after)
    messages = variant.build_messages(after, "", "coordinates")
    converted, images = baseline.processor_messages(messages)
    assert len(converted) == 1 and len(images) == 4
    assert images[0].getpixel((0, 0)) == (10, 20, 30)
    assert images[2].getpixel((0, 0)) == (40, 50, 60)
    text = json.dumps(messages)
    assert json.dumps(action()) in " ".join(
        p["text"] for p in messages[0]["content"] if p["type"] == "text"
    )
    assert text.index("PREVIOUS OBSERVATION") < text.index("CURRENT OBSERVATION")
    assert after == original


@pytest.mark.parametrize("actor", ["teacher", "unknown"])
def test_teacher_or_unattributed_history_cannot_enter_baseline(actor):
    before, after = context(), context(10, 1)
    after["previous_transition"] = confirmed_transition(
        before, action(), after, actor, allow_unbounded_actions=True,
    )
    with pytest.raises(ValueError, match="only this student's"):
        variant.build_messages(after, "", "coordinates")


def test_unconfirmed_history_cannot_enter_baseline():
    with pytest.raises(ValueError):
        variant.build_messages(context(10, 1), "", "coordinates")


@pytest.mark.parametrize("fenced", [False, True])
def test_transport_parser_accepts_entire_json_without_changing_any_numbers(fenced):
    value = action()
    value["arm"]["x"] = 44.91234567890123
    value["gripper"]["width"] = 7.7
    text = json.dumps(value)
    if fenced:
        text = "```json\n" + text + "\n```"
    assert variant.parse_transport_action(text, finished=True) == value


@pytest.mark.parametrize("fault", [
    "prefix_prose", "suffix_prose", "array_wrapper", "state_wrapper", "two_objects",
    "duplicate_key", "boolean", "nonfinite", "truncated", "fenced_with_prose",
])
def test_transport_parser_does_not_extract_repair_or_convert_bad_actions(fault):
    value = action()
    if fault == "boolean":
        value["arm"]["x"] = True
    if fault == "nonfinite":
        value["arm"]["x"] = float("nan")
    text = json.dumps(value)
    if fault == "prefix_prose":
        text = "My action is: " + text
    if fault == "suffix_prose":
        text += " This will work."
    if fault == "array_wrapper":
        text = "[" + text + "]"
    if fault == "state_wrapper":
        text = json.dumps({"state": value})
    if fault == "two_objects":
        text += "\n" + text
    if fault == "duplicate_key":
        text = text.replace('"x": 1', '"x": 1, "x": 2')
    if fault == "fenced_with_prose":
        text = "My action:\n```json\n" + text + "\n```"
    with pytest.raises(ValueError):
        variant.parse_transport_action(text, finished=fault != "truncated")
