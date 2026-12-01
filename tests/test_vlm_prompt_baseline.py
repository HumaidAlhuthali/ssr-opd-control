"""No model/simulator loads: the prompt and failure accounting contracts are real."""

import base64
import copy
import importlib.util
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from ssr_opd.transition_history import confirmed_transition

SPEC = importlib.util.spec_from_file_location(
    "vlm_prompt_baseline", Path(__file__).parents[1] / "scripts/vlm_prompt_baseline.py",
)
baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baseline)


def action():
    return dict(arm=dict(x=25, y=-2, z=0, roll=0, pitch=0, yaw=0), gripper=dict(width=-0.4))


def context(step=0, obs_id=0):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (1, 2, 3)).save(buf, format="PNG")
    image = base64.b64encode(buf.getvalue()).decode()
    return dict(instruction="pick up the cream cheese and place it in the basket",
                state=action(), images=[image, image], native_steps=step,
                native_step_limit=280, gripper_command=-0.25, robot_episode_id="episode",
                robot_observation_id=obs_id, previous_transition=None,
                privileged_object_pose=[999, 888, 777], teacher_reasoning="NEVER_INSERT")


def plan():
    return dict(mode="closed_loop", wall_seconds=900, execution_authorized=True,
                model_loading_authorized=True, native_execution_authorized=True,
                training_authorized=False, model_id="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
                revision="4cde9d208e19519c36917aa170fffc7e381aa0ad",
                evaluation=dict(suite="libero_object", task_id=1, trial_ids=[0, 1, 3]),
                generation=dict(do_sample=False, num_beams=1, max_new_tokens=768, use_cache=True),
                context_mode="one_transition", max_macros_per_episode=60)


def test_both_frozen_vlm_identities_allowed():
    for model, revision in baseline.MODELS.items():
        baseline.validate_plan(plan() | dict(model_id=model, revision=revision))


@pytest.mark.parametrize("patch", [
    dict(training_authorized=True), dict(wall_seconds=901), dict(revision="main"),
    dict(model_id="lerobot/smolvla_libero"), dict(context_mode="legacy"),
    dict(max_macros_per_episode=61), dict(execution_authorized=False),
    dict(evaluation=dict(suite="libero_object", task_id=1, trial_ids=[10, 11])),
    dict(generation=dict(do_sample=True, max_new_tokens=768)),
])
def test_scope_cannot_silently_change(patch):
    with pytest.raises(ValueError):
        baseline.validate_plan(plan() | patch)


def test_smoke_requires_own_short_deadline():
    baseline.validate_plan(plan() | dict(mode="generation_smoke", wall_seconds=180))
    with pytest.raises(ValueError):
        baseline.validate_plan(plan() | dict(mode="generation_smoke"))


def test_reset_prompt_keeps_exact_contract_without_hidden_state():
    c = context()
    messages = baseline.build_messages(c, "{environment}Task: {instruction}", "geometry")
    text = json.dumps(messages)
    assert "geometry" in text and c["instruction"] in text
    assert "signed command, not a target aperture" in text
    assert "gripper_command" in text and "-0.25" in text
    assert "NEVER_INSERT" not in text and "privileged_object_pose" not in text
    converted, images = baseline.processor_messages(messages)
    assert len(images) == 2 and [m["role"] for m in converted] == ["system", "user"]


def test_history_only_contains_the_actual_preceding_student_action():
    before, after = context(), context(step=10, obs_id=1)
    after["previous_transition"] = confirmed_transition(
        before, action(), after, "student", allow_unbounded_actions=True,
    )
    original = copy.deepcopy(after)
    messages = baseline.build_messages(after, "{environment}{instruction}", "geometry")
    converted, images = baseline.processor_messages(messages)
    assert [m["role"] for m in converted] == ["system", "user", "assistant", "user"]
    assert len(images) == 4
    assert baseline.parse_generated_action(messages[2]["content"], finished=True) == action()
    assert after == original


def test_raw_upstream_action_is_not_clipped_or_float32_reinterpreted():
    text = "A motion.\n```json\n" + json.dumps(action()) + "\n```"
    assert baseline.parse_generated_action(text, finished=True) == action()
    assert baseline.parse_generated_action(text, finished=True)["arm"]["x"] == 25


@pytest.mark.parametrize("fault", ["truncated", "multiple", "trailing", "missing", "bool", "dup"])
def test_invalid_actions_are_failures_not_repaired(fault):
    a = action()
    if fault == "missing":
        del a["arm"]["yaw"]
    if fault == "bool":
        a["gripper"]["width"] = True
    text = "```json\n" + json.dumps(a) + "\n```"
    if fault == "multiple":
        text += "\n" + text
    if fault == "trailing":
        text += "This is the action."
    if fault == "dup":
        text = text.replace('"x": 25', '"x": 25, "x": 24')
    with pytest.raises(ValueError):
        baseline.parse_generated_action(text, finished=fault != "truncated")


def test_history_cannot_claim_a_fake_reset_after_motion():
    with pytest.raises(ValueError):
        baseline.build_messages(context(step=10), "{instruction}", "geometry")


def test_image_transport_rejects_network_fetches():
    with pytest.raises(ValueError, match="inline PNG"):
        baseline.processor_messages([dict(role="user", content=[
            dict(type="image_url", image_url=dict(url="https://example.com/image.png")),
        ])])
