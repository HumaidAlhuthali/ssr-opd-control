"""One-transition snapshots preserve actual robot history without teacher memory."""
import base64
import io
import json
from copy import deepcopy
from threading import Event

import httpx
import numpy as np
import pytest
from PIL import Image

from ssr_opd.async_teacher import AsyncLabeler
from ssr_opd.execution_history import HISTORY_KEY, ExecutionLedger, execute_action
from ssr_opd.pear import PearLibero, PearTeacher, encode_action
from ssr_opd.transition_history import (
    EPISODE_KEY,
    OBSERVATION_KEY,
    PRIOR_KEY,
    RAW_FIELDS,
    confirmed_transition,
    observation_binding,
    validate_transition_context,
)


def png(color):
    stream = io.BytesIO()
    Image.new("RGB", (512, 512), color).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode()


@pytest.fixture
def robot():
    """Native adapter code runs; only simulator process/RPC is replaced."""
    env = PearLibero.__new__(PearLibero)
    env.teacher_context_mode = "one_transition"
    env._robot_episode_id, env._robot_observation_id = None, 0
    env.image_side, env.record_dir = 2, None
    env.backend, env.suite, env.task_id = "persistent", "libero_spatial", 0
    env._execution_history, env._last_observation = ExecutionLedger(), None
    env.test_native, env.test_x, env.test_command = 0, 0., 1.
    env.fail_next, env.requests = False, []

    def rpc(request):
        env.requests.append(deepcopy(request))
        if env.fail_next:
            raise RuntimeError("native step was not confirmed")
        if request["command"] == "reset":
            env.test_native, env.test_x, env.test_command = 0, 0., 1.
        else:
            # No history is committed merely by dispatching the request.
            assert env._last_observation.context["native_steps"] == env.test_native
            assert env._robot_observation_id == env._last_observation.context[OBSERVATION_KEY]
            env.test_native += 7
            env.test_x += request["action"]["arm"]["x"]
            width = request["action"]["gripper"]["width"]
            if width:
                env.test_command = float(np.sign(width))
        return dict(
            images=[png((env.test_native, 0, 0)), png((0, env.test_native, 0))],
            state=dict(arm=dict(x=env.test_x, y=0, z=10, roll=0, pitch=0, yaw=0),
                       gripper=dict(width=8 if env.test_command > 0 else 1.7)),
            instruction="put the bowl on the plate", native_steps=env.test_native,
            native_step_limit=220, gripper_command=env.test_command, outcome="reached",
            done=False, success=False, rewards=[0],
        )

    env._rpc = rpc
    return env


class Counter:
    manifest = dict(kind="test-only-cpu-counter", max_model_len=10240, image_limit=4)

    def __init__(self):
        self.payloads, self.reject = [], False

    def validate(self, payload):
        self.payloads.append(deepcopy(payload))
        if self.reject:
            raise ValueError("Exact prompt exceeds context budget")
        images = [block for message in payload["messages"]
                  if isinstance(message["content"], list) for block in message["content"]
                  if block["type"] == "image_url"]
        assert len(images) in (2, 4)
        for block in images:
            with Image.open(io.BytesIO(base64.b64decode(
                block["image_url"]["url"].split(",", 1)[1], validate=True,
            ))) as image:
                assert image.size == (512, 512) and image.mode == "RGB" and image.format == "PNG"
        return dict(prompt_tokens=100, image_count=len(images), total_token_budget=5100)


def make_teacher(tmp_path, handler=None, **overrides):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True, exist_ok=True)
    (folder.parent / "system_prompt.md").write_text("{environment}TASK {instruction}")
    (folder / "environment_prompt.md").write_text("camera orientation")
    captured, counter = [], Counter()

    def dispatch(request):
        payload = json.loads(request.content)
        captured.append(payload)
        if handler:
            return handler(payload)
        return reply(payload)

    settings = dict(
        samples=2, temperature=.7, max_tokens=5000, context_mode="one_transition",
        reasoning_effort="medium", top_p=.95, top_k=20, repetition_penalty=1.,
        enable_thinking=True, preserve_thinking=True, prompt_budget=counter,
        control_contract=True, transport=httpx.MockTransport(dispatch),
    )
    settings.update(overrides)
    instance = PearTeacher("http://test.invalid/v1", "pear", str(tmp_path), **settings)
    return instance, captured, counter


def reply(payload):
    state = json.loads(payload["messages"][-1]["content"][0]["text"].split("\n\n", 1)[0])
    action = np.zeros(7)
    action[0] = state["arm"]["x"] / 100
    text = "```json\n" + json.dumps(encode_action(action)) + "\n```"
    return httpx.Response(200, json={"choices": [
        dict(index=index, finish_reason="stop", message=dict(content=text))
        for index in range(payload["n"])
    ]})


def test_reset_has_explicit_no_history_and_exact_current_pair(tmp_path, robot):
    observation = robot.reset(0)
    assert observation.context[PRIOR_KEY] is None
    assert validate_transition_context(observation.context) is None
    teacher, requests, counter = make_teacher(tmp_path)
    try:
        teacher.label(observation)
    finally:
        teacher.close()
    assert [message["role"] for message in requests[0]["messages"]] == ["system", "user"]
    assert requests[0]["n"] == 2 and len(counter.payloads) == 1
    del observation.context[PRIOR_KEY]
    with pytest.raises(ValueError, match="explicit prior presence"):
        validate_transition_context(observation.context)


def test_mixed_actors_store_only_last_flat_confirmed_dispatched_action(tmp_path, robot):
    reset = robot.reset(0)
    reset.context["state"]["arm"]["x"] = 999  # Cannot mutate private pre-action state.
    first, _, _ = execute_action(robot, np.full(7, 50.), "student")
    first_saved = deepcopy(first)
    assert first.context[PRIOR_KEY]["before"]["state"]["arm"]["x"] == 0
    second, _, _ = execute_action(robot, np.full(7, -50.), "teacher")
    third, _, _ = robot.step(np.zeros(7))
    teacher, requests, _ = make_teacher(tmp_path)
    try:
        for observation, actor, request in zip(
            (first_saved, second, third), ("student", "teacher", "unknown"),
            robot.requests[1:], strict=True,
        ):
            prior = validate_transition_context(observation.context)
            assert prior["actor"] == actor
            assert set(prior["before"]) == RAW_FIELDS
            assert PRIOR_KEY not in prior["before"] and HISTORY_KEY not in prior["before"]
            assert prior["executed_action"] == request["action"]
            teacher.label(observation)
            messages = requests[-1]["messages"]
            assert [item["role"] for item in messages] == ["system", "user", "assistant", "user"]
            encoded = messages[2]["content"].split("```json\n", 1)[1].split("\n```", 1)[0]
            assert json.loads(encoded) == request["action"]
            assert set(messages[2]) == {"role", "content"}  # No prior teacher rationale.
        assert first_saved.context[PRIOR_KEY]["executed_action"] == encode_action(np.ones(7))
    finally:
        teacher.close()


@pytest.mark.parametrize("key", ["object_positions", "future_state", "reasoning", "success",
                                  "features", PRIOR_KEY, HISTORY_KEY])
def test_flat_prior_rejects_unallowlisted_object_future_and_recursive_fields(robot, key):
    robot.reset(0)
    observation, _, _ = robot.step(np.zeros(7))
    observation.context[PRIOR_KEY]["before"][key] = "forbidden"
    with pytest.raises(ValueError, match="flat and strictly allowlisted"):
        validate_transition_context(observation.context)


def test_unallowlisted_current_fields_do_not_enter_prior_or_teacher_prompt(tmp_path, robot):
    before = robot.reset(0)
    after, _, _ = robot.step(np.zeros(7))
    for context in (before.context, after.context):
        context.update(object_positions="PRIVILEGED_OBJECT", future_state="FUTURE_STATE",
                       reasoning="TEACHER_THOUGHT", success="REWARD_FLAG")
    after.context[PRIOR_KEY] = confirmed_transition(
        before.context, encode_action(np.zeros(7)), after.context, "student",
    )
    teacher, requests, _ = make_teacher(tmp_path)
    try:
        teacher.label(after)
    finally:
        teacher.close()
    rendered = json.dumps(requests[0])
    for forbidden in ("PRIVILEGED_OBJECT", "FUTURE_STATE", "TEACHER_THOUGHT", "REWARD_FLAG"):
        assert forbidden not in rendered
    assert set(after.context[PRIOR_KEY]["before"]) == RAW_FIELDS


@pytest.mark.parametrize("field", ["images", "state", EPISODE_KEY, OBSERVATION_KEY,
                                    "native_steps", "native_step_limit", "gripper_command",
                                    "instruction"])
def test_transition_rejects_any_mismatch_with_the_exact_current_observation(robot, field):
    robot.reset(0)
    observation, _, _ = robot.step(np.zeros(7))
    context = observation.context
    if field == "images":
        context[field][0] = png("blue")
    elif field == "state":
        context[field]["arm"]["x"] += .1
    elif field == "gripper_command":
        context[field] = -1
    elif field in (EPISODE_KEY, "instruction"):
        context[field] += "other"
    else:
        context[field] += 1
    with pytest.raises(ValueError, match="bound to this exact current"):
        validate_transition_context(context)


def test_prior_cannot_cross_episode_or_skip_observation_even_with_new_binding(robot):
    robot.reset(0)
    observation, _, _ = robot.step(np.zeros(7))
    original = deepcopy(observation.context)
    for field, value in ((EPISODE_KEY, "other episode"), (OBSERVATION_KEY, 2)):
        context = deepcopy(original)
        context[PRIOR_KEY]["before"][field] = value
        context[PRIOR_KEY]["after_binding"] = observation_binding(context)
        with pytest.raises(ValueError, match="bound to this exact current"):
            validate_transition_context(context)


def test_zero_native_progress_cannot_be_claimed_as_a_confirmed_transition(robot):
    robot.reset(0)
    observation, _, _ = robot.step(np.zeros(7))
    observation.context["native_steps"] = observation.context[PRIOR_KEY]["before"]["native_steps"]
    observation.context[PRIOR_KEY]["after_binding"] = observation_binding(observation.context)
    with pytest.raises(ValueError, match="bound to this exact current"):
        validate_transition_context(observation.context)


@pytest.mark.parametrize("field,value", [
    ("schema", "unknown"), ("actor", "scripted"), ("future_state", {}),
    ("success", True), ("reasoning", "a prior teacher rationale"),
])
def test_prior_top_level_allowlist_rejects_unsupported_context(robot, field, value):
    robot.reset(0)
    observation, _, _ = robot.step(np.zeros(7))
    observation.context[PRIOR_KEY][field] = value
    with pytest.raises(ValueError):
        validate_transition_context(observation.context)


@pytest.mark.parametrize("part,axis,value", [
    ("arm", "x", 20.01), ("arm", "roll", 3.15), ("gripper", "width", -8.01),
    ("arm", "x", float("nan")), ("gripper", "width", True),
])
def test_history_cannot_replace_dispatched_macro_with_unclipped_request(robot, part, axis, value):
    robot.reset(0)
    observation, _, _ = robot.step(np.zeros(7))
    observation.context[PRIOR_KEY]["executed_action"][part][axis] = value
    with pytest.raises(ValueError):
        validate_transition_context(observation.context)


def test_reset_cannot_retain_a_previous_episode_transition(robot):
    robot.reset(0)
    old, _, _ = robot.step(np.zeros(7))
    reset = robot.reset(1)
    reset.context[PRIOR_KEY] = deepcopy(old.context[PRIOR_KEY])
    with pytest.raises(ValueError, match="Reset must have no previous transition"):
        validate_transition_context(reset.context)


@pytest.mark.parametrize("override", [
    dict(history_turns=1), dict(top_k=None), dict(prompt_budget=None),
])
def test_transition_teacher_requires_explicit_protocol_and_budget(tmp_path, override):
    with pytest.raises(ValueError):
        make_teacher(tmp_path, **override)


def test_rpc_failure_does_not_commit_and_reset_changes_episode_identity(robot):
    robot.reset(0)
    observation, _, _ = execute_action(robot, np.zeros(7), "student")
    saved = deepcopy(robot._last_observation.context)
    saved_ledger = robot._execution_history.snapshot()
    robot.fail_next = True
    with pytest.raises(RuntimeError, match="not confirmed"):
        execute_action(robot, np.ones(7), "teacher")
    assert robot._last_observation.context == saved
    assert robot._robot_observation_id == saved[OBSERVATION_KEY]
    assert robot._execution_history.snapshot() == saved_ledger
    robot.fail_next = False
    reset = robot.reset(1)
    assert reset.context[PRIOR_KEY] is None and reset.context[OBSERVATION_KEY] == 0
    assert reset.context[EPISODE_KEY] != observation.context[EPISODE_KEY]
    assert observation.context == saved  # Previously returned snapshot survives reset.


def test_concurrent_label_snapshots_keep_their_own_transition_and_k2(tmp_path, robot):
    robot.reset(0)
    first, _, _ = execute_action(robot, np.array([.05, 0, 0, 0, 0, 0, -1]), "student")
    first_saved = deepcopy(first)
    blocked, release = Event(), Event()

    def handler(payload):
        text = payload["messages"][-1]["content"][0]["text"]
        current = json.loads(text.split("\n\n", 1)[0])["arm"]["x"]
        if current == 1 and payload["n"] == 2:
            blocked.set()
            assert release.wait(5)
        elif payload["n"] == 2:
            release.set()
        return reply(payload)

    teacher, requests, _ = make_teacher(tmp_path, handler)
    try:
        with AsyncLabeler(teacher, workers=2, max_pending=3) as labeler:
            labeler.submit("first", first, 0, "student", 0)
            assert blocked.wait(5)
            first.context[PRIOR_KEY]["executed_action"]["gripper"]["width"] = 12345
            first.context["images"][0] = png("yellow")
            second, _, _ = execute_action(robot, np.array([.05, 0, 0, 0, 0, 0, 0]), "teacher")
            action = teacher.act(second)
            assert action.shape == (7,)
            labeler.submit("second", second, 1, "student", 1)
            ready = labeler.drain()
        assert [item.uid for item in ready] == ["first", "second"]
        assert all(item.target.values.shape == (2, 7) for item in ready)
        assert np.allclose(ready[0].target.values[:, 0], .01)
        assert np.allclose(ready[1].target.values[:, 0], .02)
        assert sorted(request["n"] for request in requests) == [1, 2, 2]
        first_request = next(request for request in requests
                             if json.loads(request["messages"][-1]["content"][0]["text"].split(
                                 "\n\n", 1)[0])["arm"]["x"] == 1)
        assert first_request == teacher.build_payload(first_saved, 2)
        assert teacher.samples == 2
    finally:
        release.set()
        teacher.close()


def test_budget_failure_prevents_http_and_keeps_distribution_count(tmp_path, robot):
    observation = robot.reset(0)
    teacher, requests, counter = make_teacher(tmp_path)
    counter.reject = True
    try:
        with pytest.raises(ValueError, match="context budget"):
            teacher.label(observation)
        with pytest.raises(ValueError, match="context budget"):
            teacher.act(observation)
        assert requests == []
        assert [request["n"] for request in counter.payloads] == [2, 1]
        assert teacher.samples == 2
    finally:
        teacher.close()
