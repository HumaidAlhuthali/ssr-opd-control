"""Actual execution history is causal, bounded, actor-specific, and snapshot-local."""

import base64
import importlib.util
import io
import json
import sys
from copy import deepcopy
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from ssr_opd.config import Config
from ssr_opd.execution_history import (
    HISTORY_KEY,
    ExecutionLedger,
    execute_action,
    teacher_history_suffix,
)
from ssr_opd.observation_archive import load_labeled_observation, save_labeled_observation
from ssr_opd.pear import PearLibero, PearTeacher, encode_action
from ssr_opd.types import TeacherTarget
from ssr_opd.vlm import VLMObservationEnvironment


@pytest.fixture
def robot():
    """Use the actual adapter and ledger with only the process RPC replaced."""
    env = PearLibero.__new__(PearLibero)
    env.image_side, env.record_dir = 2, None
    env.backend = "persistent"
    env.teacher_context_mode = "legacy"
    env.suite, env.task_id = "libero_spatial", 0
    env._execution_history, env._last_observation = ExecutionLedger(), None
    env.test_native, env.test_x, env.fail_next = 0, 0., False
    image = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(image, format="PNG")
    images = [base64.b64encode(image.getvalue()).decode()] * 2

    def rpc(request):
        if env.fail_next:
            raise RuntimeError("simulator rejected request")
        if request["command"] == "reset":
            env.test_native, env.test_x = 0, 0.
        else:
            env.test_native += 1
            env.test_x += request["action"]["arm"]["x"]
        return dict(
            images=images,
            state=dict(arm=dict(x=env.test_x, y=0, z=10, roll=0, pitch=0, yaw=0),
                       gripper=dict(width=5.7)),
            instruction="place the bowl on the plate", native_steps=env.test_native,
            native_step_limit=220, outcome="reached", gripper_command=-1.,
            done=False, success=False, rewards=[0],
        )

    env._rpc = rpc
    return env


@pytest.fixture
def diagnostic():
    spec = importlib.util.spec_from_file_location(
        "_history_parity_diagnostic",
        Path(__file__).parents[1] / "scripts/diagnose_teacher_control.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def teacher(tmp_path, history_turns):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True, exist_ok=True)
    (folder.parent / "system_prompt.md").write_text("{environment}TASK {instruction}")
    (folder / "environment_prompt.md").write_text("camera orientation")
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        text = "```json\n" + json.dumps(encode_action(np.zeros(7))) + "\n```"
        return httpx.Response(200, json={"choices": [
            dict(finish_reason="stop", message={"content": text}) for _ in range(2)
        ]})

    instance = PearTeacher(
        "http://localhost/v1", "pear", str(tmp_path), samples=2,
        history_turns=history_turns, transport=httpx.MockTransport(handler),
    )
    return instance, requests


def test_adapter_records_clipped_actual_actions_known_actors_and_isolates_snapshots(robot):
    before = robot.reset(0)
    assert before.context[HISTORY_KEY] == dict(omitted_earlier_turns=0, turns=[])
    before.context["state"]["arm"]["x"] = -999  # Caller cannot mutate private pre-state.
    requested = np.full(7, 20.)
    first, _, _ = execute_action(robot, requested, "student")
    saved = deepcopy(first)
    turn = first.context[HISTORY_KEY]["turns"][0]
    assert turn["state_before"]["arm"]["x"] == 0
    assert turn["executed_action"] == encode_action(requested)
    requested[:] = -999
    first.context[HISTORY_KEY]["turns"][0]["actor"] = "teacher"
    second, _, _ = execute_action(robot, np.zeros(7), "teacher")
    third, _, _ = execute_action(robot, np.zeros(7), "student")
    assert [turn["actor"] for turn in third.context[HISTORY_KEY]["turns"]] == [
        "student", "teacher", "student",
    ]
    assert len(saved.context[HISTORY_KEY]["turns"]) == 1
    assert len(second.context[HISTORY_KEY]["turns"]) == 2
    assert saved.context[HISTORY_KEY]["turns"][0]["executed_action"] == encode_action(np.ones(7))


def test_failed_execution_does_not_commit_and_reset_clears_history(robot):
    robot.reset(0)
    first, _, _ = execute_action(robot, np.zeros(7), "student")
    robot.fail_next = True
    with pytest.raises(RuntimeError, match="rejected"):
        execute_action(robot, np.ones(7), "teacher")
    assert robot._execution_history.snapshot() == first.context[HISTORY_KEY]
    robot.fail_next = False
    fresh = robot.reset(1)
    assert fresh.context[HISTORY_KEY] == dict(omitted_earlier_turns=0, turns=[])
    assert len(first.context[HISTORY_KEY]["turns"]) == 1


def test_vlm_wrapper_forwards_actor_without_double_recording(robot):
    class Encoder:
        feature_dim = 3

        def encode(self, observation):
            return np.zeros(3)

    env = VLMObservationEnvironment(robot, Encoder())
    env.reset(0)
    observation, _, _ = execute_action(env, np.zeros(7), "teacher")
    assert len(observation.context[HISTORY_KEY]["turns"]) == 1
    assert observation.context[HISTORY_KEY]["turns"][0]["actor"] == "teacher"


@pytest.mark.parametrize("history_turns", [0, 1, 4, 8])
def test_payload_exactly_matches_measured_diagnostic_and_old_snapshot_labels(
    tmp_path, robot, diagnostic, history_turns,
):
    adapter, requests = teacher(tmp_path, history_turns)
    reference = diagnostic.ExecutionHistory()
    observation = robot.reset(0)
    settings = diagnostic.Settings(
        variant="current-history" if history_turns else "current",
        history_turns=history_turns or 4,
    )
    params = dict(n=2, temperature=.7, max_tokens=4096)
    try:
        adapter.label(observation)
        assert requests[-1] == diagnostic.make_payload(
            adapter, observation, settings, params, reference,
        )
        for index in range(12):
            before = deepcopy(observation)
            actor = "student" if index % 2 == 0 else "teacher"
            action = np.zeros(7)
            action[0] = .1
            observation, done, success = execute_action(robot, action, actor)
            reference.record(before, encode_action(action), observation,
                             actor=actor, done=done, success=success)
            if index == 2:
                old_observation = deepcopy(observation)
                old_payload = diagnostic.make_payload(
                    adapter, old_observation, settings, params, reference,
                )
        adapter.label(observation)
        assert requests[-1] == diagnostic.make_payload(
            adapter, observation, settings, params, reference,
        )
        assert len(observation.context[HISTORY_KEY]["turns"]) == 8
        assert observation.context[HISTORY_KEY]["omitted_earlier_turns"] == 4
        adapter.label(old_observation)  # A delayed async label after nine later actions.
        assert requests[-1] == old_payload
        assert adapter.request_manifest["history_turns"] == history_turns
    finally:
        adapter.close()


def test_unknown_actor_fails_only_when_history_is_enabled(robot):
    robot.reset(0)
    observation, _, _ = robot.step(np.zeros(7))
    assert observation.context[HISTORY_KEY]["turns"][0]["actor"] == "unknown"
    assert teacher_history_suffix(observation.context, 0) == ""
    with pytest.raises(ValueError, match="explicit executed actor"):
        teacher_history_suffix(observation.context, 4)
    with pytest.raises(ValueError, match="history fields"):
        teacher_history_suffix({"state": {}}, 4)


def test_history_archive_roundtrip_and_rejects_unallowlisted_nested_data(tmp_path, robot):
    robot.reset(0)
    observation, _, _ = execute_action(robot, np.zeros(7), "student")
    label = TeacherTarget("samples", np.zeros((2, 7)))
    metadata = dict(behavior="student", policy_version=0, teacher_history_turns=4)
    save_labeled_observation(tmp_path, "source", observation, label, metadata)
    restored, _, info = load_labeled_observation(tmp_path, "source")
    assert restored.context == observation.context
    assert info["teacher_history_turns"] == 4
    observation.context[HISTORY_KEY]["turns"][0]["reasoning"] = "not permitted"
    with pytest.raises(ValueError, match="history turn fields"):
        save_labeled_observation(tmp_path, "invalid", observation, label, metadata)


@pytest.mark.parametrize("invalid", [-1, 9, True, 1.5])
def test_history_window_config_is_bounded_and_legacy_default_is_zero(invalid):
    assert Config().teacher_history_turns == 0
    with pytest.raises(ValueError, match="teacher_history_turns"):
        Config(teacher_history_turns=invalid)


def test_history_snapshot_must_end_at_current_observation(robot):
    robot.reset(0)
    observation, _, _ = execute_action(robot, np.zeros(7), "student")
    observation.context["state"]["arm"]["x"] += 1
    with pytest.raises(ValueError, match="does not end"):
        teacher_history_suffix(observation.context, 4)
