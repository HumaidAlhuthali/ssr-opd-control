import importlib.util
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from ssr_opd.config import Config
from ssr_opd.pear import PearTeacher, encode_action, image_to_base64
from ssr_opd.types import Observation

SPEC = importlib.util.spec_from_file_location(
    "teacher_memory_probe", Path(__file__).parents[1] / "scripts/probe_teacher_memory.py"
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    pear = tmp_path / "pear/pear/envs/libero"
    pear.mkdir(parents=True)
    (pear.parent / "system_prompt.md").write_text("{environment} TASK {instruction}")
    (pear / "environment_prompt.md").write_text("camera directions")
    (pear / "controller.py").write_text("# synthetic source fixture")
    (pear / "env.py").write_text("# synthetic source fixture")
    config = Config(environment="pear_libero", pear_root=str(tmp_path / "pear"),
                    simulator_python="unused", teacher_samples=2, teacher_temperature=0.7,
                    teacher_max_tokens=4096, handoff={"min_validation_episodes": 10})
    requests, replies = [], []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=replies[0])

    teacher = PearTeacher(config.teacher_url, config.teacher_model, config.pear_root,
                          samples=2, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(probe, "PearTeacher", lambda *args, **kwargs: teacher)
    monkeypatch.setattr(probe.control, "PearLibero", lambda *a, **k: pytest.fail("No simulator"))
    root = tmp_path / "archive"
    trial = root / "trial-0"
    trial.mkdir(parents=True)
    image = image_to_base64(Image.new("RGB", (2, 2), "red"))

    def obs(step):
        return Observation(np.empty(0), dict(
            images=[image, image], instruction="pick up bowl",
            state=dict(arm=dict(x=step, y=0, z=3, roll=0, pitch=0, yaw=0),
                       gripper=dict(width=5.7 if step == 8 else 8)),
            native_steps=step, native_step_limit=220, motion_outcome="stopped",
            gripper_command=-1. if step >= 8 else 1.,
        ))

    history = probe.control.ExecutionHistory()
    for index in range(8):
        directory = trial / f"turn-{index:03d}"
        directory.mkdir()
        before, after = obs(index), obs(index + 1)
        requested = np.zeros(7)
        requested[-1] = -1 if index == 7 else 0
        executed = encode_action(requested)
        for phase, observation in (("before", before), ("after", after)):
            probe.control.write_json(directory / f"observation-{phase}.json",
                                     probe.control.audit_observation(observation, root))
        probe.control.write_json(directory / "action.json", dict(
            requested_normalized=requested.tolist(), executed_macro=executed,
            action_executed=True, execution_status="confirmed",
        ))
        history.record(before, executed, after, actor="teacher", done=False, success=False)
    probe.control.write_json(trial / "executed-history.json", history.records)
    current = trial / "turn-008"
    current.mkdir()
    probe.control.write_json(current / "observation-before.json",
                             probe.control.audit_observation(obs(8), root))
    settings = probe.control.Settings()
    payload = probe.control.make_payload(teacher, obs(8), settings,
                                         settings.request_parameters(config), history)
    probe.control.write_json(current / "request.json", probe.control.audit_request(payload, root))

    def response(gripper, finish="stop"):
        action = np.zeros(7)
        action[-1] = gripper
        choice = dict(finish_reason=finish, message=dict(
            content="```json\n" + json.dumps(encode_action(action)) + "\n```"))
        return dict(choices=[choice, choice])

    probe.control.write_json(current / "response.txt", response(-1))
    replies.append(response(0))
    return config, root, requests, replies, response


def test_same_observation_probe_adds_only_four_executed_turns_and_queries_once(archive, tmp_path):
    config, root, requests, _, _ = archive
    output = tmp_path / "probe"
    summary = probe.run(config, root, 8, output)
    assert len(requests) == summary["teacher_requests"] == 1
    assert summary["executed_actions"] == summary["training_updates"] == 0
    assert summary["original_gripper_modes"] == ["close", "close"]
    assert summary["memory_gripper_modes"] == ["hold", "hold"]
    payload = requests[0]
    assert set(payload) == {"model", "messages", "n", "temperature", "max_tokens"}
    assert (payload["n"], payload["temperature"], payload["max_tokens"]) == (2, 0.7, 4096)
    history = json.loads((output / "executed-history.json").read_text())
    assert len(history) == 4
    assert history[0]["native_steps_before"] == 4
    assert history[-1]["native_steps_after"] == 8
    assert history[-1]["executed_action"]["gripper"]["width"] == -8
    assert (output / "request.json").exists() and (output / "response.txt").exists()
    assert summary["archive_unchanged"] and not summary["long_run_authorized"]
    assert summary["context_mode"] == "history"


def test_command_probe_changes_only_current_command_text_and_posts_once(archive, tmp_path):
    config, root, requests, _, _ = archive
    output = tmp_path / "command"
    summary = probe.run(config, root, 8, output, context_mode="command")
    assert len(requests) == summary["teacher_requests"] == 1
    assert summary["executed_actions"] == summary["training_updates"] == 0
    assert summary["context_mode"] == "command" and summary["history_turns"] == []
    assert summary["original_gripper_modes"] == ["close", "close"]
    assert summary["command_gripper_modes"] == ["hold", "hold"]
    original = json.loads((output / "original-request.json").read_text())
    current = json.loads((output / "request.json").read_text())
    original_text = original["messages"][-1]["content"][0]["text"]
    text = current["messages"][-1]["content"][0]["text"]
    assert text.startswith(original_text)
    assert text[len(original_text):] == (
        "\n\nCurrent native gripper actuator command: -1.0. Control semantics: -1 closes, "
        "+1 opens; a zero-width gripper action holds the current actuator command."
    )
    for forbidden in ("actor", "state_before", "executed_action", "motion_outcome", "success",
                      "done", "trajectory history"):
        assert forbidden not in text
    current["messages"][-1]["content"][0]["text"] = original_text
    assert current == original  # Exact prompts, original image hashes and sampling settings.
    assert json.loads((output / "manifest.json").read_text())["context_mode"] == "command"
    assert (output / "response.txt").exists() and summary["archive_unchanged"]


@pytest.mark.parametrize("command", [None, True, "-1", float("nan"), float("inf"), -1.01, 1.01])
def test_invalid_command_context_fails_before_any_request(archive, tmp_path, command):
    config, root, requests, _, _ = archive
    path = root / "trial-0/turn-008/observation-before.json"
    raw = json.loads(path.read_text())
    if command is None:
        del raw["gripper_command"]
    else:
        raw["gripper_command"] = command
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="gripper_command"):
        probe.run(config, root, 8, tmp_path / "invalid-command", context_mode="command")
    assert requests == []
    result = json.loads((tmp_path / "invalid-command/summary.json").read_text())
    assert result["teacher_requests"] == result["executed_actions"] == 0


@pytest.mark.parametrize("invalid", ["unconfirmed", "image", "ledger", "parameters"])
def test_invalid_provenance_stops_before_any_teacher_query(archive, tmp_path, invalid):
    config, root, requests, _, _ = archive
    if invalid == "parameters":
        config.teacher_temperature = 1.0
    elif invalid == "image":
        image = next((root / "images").glob("*.png"))
        image.write_bytes(image.read_bytes() + b"changed")
    else:
        path = root / "trial-0" / ("turn-007/action.json" if invalid == "unconfirmed"
                                  else "executed-history.json")
        data = json.loads(path.read_text())
        if invalid == "unconfirmed":
            data["action_executed"] = False
        else:
            data[7]["executed_action"]["gripper"]["width"] = 0
        probe.control.write_json(path, data)
    with pytest.raises(ValueError):
        probe.run(config, root, 8, tmp_path / "bad")
    assert requests == []
    summary = json.loads((tmp_path / "bad/summary.json").read_text())
    assert summary["teacher_requests"] == summary["executed_actions"] == 0


def test_truncated_response_is_preserved_without_retry_or_execution(archive, tmp_path):
    config, root, requests, replies, response = archive
    replies[0] = response(0, "length")
    with pytest.raises(ValueError, match="truncated"):
        probe.run(config, root, 8, tmp_path / "truncated")
    assert len(requests) == 1
    assert (tmp_path / "truncated/response.txt").exists()
    assert json.loads((tmp_path / "truncated/summary.json").read_text())["executed_actions"] == 0
