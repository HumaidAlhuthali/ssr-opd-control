"""Unqualified pilot gates with fake HTTP/native RPC; no model, GPU, or physics."""

import copy
import importlib.util
import json
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from test_pear_reference import make_teacher, raw_action
from test_pear_reference import robot as robot

from ssr_opd.config import Config
from ssr_opd.teacher_protocol import sampling_parameters


@pytest.fixture
def pilot(monkeypatch):
    folder = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location(
        "_pear_protocol_pilot_test", folder / "diagnose_pear_protocol_pilot.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config(pilot, tmp_path):
    return Config(
        environment="pear_libero", suite="libero_object", task_id=1, max_steps=280,
        teacher_model="pear-bf16-65176e4", teacher_samples=2, teacher_max_tokens=8192,
        teacher_context_mode="one_transition", teacher_context_limit=65536,
        robot_action_contract="upstream", vlm_history_mode="one_transition",
        student_encoder="smolvlm", vlm_state_encoding="continuous",
        teacher_temperature=1.0, teacher_top_p=0.95, teacher_top_k=-1,
        teacher_repetition_penalty=1.0, teacher_enable_thinking=True,
        teacher_preserve_thinking=True, teacher_reasoning_effort="medium",
        teacher_tokenizer_snapshot=str(tmp_path / pilot.BF16_REVISION),
        teacher_tokenizer_python="python", pear_root=str(tmp_path / "pear"),
        simulator_python="python", train_trials=list(range(10)),
        validation_trials=list(range(10, 40)), test_trials=list(range(40, 50)),
    )


@pytest.fixture
def setup(pilot, config, robot, tmp_path, monkeypatch):
    config_path, server_path = tmp_path / "config.json", tmp_path / "server.json"
    pilot.write_json(config_path, asdict(config))
    pilot.write_json(server_path, {"isolated_test_server_manifest": True})
    monkeypatch.setattr(pilot, "SERVER_MANIFEST_SHA256", pilot.digest(server_path))
    hashes = {"upstream/" + k: v for k, v in pilot.reference.UPSTREAM_SHA.items()}
    hashes["protocol_pilot_runner"] = pilot.digest(pilot.__file__)
    monkeypatch.setattr(pilot, "source_hashes", lambda root: copy.deepcopy(hashes))
    teacher, requests = make_teacher(pilot.reference)
    teacher.parameters = sampling_parameters(max_tokens=8192, **pilot.SAMPLING)
    teacher.prompt_budget.manifest = {
        **teacher.prompt_budget.manifest, "revision": pilot.BF16_REVISION, "image_limit": 4,
    }
    counter_calls, teacher_calls, env_calls = [], [], []

    def counter(*args, **kwargs):
        counter_calls.append((args, kwargs))
        return teacher.prompt_budget

    def make(*args, **kwargs):
        teacher_calls.append((args, kwargs))
        return teacher

    def environment(*args, **kwargs):
        env_calls.append((args, kwargs))
        return robot

    monkeypatch.setattr(pilot, "LocalPromptBudget", counter)
    monkeypatch.setattr(pilot, "PearTeacher", make)
    monkeypatch.setattr(pilot, "PearLibero", environment)
    args = SimpleNamespace(
        config=str(config_path), server_manifest=str(server_path),
        output=str(tmp_path / "output"), wall_seconds=600,
        hard_deadline_unix=time.time() + 1200,
    )
    return SimpleNamespace(
        args=args, teacher=teacher, requests=requests, hashes=hashes,
        counter_calls=counter_calls, teacher_calls=teacher_calls, env_calls=env_calls,
    )


def test_success_remains_unqualified_and_executes_exact_upstream_actions(pilot, setup, robot):
    report = pilot.run(setup.args)
    assert report["pilot_success"] and report["source_unchanged"]
    assert report["kind"] == "unqualified-actual-pear-protocol-pilot-v1"
    assert report["episodes"][0]["native_steps"] == 21
    assert robot.commands == [raw_action()] * 3 and robot.resets == [0] and robot.closed
    assert report["training_updates"] == report["collected_student_labels"] == 0
    for name in (
        "full_history_passed", "one_transition_passed", "student_labels_authorized",
        "handoff_authorized", "long_run_authorized", "teacher_trajectories_used_for_training",
    ):
        assert report[name] is False
    assert setup.counter_calls[0][1]["image_limit"] == 4
    assert setup.teacher_calls[0][1]["reasoning_effort"] == "medium"
    assert setup.env_calls[0][1]["action_contract"] == "upstream"
    assert setup.env_calls[0][1]["record_dir"].endswith("one_transition/videos")
    assert all(request["n"] == 1 for request in setup.requests)
    assert all(
        request["chat_template_kwargs"]["reasoning_effort"] == "medium"
        for request in setup.requests
    )
    assert len(setup.requests[-1]["messages"]) == 4
    output = Path(setup.args.output)
    for path, sha in report["artifacts"].items():
        assert pilot.digest(output / path) == sha
    assert "one_transition/trial-0/turn-002/response.txt" in report["artifacts"]
    assert "one_transition/trial-0/turn-002/request.json" in report["artifacts"]


@pytest.mark.parametrize("change", [
    {"teacher_reasoning_effort": "xhigh"},
    {"robot_action_contract": "bounded"},
    {"teacher_samples": 8},
    {"teacher_top_p": 0.9},
    {"task_id": 0},
    {"train_trials": [1, 2]},
])
def test_inexact_protocol_rejected_before_setup(pilot, setup, change):
    path = Path(setup.args.config)
    config = json.loads(path.read_text())
    config.update(change)
    pilot.write_json(path, config)
    with pytest.raises(ValueError):
        pilot.run(setup.args)
    assert not setup.requests and not setup.teacher_calls and not setup.env_calls
    assert not Path(setup.args.output).exists()


def test_server_manifest_change_rejected_before_setup(pilot, setup):
    Path(setup.args.server_manifest).write_text('{"precision":"FP4"}')
    with pytest.raises(ValueError, match="server manifest"):
        pilot.run(setup.args)
    assert not setup.requests and not setup.teacher_calls


def test_clarified_protocol_is_explicit_and_still_unqualified(pilot, setup):
    path = Path(setup.args.config)
    config = json.loads(path.read_text())
    config["teacher_control_contract"] = True
    pilot.write_json(path, config)
    with pytest.raises(ValueError):
        pilot.run(setup.args)
    assert not setup.teacher_calls
    setup.args.upstream_gripper_contract = True
    report = pilot.run(setup.args)
    assert report["kind"] == "unqualified-actual-pear-gripper-protocol-pilot-v2"
    assert setup.teacher_calls[0][1]["control_contract"] is True
    assert report["student_labels_authorized"] is False
    assert report["handoff_authorized"] is False
    assert report["long_run_authorized"] is False


@pytest.mark.parametrize("wall", [0, -1, 1201, float("inf"), float("nan"), True])
def test_invalid_deadline_rejected(pilot, setup, wall):
    setup.args.wall_seconds = wall
    with pytest.raises(ValueError, match="finite deadline"):
        pilot.run(setup.args)
    assert not setup.requests and not setup.teacher_calls


def test_expired_deadline_rejected_before_model_or_environment(pilot, setup):
    setup.args.hard_deadline_unix = time.time() - 1
    with pytest.raises(ValueError, match="expired"):
        pilot.run(setup.args)
    assert not setup.teacher_calls and not setup.env_calls


def test_response_arriving_after_deadline_is_never_executed(pilot, setup, robot, monkeypatch):
    clock = [time.monotonic()]
    monkeypatch.setattr(pilot.time, "monotonic", lambda: clock[0])
    transport = setup.teacher.client._transport

    def expires_during_inference(request):
        response = transport.handle_request(request)
        clock[0] += 601
        return response

    setup.teacher.client._transport = httpx.MockTransport(expires_during_inference)
    report = pilot.run(setup.args)
    assert not report["pilot_success"] and len(setup.requests) == 1
    assert not robot.commands
    assert report["episodes"][0]["termination_reason"] == "wall_time_limit"


@pytest.mark.parametrize("failure", ["native_horizon", "cleanup", "source_change"])
def test_no_success_claim_on_failure_or_changed_evidence(pilot, setup, robot, failure):
    if failure == "native_horizon":
        robot.fail_native = True
    elif failure == "cleanup":
        def close():
            raise RuntimeError("video close failed")
        robot.close = close
    else:
        original_close = robot.close

        def close():
            original_close()
            setup.hashes["protocol_pilot_runner"] = "changed"
        robot.close = close
    report = pilot.run(setup.args)
    assert not report["pilot_success"]
    if failure == "native_horizon":
        episode = report["episodes"][0]
        assert episode["completed"] and not episode["success"] and episode["native_steps"] == 280
    elif failure == "cleanup":
        assert report["cleanup_errors"][0]["resource"] == "environment"
    else:
        assert report["source_unchanged"] is False
