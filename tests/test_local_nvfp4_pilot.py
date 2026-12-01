"""Fake HTTP/native tests for the isolated local pilot; no real inference or physics."""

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
from ssr_opd.pear import PearTeacher
from ssr_opd.teacher_protocol import sampling_parameters


@pytest.fixture
def pilot(monkeypatch):
    folder = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location("_local_pilot_test",
                                                folder / "diagnose_local_nvfp4_pilot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def setup(pilot, robot, tmp_path, monkeypatch):
    cfg = Config(
        environment="pear_libero", suite="libero_object", task_id=1, max_steps=280,
        teacher_url="http://127.0.0.1:8000/v1", teacher_model=pilot.MODEL_ALIAS,
        teacher_samples=2, teacher_max_tokens=4096, teacher_context_limit=10240,
        teacher_context_mode="one_transition", teacher_history_turns=0,
        teacher_control_contract=True, robot_action_contract="upstream",
        vlm_history_mode="one_transition", student_encoder="smolvlm",
        vlm_state_encoding="continuous", teacher_temperature=1., teacher_top_p=.95,
        teacher_top_k=-1, teacher_repetition_penalty=1., teacher_enable_thinking=True,
        teacher_preserve_thinking=True, teacher_reasoning_effort="medium",
        teacher_tokenizer_snapshot=str(tmp_path / pilot.REVISION),
        teacher_tokenizer_python="python",
        pear_root=str(tmp_path / "pear"), simulator_python="python",
        train_trials=list(range(10)), validation_trials=list(range(10, 40)),
        test_trials=list(range(40, 50)),
    )
    config_path, server_path = tmp_path / "config.json", tmp_path / "server.json"
    pilot.write_json(config_path, asdict(cfg))
    pilot.write_json(server_path, {"unit-test-only": True})
    monkeypatch.setattr(pilot, "SERVER_SHA", pilot.digest(server_path))
    reference = pilot.reference_module()
    teacher, requests = make_teacher(reference)
    teacher.model = pilot.MODEL_ALIAS
    teacher.parameters = sampling_parameters(max_tokens=4096, **pilot.SAMPLING)
    teacher.control_contract = True
    teacher.context_mode, teacher.action_contract = "one_transition", "upstream"
    teacher.history_turns = 0
    teacher.build_payload = lambda observation, n: PearTeacher.build_payload(
        teacher, observation, n)
    teacher.manifest = dict(root=pilot.MODEL_ID, max_model_len=10240)
    teacher.prompt_budget.manifest = dict(model_id=pilot.MODEL_ID, revision=pilot.REVISION,
                                         image_limit=4, max_model_len=10240)
    monkeypatch.setattr(pilot, "LocalPromptBudget", lambda *a, **kw: teacher.prompt_budget)
    monkeypatch.setattr(pilot, "PearTeacher", lambda *a, **kw: teacher)
    monkeypatch.setattr(pilot, "PearLibero", lambda *a, **kw: robot)
    hashes = {"upstream/" + k: v for k, v in reference.UPSTREAM_SHA.items()}
    monkeypatch.setattr(pilot, "source_hashes", lambda *a: copy.deepcopy(hashes))
    args = SimpleNamespace(config=str(config_path), server_manifest=str(server_path),
                           output=str(tmp_path / "output"), wall_seconds=600.,
                           hard_deadline_unix=time.time() + 900)
    return SimpleNamespace(args=args, teacher=teacher, requests=requests, hashes=hashes)


def test_actual_wire_parity_and_corrected_commands_precede_exact_raw_execution(
    pilot, setup, robot,
):
    report = pilot.run(setup.args)
    assert report["pilot_success"] and report["teacher_http_posts"] == 3
    assert robot.commands == [raw_action()] * 3 and robot.resets == [0] and robot.closed
    assert report["training_updates"] == report["collected_student_labels"] == 0
    assert not report["qualification_evidence"] and not report["student_labels_authorized"]
    assert not report["handoff_authorized"] and not report["long_run_authorized"]
    assert all(p["n"] == 1 and p["max_tokens"] == 4096 for p in setup.requests)
    assert all(p["chat_template_kwargs"]["reasoning_effort"] == "medium"
               for p in setup.requests)
    output = Path(setup.args.output)
    for index, payload in enumerate(setup.requests):
        directory = output / "one_transition/trial-0" / f"turn-{index:03d}"
        assert json.loads((directory / "request-body.json").read_bytes()) == payload
        audit = json.loads((directory / "request-parity.json").read_text())
        assert audit["exact_configured_payload"]
        assert audit["actual_payload_sha256"] == pilot.canonical_sha(payload)
        assert audit["gripper_commands_previous_then_current"] == [1.] * (1 if index == 0 else 2)
        wire = json.loads((directory / "wire-binding.json").read_text())
        assert wire["response_sha256"] == pilot.digest(directory / "response-wire.bin")
    for name, digest in report["artifacts"].items():
        assert pilot.digest(output / name) == digest


@pytest.mark.parametrize("change", [dict(teacher_control_contract=False),
    dict(teacher_reasoning_effort="low"), dict(teacher_max_tokens=8192),
    dict(teacher_context_limit=65536), dict(teacher_url="https://remote.invalid/v1"),
    dict(teacher_model="pear-bf16-65176e4"), dict(teacher_samples=1)])
def test_other_teacher_lineage_or_protocol_rejected_before_any_post(pilot, setup, change):
    path = Path(setup.args.config)
    values = json.loads(path.read_text())
    values.update(change)
    pilot.write_json(path, values)
    with pytest.raises(ValueError):
        pilot.run(setup.args)
    assert setup.requests == []


def test_wire_mutation_rejected_before_transport(pilot, setup, robot, monkeypatch):
    original_setup = pilot.setup

    def changed(args):
        cfg, reference, teacher, binding = original_setup(args)
        original_post = teacher.client.post

        def post(url, **kwargs):
            kwargs["json"] = copy.deepcopy(kwargs["json"])
            kwargs["json"]["n"] = 2
            return original_post(url, **kwargs)

        teacher.client.post = post
        return cfg, reference, teacher, binding

    monkeypatch.setattr(pilot, "setup", changed)
    report = pilot.run(setup.args)
    assert not report["pilot_success"] and setup.requests == robot.commands == []
    assert report["episodes"][0]["aborted"]


def test_missing_control_text_rejected_before_transport(pilot, setup, robot):
    original = setup.teacher.build_payload

    def stripped(observation, n):
        payload = original(observation, n)
        for message in payload["messages"]:
            if message["role"] == "user":
                message["content"][0]["text"] = "incorrect unclarified prompt"
        return payload

    setup.teacher.build_payload = stripped
    report = pilot.run(setup.args)
    assert not report["pilot_success"] and setup.requests == robot.commands == []


def test_late_response_cannot_execute_native_action(pilot, setup, robot, monkeypatch):
    clock = [time.monotonic()]
    monkeypatch.setattr(pilot.time, "monotonic", lambda: clock[0])
    transport = setup.teacher.client._transport

    def delayed(request):
        response = transport.handle_request(request)
        clock[0] += 601
        return response

    setup.teacher.client._transport = httpx.MockTransport(delayed)
    report = pilot.run(setup.args)
    assert len(setup.requests) == 1 and not robot.commands
    assert report["episodes"][0]["termination_reason"] == "wall_time_limit"


def test_private_reference_budget_does_not_change_bf16_runner(pilot):
    import diagnose_pear_reference

    before = copy.deepcopy(diagnose_pear_reference.LIMITS)
    local = pilot.reference_module()
    assert local.LIMITS["completion_tokens_per_request"] == 4096
    assert diagnose_pear_reference.LIMITS == before
    assert before["completion_tokens_per_request"] == 8192
