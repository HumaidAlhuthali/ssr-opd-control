"""Fake HTTP/native tests for the isolated local pilot; no real inference or physics."""

import copy
import importlib.util
import json
import sys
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
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def server_manifest():
    return dict(
        kind="teacher_server_launch_configuration", created_at_utc="unit-session",
        settings=dict(
            model="mit-han-lab/Qwen3.8-27B-PEAR-NVFP4",
            revision="550e58fc944fce57739253a9a880b7615177acc5",
            tokenizer="mit-han-lab/Qwen3.8-27B-PEAR-NVFP4",
            tokenizer_revision="550e58fc944fce57739253a9a880b7615177acc5",
            served_model_name="pear-27b-nvfp4-550e58fc-low", quantization="modelopt_mixed",
            weight_formats=["NVFP4", "FP8", "BF16"], linear_backend="auto", dtype="bfloat16",
            max_model_len=10240, max_num_seqs=1, max_num_batched_tokens=1024,
            cpu_offload_gb=0.0, gpu_memory_utilization=.93, enforce_eager=True,
            limit_mm_per_prompt={"image": 4, "video": 0},
            mm_processor_kwargs={"max_pixels": 262144}, mm_processor_cache_gb=0,
            reasoning_parser="qwen3", generation_config="auto", speculative_decoding=False,
            host="127.0.0.1", port=8000,
        ),
        installed_package_versions={
            "vllm": "0.28.0", "torch": "2.13.0+cu130", "torchvision": "0.28.0+cu130",
            "transformers": "5.10.4", "nvidia-cuda-nvcc": "13.0.88",
            "nvidia-nvvm": "13.0.88", "nvidia-cuda-cccl": "13.0.85",
        },
        runtime_patches=[dict(
            patch_id="ssr-opd-vllm-0.28.0-marlin-memory-v1",
            vllm_version="0.28.0", status="patched",
            after_sha256="ddf19d5377cf8cd12d4c8e9fa41c533fb45b5dc9341670c96943f4dba5835ea0",
            current_sha256="ddf19d5377cf8cd12d4c8e9fa41c533fb45b5dc9341670c96943f4dba5835ea0",
        )],
        environment=dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                         VLLM_USE_FLASHINFER_SAMPLER="0"),
    )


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
    pilot.write_json(server_path, server_manifest())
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
                           server_manifest_sha256=pilot.digest(server_path),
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


def test_restart_timestamp_requires_new_explicit_hash_but_not_code_changes(pilot, setup):
    path = Path(setup.args.server_manifest)
    value = json.loads(path.read_text())
    value["created_at_utc"] = "new-unit-session"
    pilot.write_json(path, value)
    with pytest.raises(ValueError, match="explicitly supplied SHA256"):
        pilot.validate_server_manifest(path, setup.args.server_manifest_sha256)
    pilot.validate_server_manifest(path, pilot.digest(path))


@pytest.mark.parametrize("field,value", [
    ("model", "mit-han-lab/Qwen3.8-27B-PEAR"), ("revision", "wrong-revision"),
    ("tokenizer_revision", "wrong-revision"), ("quantization", "other"),
    ("weight_formats", ["BF16"]), ("max_model_len", 65536),
    ("limit_mm_per_prompt", {"image": 2, "video": 0}), ("cpu_offload_gb", 6.0),
    ("gpu_memory_utilization", .9), ("enforce_eager", False), ("linear_backend", "other"),
    ("kv_cache_memory_bytes", 1000000000),
])
def test_wrong_server_profile_rejected_even_with_correct_explicit_hash(
    pilot, setup, field, value,
):
    path = Path(setup.args.server_manifest)
    manifest = json.loads(path.read_text())
    manifest["settings"][field] = value
    pilot.write_json(path, manifest)
    setup.args.server_manifest_sha256 = pilot.digest(path)
    with pytest.raises(ValueError):
        pilot.run(setup.args)
    assert not setup.requests


@pytest.mark.parametrize("failure", ["runtime", "patch", "sampler"])
def test_wrong_runtime_rejected_before_setup(pilot, setup, failure):
    path = Path(setup.args.server_manifest)
    manifest = json.loads(path.read_text())
    if failure == "runtime":
        manifest["installed_package_versions"]["vllm"] = "other"
    elif failure == "patch":
        manifest["runtime_patches"][0]["current_sha256"] = "0" * 64
    else:
        manifest["environment"]["VLLM_USE_FLASHINFER_SAMPLER"] = "1"
    pilot.write_json(path, manifest)
    setup.args.server_manifest_sha256 = pilot.digest(path)
    with pytest.raises(ValueError):
        pilot.run(setup.args)
    assert not setup.requests


def xhigh_setup(pilot, setup):
    path = Path(setup.args.config)
    config = json.loads(path.read_text())
    config.update(teacher_reasoning_effort="xhigh", teacher_max_tokens=7000)
    pilot.write_json(path, config)
    setup.args.profile, setup.args.wall_seconds = "xhigh7000", 900.
    setup.args.hard_deadline_unix = time.time() + 1000
    setup.teacher.parameters = sampling_parameters(
        max_tokens=7000, **pilot.profile_sampling(pilot.profile_for("xhigh7000")))


def test_xhigh_profile_is_explicit_and_preserves_same_control_protocol(pilot, setup, robot):
    xhigh_setup(pilot, setup)
    report = pilot.run(setup.args)
    assert report["pilot_success"] and robot.commands == [raw_action()] * 3
    assert report["binding"]["profile"] == dict(
        name="xhigh7000", reasoning_effort="xhigh", completion_tokens_per_request=7000,
        total_completion_tokens=49152, wall_seconds_maximum=900,
    )
    assert report["binding"]["limits"] == dict(
        macro_requests=24, completion_tokens_per_request=7000, total_completion_tokens=49152)
    assert all(p["max_tokens"] == 7000 and p["n"] == 1
               and p["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
               for p in setup.requests)
    assert not report["qualification_evidence"] and report["training_updates"] == 0


def test_default_profile_remains_exactly_historical_medium_limits(pilot, setup):
    report = pilot.run(setup.args)
    assert report["binding"]["sampling"] == pilot.SAMPLING
    assert report["binding"]["limits"] == pilot.LIMITS
    assert report["binding"]["profile"]["name"] == "medium4096"
    assert report["binding"]["profile"]["wall_seconds_maximum"] == 600


@pytest.mark.parametrize("failure", ["implicit", "wrong_tokens", "wall", "unknown"])
def test_unreviewed_profile_mix_rejected_before_teacher_posts(pilot, setup, failure):
    xhigh_setup(pilot, setup)
    if failure == "implicit":
        del setup.args.profile
        setup.args.wall_seconds = 600.
    elif failure == "wrong_tokens":
        path = Path(setup.args.config)
        config = json.loads(path.read_text())
        config["teacher_max_tokens"] = 4096
        pilot.write_json(path, config)
    elif failure == "wall":
        setup.args.wall_seconds = 901.
    else:
        setup.args.profile = "xhigh_arbitrary"
    with pytest.raises(ValueError):
        pilot.run(setup.args)
    assert not setup.requests


def test_xhigh_total_token_cap_is_exact_and_never_executes_an_extra_action(pilot, setup, robot):
    xhigh_setup(pilot, setup)
    robot.success_after = 100

    def transport(request):
        payload = json.loads(request.content)
        setup.requests.append(payload)
        return httpx.Response(200, json=dict(choices=[dict(
            index=0, finish_reason="stop", message=dict(role="assistant", reasoning="unit only",
                content="```json\n" + json.dumps(raw_action()) + "\n```"))],
            usage=dict(prompt_tokens=100, completion_tokens=payload["max_tokens"])))

    setup.teacher.client._transport = httpx.MockTransport(transport)
    report = pilot.run(setup.args)
    assert not report["pilot_success"]
    episode = report["episodes"][0]
    assert episode["truncated"] and episode["termination_reason"] == "completion_token_limit"
    assert episode["completion_tokens"] == 49152
    assert len(setup.requests) == len(robot.commands) == 8
    assert [p["max_tokens"] for p in setup.requests] == [7000] * 7 + [152]
    assert episode["execution_uncertain"] is False


def test_xhigh_inexact_completion_token_count_never_executes(pilot, setup, robot):
    xhigh_setup(pilot, setup)

    def transport(request):
        setup.requests.append(json.loads(request.content))
        return httpx.Response(200, json=dict(choices=[dict(
            index=0, finish_reason="stop", message=dict(role="assistant",
                content="```json\n" + json.dumps(raw_action()) + "\n```"))],
            usage=dict(prompt_tokens=100, completion_tokens=7001)))

    setup.teacher.client._transport = httpx.MockTransport(transport)
    report = pilot.run(setup.args)
    assert report["episodes"][0]["aborted"] and not robot.commands
    assert len(setup.requests) == 1


def thinking_setup(pilot, setup):
    xhigh_setup(pilot, setup)
    setup.args.profile, setup.args.wall_seconds = "xhigh_budget6000", 600.


@pytest.mark.parametrize("name,maximum", [("medium4096", 4096), ("xhigh7000", 7000)])
def test_existing_profiles_preserve_exact_configured_wire_and_reduced_caps(
    pilot, setup, robot, name, maximum,
):
    if name == "xhigh7000":
        xhigh_setup(pilot, setup)
    observation = robot.reset(0)
    reference = pilot.reference_module(name)
    original_parameters = copy.deepcopy(setup.teacher.parameters)
    for cap in (maximum, 152):
        expected = setup.teacher.build_payload(observation, 1)
        expected["max_tokens"] = cap
        payload = reference.build_request(setup.teacher, observation, "one_transition", [], cap)
        assert json.dumps(payload) == json.dumps(expected)
        assert "thinking_token_budget" not in payload
    assert setup.teacher.parameters == original_parameters
    assert pilot.profile_request_extras(pilot.profile_for(name)) == {}


def test_thinking_profile_actual_wire_and_parser_provenance(pilot, setup, robot):
    thinking_setup(pilot, setup)
    original_parameters = copy.deepcopy(setup.teacher.parameters)
    report = pilot.run(setup.args)
    assert report["pilot_success"] and report["teacher_http_posts"] == 3
    assert robot.commands == [raw_action()] * 3
    assert report["binding"]["profile"]["wall_seconds_maximum"] == 600
    assert report["binding"]["limits"] == dict(
        macro_requests=24, completion_tokens_per_request=7000, total_completion_tokens=49152)
    protocol = report["binding"]["request_protocol"]
    assert protocol["version"] == pilot.THINKING_BUDGET_PROTOCOL
    assert protocol["request_extras"] == {"thinking_token_budget": 6000}
    assert protocol["effective_request_parameters"] == dict(
        n=1, **original_parameters, thinking_token_budget=6000)
    assert protocol["configured_request_parameters"] == dict(n=1, **original_parameters)
    assert protocol["nominal_nonthinking_token_allowance"] == 1000
    assert setup.teacher.parameters == original_parameters
    output = Path(setup.args.output)
    assert json.loads((output / "pilot-request-protocol.json").read_text()) == protocol
    for index, payload in enumerate(setup.requests):
        assert payload["max_tokens"] == 7000 and payload["thinking_token_budget"] == 6000
        assert payload["n"] == 1 and payload["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
        directory = output / "one_transition/trial-0" / f"turn-{index:03d}"
        assert json.loads((directory / "request-body.json").read_bytes()) == payload
        assert json.loads((directory / "request-protocol.json").read_text()) == protocol
        assert json.loads((directory / "action-parsing.json").read_text()) == dict(
            version=pilot.PEAR_ACTION_PARSING_VERSION, choice_sources=["content"])
    assert not report["qualification_evidence"] and report["training_updates"] == 0


def test_thinking_profile_refuses_partial_request_before_http(pilot, setup, robot):
    thinking_setup(pilot, setup)
    robot.success_after = 100

    def transport(request):
        payload = json.loads(request.content)
        setup.requests.append(payload)
        return httpx.Response(200, json=dict(choices=[dict(
            index=0, finish_reason="stop", message=dict(role="assistant",
                content="```json\n" + json.dumps(raw_action()) + "\n```"))],
            usage=dict(prompt_tokens=100, completion_tokens=payload["max_tokens"])))

    setup.teacher.client._transport = httpx.MockTransport(transport)
    report = pilot.run(setup.args)
    episode = report["episodes"][0]
    assert episode["truncated"] and not episode["aborted"]
    assert episode["termination_reason"] == "completion_token_budget_cannot_fund_full_request"
    assert episode["completion_tokens"] == 49000
    assert report["teacher_http_posts"] == episode["teacher_requests"] == 7
    assert len(setup.requests) == len(robot.commands) == 7
    assert all(p["max_tokens"] == 7000 and p["thinking_token_budget"] == 6000
               for p in setup.requests)
    unissued = Path(setup.args.output) / "one_transition/trial-0/turn-007/request-body.json"
    assert not unissued.exists()


@pytest.mark.parametrize("remaining", [1, 6000, 6999, 7000])
def test_thinking_profile_requires_full_final_answer_room(pilot, setup, robot, remaining):
    thinking_setup(pilot, setup)
    reference = pilot.reference_module("xhigh_budget6000")
    observation = robot.reset(0)
    if remaining == 7000:
        payload = reference.build_request(
            setup.teacher, observation, "one_transition", [], remaining)
        assert payload["thinking_token_budget"] == 6000 and payload["max_tokens"] == 7000
    else:
        with pytest.raises(reference.DiagnosticLimit, match="cannot_fund_full_request"):
            reference.build_request(setup.teacher, observation, "one_transition", [], remaining)
    assert not setup.requests


def test_thinking_profile_wall_cap_rejected_before_setup(pilot, setup):
    thinking_setup(pilot, setup)
    setup.args.wall_seconds = 601.
    with pytest.raises(ValueError, match="finite deadline"):
        pilot.run(setup.args)
    assert not setup.requests


@pytest.mark.parametrize("value", [None, 5999])
def test_thinking_wire_extension_tampering_fails_before_transport(
    pilot, setup, robot, monkeypatch, value,
):
    thinking_setup(pilot, setup)
    original_setup = pilot.setup

    def changed(args):
        cfg, reference, teacher, binding = original_setup(args)
        original_post = teacher.client.post

        def post(url, **kwargs):
            body = copy.deepcopy(kwargs["json"])
            if value is None:
                body.pop("thinking_token_budget")
            else:
                body["thinking_token_budget"] = value
            return original_post(url, **{**kwargs, "json": body})

        teacher.client.post = post
        return cfg, reference, teacher, binding

    monkeypatch.setattr(pilot, "setup", changed)
    report = pilot.run(setup.args)
    assert report["episodes"][0]["aborted"]
    assert not setup.requests and not robot.commands
