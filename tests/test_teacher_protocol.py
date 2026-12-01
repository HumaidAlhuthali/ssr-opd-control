"""Request-contract tests; no real teacher, model weights, or simulator."""

import json
from dataclasses import replace

import httpx
import numpy as np
import pytest

from ssr_opd.config import Config
from ssr_opd.pear import PearTeacher, encode_action
from ssr_opd.teacher_protocol import (
    NEUTRAL_PARAMETERS,
    configured_manifest,
    configured_parameters,
    observed_model_identity,
    sampling_kwargs,
    verify_protocol,
)
from ssr_opd.types import Observation


def explicit_config(**kwargs):
    return Config(
        teacher_reasoning_effort="medium", teacher_top_p=0.95, teacher_top_k=20,
        teacher_repetition_penalty=1.0, teacher_enable_thinking=True,
        teacher_preserve_thinking=True, **kwargs,
    )


def test_legacy_configuration_preserves_omitted_request_fields():
    config = Config(**{"teacher_temperature": 0.7, "teacher_max_tokens": 4096})
    assert configured_parameters(config) == dict(temperature=0.7, max_tokens=4096)
    assert configured_parameters(replace(config, teacher_reasoning_effort="low")) == dict(
        temperature=0.7, max_tokens=4096, chat_template_kwargs={"reasoning_effort": "low"},
    )
    with pytest.raises(ValueError, match="requires explicit"):
        configured_parameters(config, require_explicit=True)


@pytest.mark.parametrize("field,value", [
    ("teacher_top_k", True), ("teacher_top_k", 0), ("teacher_top_k", 2.5),
    ("teacher_top_p", False), ("teacher_top_p", float("nan")), ("teacher_top_p", 1.1),
    ("teacher_repetition_penalty", float("inf")), ("teacher_repetition_penalty", 0),
    ("teacher_enable_thinking", 1), ("teacher_preserve_thinking", "true"),
    ("teacher_max_tokens", True),
])
def test_invalid_explicit_options_fail_before_transport(field, value):
    with pytest.raises(ValueError):
        Config(**{field: value})


def test_top_k_disabled_is_explicit_and_distinct_from_legacy_omission():
    config = replace(explicit_config(), teacher_top_k=-1)
    assert configured_parameters(config, require_explicit=True)["top_k"] == -1


def test_actual_act_and_label_share_complete_bound_protocol(tmp_path):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}TASK {instruction}")
    (folder / "environment_prompt.md").write_text("camera orientation\n")
    config = explicit_config(pear_root=str(tmp_path), teacher_model="pinned-teacher",
                             teacher_samples=2)
    requests = []
    server_defaults = {"top_k": 1, "reasoning_effort": "low"}

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        # A server default change cannot alter these explicitly sent settings.
        assert payload["top_k"] == 20 != server_defaults["top_k"]
        assert payload["chat_template_kwargs"] == dict(
            reasoning_effort="medium", enable_thinking=True, preserve_thinking=True,
        )
        assert all(payload[name] == value for name, value in NEUTRAL_PARAMETERS.items())
        content = "```json\n" + json.dumps(encode_action(np.zeros(7))) + "\n```"
        return httpx.Response(200, json={"choices": [
            {"finish_reason": "stop", "message": {"content": content}}
            for _ in range(payload["n"])
        ]})

    teacher = PearTeacher(
        "http://test/v1", config.teacher_model, config.pear_root,
        samples=config.teacher_samples, temperature=config.teacher_temperature,
        max_tokens=config.teacher_max_tokens, reasoning_effort=config.teacher_reasoning_effort,
        **sampling_kwargs(config), transport=httpx.MockTransport(handler),
    )
    try:
        verify_protocol(teacher.request_manifest,
                        configured_manifest(config, require_explicit=True))
        observation = Observation(
            np.zeros(7), dict(instruction="task", state={}, images=["a", "b"])
        )
        teacher.act(observation)
        server_defaults.update(top_k=7, reasoning_effort="xhigh")
        target = teacher.label(observation)
        assert target.values.shape == (2, 7)
    finally:
        teacher.close()
    assert requests[0].pop("n") == 1
    assert requests[1].pop("n") == 2
    assert requests[0] == requests[1]


def test_discovery_identity_excludes_restart_timestamp_but_is_not_attestation():
    first = dict(id="model", root="revision", max_model_len=10240, created=1)
    second = dict(first, created=2)
    assert observed_model_identity(first) == observed_model_identity(second)
    assert observed_model_identity(first) != observed_model_identity(dict(second, root="other"))


def test_thinking_budget_is_optional_for_legacy_serialization_and_explicit_protocol():
    config = explicit_config()
    legacy = config.to_dict()
    assert "teacher_thinking_token_budget" not in legacy
    assert Config(**json.loads(json.dumps(legacy))).to_dict() == legacy
    assert replace(config, teacher_thinking_token_budget=None).to_dict() == legacy
    assert "thinking_token_budget" not in sampling_kwargs(config)
    expected = dict(temperature=.7, max_tokens=4096, top_p=.95, top_k=20,
                    repetition_penalty=1., chat_template_kwargs=dict(
                        reasoning_effort="medium", enable_thinking=True, preserve_thinking=True),
                    **NEUTRAL_PARAMETERS)
    assert configured_parameters(config, require_explicit=True) == expected
    # Preserve insertion order as well as values in legacy serialized parameters.
    assert json.dumps(configured_parameters(config, require_explicit=True)) == json.dumps(expected)


@pytest.mark.parametrize("budget", [1, 6000, 8191])
def test_thinking_budget_roundtrip_and_actual_control_label_wire_identity(tmp_path, budget):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}TASK {instruction}")
    (folder / "environment_prompt.md").write_text("camera orientation\n")
    config = explicit_config(pear_root=str(tmp_path), teacher_model="pinned-teacher",
                             teacher_samples=2, teacher_max_tokens=8192,
                             teacher_thinking_token_budget=budget)
    serialized = config.to_dict()
    assert serialized["teacher_thinking_token_budget"] == budget
    assert Config(**json.loads(json.dumps(serialized))).to_dict() == serialized
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        assert body["thinking_token_budget"] == budget
        assert body["max_tokens"] == 8192
        assert body["chat_template_kwargs"]["enable_thinking"] is True
        assert "thinking_token_budget" not in body["chat_template_kwargs"]
        content = "```json\n" + json.dumps(encode_action(np.zeros(7))) + "\n```"
        return httpx.Response(200, json={"choices": [
            dict(finish_reason="stop", message=dict(content=content)) for _ in range(body["n"])
        ]})

    teacher = PearTeacher(
        "http://unit/v1", config.teacher_model, config.pear_root,
        samples=2, max_tokens=config.teacher_max_tokens,
        reasoning_effort=config.teacher_reasoning_effort, **sampling_kwargs(config),
        transport=httpx.MockTransport(handler),
    )
    try:
        manifest = configured_manifest(config, require_explicit=True)
        assert manifest["thinking_token_budget"] == budget
        assert teacher.request_manifest == manifest
        observation = Observation(
            np.zeros(7), dict(instruction="task", state={}, images=["a", "b"]),
        )
        assert teacher.act(observation).shape == (7,)
        assert teacher.label(observation).values.shape == (2, 7)
        assert requests[0].pop("n") == 1 and requests[1].pop("n") == 2
        assert requests[0] == requests[1]
        assert teacher.parameters["thinking_token_budget"] == budget
        legacy = configured_manifest(replace(config, teacher_thinking_token_budget=None),
                                     require_explicit=True)
        assert "thinking_token_budget" not in legacy
        assert {key: value for key, value in manifest.items()
                if key != "thinking_token_budget"} == legacy
        with pytest.raises(ValueError, match="differs from validated evidence"):
            verify_protocol(manifest, legacy)
        with pytest.raises(ValueError, match="differs from validated evidence"):
            verify_protocol(legacy, manifest)
    finally:
        teacher.close()


@pytest.mark.parametrize("budget", [True, False, 0, -1, 1.5, "6000", 8192, 8193])
def test_invalid_thinking_budget_fails_before_transport(budget):
    with pytest.raises(ValueError, match="thinking_token_budget"):
        explicit_config(teacher_max_tokens=8192, teacher_thinking_token_budget=budget)


@pytest.mark.parametrize("thinking", [None, False])
def test_thinking_budget_requires_explicit_enabled_thinking(thinking):
    with pytest.raises(ValueError, match="requires teacher_enable_thinking=True"):
        Config(teacher_max_tokens=8192, teacher_thinking_token_budget=6000,
               teacher_enable_thinking=thinking)


def test_one_transition_budget_is_top_level_and_none_preserves_wire_bytes(tmp_path):
    from test_transition_history import make_teacher, png

    observation = Observation(np.zeros(7), dict(
        instruction="task", state=dict(arm=dict(x=0, y=0, z=10, roll=0, pitch=0, yaw=0),
                                       gripper=dict(width=8)),
        images=[png((1, 2, 3)), png((4, 5, 6))], native_steps=0, native_step_limit=280,
        gripper_command=1., robot_episode_id="budget-wire-test", robot_observation_id=0,
        previous_transition=None,
    ))
    legacy, _, _ = make_teacher(tmp_path)
    omitted, _, _ = make_teacher(tmp_path, thinking_token_budget=None)
    bounded, requests, counter = make_teacher(tmp_path, thinking_token_budget=4000)
    try:
        assert json.dumps(legacy.build_payload(observation, 2)) == json.dumps(
            omitted.build_payload(observation, 2))
        assert json.dumps(legacy.request_manifest) == json.dumps(omitted.request_manifest)
        bounded.label(observation)
        assert requests[0] == counter.payloads[0]
        assert requests[0]["max_tokens"] == 5000
        assert requests[0]["thinking_token_budget"] == 4000
        assert bounded.request_manifest["thinking_token_budget"] == 4000
        assert "thinking_token_budget" not in requests[0]["chat_template_kwargs"]
    finally:
        legacy.close()
        omitted.close()
        bounded.close()
