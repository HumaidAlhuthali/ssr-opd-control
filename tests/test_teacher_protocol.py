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
