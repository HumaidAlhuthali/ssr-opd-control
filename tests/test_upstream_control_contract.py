"""Gripper facts use mocked HTTP and archived observations, never live robotics."""

import copy
import json

import httpx
import numpy as np
import pytest
from test_teacher_control_diagnostic import diagnostic
from test_transition_archive import transition
from test_transition_history import Counter, make_teacher
from test_transition_protocol import config

from ssr_opd import teacher_prompt_budget
from ssr_opd.observation_archive import (
    load_labeled_observation,
    make_teacher_evidence,
    save_labeled_observation,
)
from ssr_opd.pear import encode_action
from ssr_opd.teacher_control_contract import (
    CONTROL_CONTRACT_SCHEMA,
    UPSTREAM_CONTROL_CONTRACT_SCHEMA,
    UPSTREAM_CONTROL_CONTRACT_TEXT,
    UPSTREAM_OBSERVATION_PREFIX,
    UPSTREAM_OBSERVATION_SCHEMA,
    control_contract_suffix,
)
from ssr_opd.teacher_protocol import configured_manifest, protocol_sha256, verify_protocol
from ssr_opd.transition_history import (
    PRIOR_KEY,
    observation_binding,
    transition_messages,
    user_message,
)


def closed_observation():
    observation = transition()
    observation.context["state"]["gripper"]["width"] = 4.2
    observation.context["gripper_command"] = -1.0
    prior = observation.context[PRIOR_KEY]
    prior["executed_action"]["gripper"]["width"] = -5.0
    prior["after_binding"] = observation_binding(observation.context)
    return observation


@pytest.mark.parametrize("mode", ["legacy", "one_transition"])
def test_disabled_upstream_payload_and_manifest_keep_historical_format(tmp_path, mode):
    teacher, _, _ = make_teacher(tmp_path, control_contract=False, action_contract="upstream",
                                  context_mode=mode)
    observation = closed_observation()
    try:
        payload = teacher.build_payload(observation, 2)
        system = "## ENVIRONMENT\n\ncamera orientation\n\nTASK move the robot"
        suffix = "\n\n" + diagnostic.REMINDER
        messages = (transition_messages(observation.context, system, suffix,
                                        allow_unbounded_actions=True)
                    if mode == "one_transition" else
                    [{"role": "system", "content": system},
                     user_message(observation.context, suffix)])
        expected = dict(model="pear", messages=messages, n=2, **teacher.parameters)
        assert json.dumps(payload) == json.dumps(expected)
        assert teacher.request_manifest["schema_version"] == 1
        assert teacher.request_manifest["kind"] == "pear-teacher-request-contract-v1"
        assert "control_contract" not in teacher.request_manifest
        assert UPSTREAM_OBSERVATION_PREFIX not in json.dumps(payload)
    finally:
        teacher.close()


def test_upstream_facts_use_each_observations_own_measured_command(tmp_path, monkeypatch):
    observation = closed_observation()
    before = copy.deepcopy(observation.context)
    teacher, requests, counter = make_teacher(tmp_path, action_contract="upstream",
                                               student_history_mode="one_transition")
    try:
        teacher.act(observation)
        teacher.label(observation)
        assert requests[0] == {**requests[1], "n": 1}
        users = [m for m in requests[0]["messages"] if m["role"] == "user"]
        for message, command in zip(users, (1.0, -1.0), strict=True):
            text = message["content"][0]["text"]
            assert text.endswith(UPSTREAM_OBSERVATION_PREFIX + json.dumps(
                {"gripper_command": command},
            ))
            assert UPSTREAM_CONTROL_CONTRACT_TEXT in text
            assert "clipped to [-20, +20]" not in text
        assert counter.payloads == requests  # Extra facts were counted before POST.
        assert observation.context == before
        manifest = teacher.request_manifest
        assert manifest["schema_version"] == 2
        assert manifest["control_contract"] == UPSTREAM_CONTROL_CONTRACT_SCHEMA
        assert manifest["control_observation_schema"] == UPSTREAM_OBSERVATION_SCHEMA
        monkeypatch.setattr(teacher_prompt_budget, "LocalPromptBudget", lambda *a, **kw: Counter())
        cfg = config(pear_root=str(tmp_path), teacher_model="pear", teacher_samples=2,
                     teacher_control_contract=True, robot_action_contract="upstream",
                     student_encoder="smolvlm", vlm_state_encoding="continuous",
                     vlm_history_mode="one_transition")
        verify_protocol(manifest, configured_manifest(cfg, require_explicit=True))
    finally:
        teacher.close()


@pytest.mark.parametrize("value", [None, True, "-1", float("nan"), float("inf"), -1.1, 1.1])
@pytest.mark.parametrize("method", ["act", "label"])
def test_missing_or_invalid_native_command_stops_before_transport(tmp_path, value, method):
    teacher, requests, _ = make_teacher(tmp_path, action_contract="upstream", context_mode="legacy")
    observation = closed_observation()
    observation.context["gripper_command"] = value
    try:
        with pytest.raises(ValueError, match="measured gripper_command"):
            getattr(teacher, method)(observation)
    finally:
        teacher.close()
    assert requests == []


@pytest.mark.parametrize("mode", ["legacy", "one_transition"])
def test_diagnostic_reconstruction_matches_enabled_adapter(tmp_path, mode):
    teacher, _, _ = make_teacher(tmp_path, action_contract="upstream", context_mode=mode)
    observation = closed_observation()
    try:
        parameters = dict(n=2, **teacher.parameters)
        result = diagnostic.make_payload(
            teacher, observation, diagnostic.Settings(), parameters, diagnostic.ExecutionHistory(),
        )
        assert result == teacher.build_payload(observation, 2)
    finally:
        teacher.close()


@pytest.fixture
def upstream_http_evidence(tmp_path):
    captured = []

    def handler(payload):
        body = dict(id="mock-gripper-request", model="pear", choices=[dict(
            index=index, finish_reason="stop", message=dict(content="```json\n" + json.dumps(
                encode_action(np.array([0, 0, .2 * index, 0, 0, 0, -1]), clip=False),
            ) + "\n```"),
        ) for index in range(payload["n"])])
        response = httpx.Response(200, json=body)
        captured.append((payload, response.content))
        return response

    observation = closed_observation()
    teacher, _, _ = make_teacher(tmp_path, handler, action_contract="upstream")
    try:
        target = teacher.label(observation)
        manifest = teacher.request_manifest
        evidence = make_teacher_evidence(
            "row", observation, *captured[0], {"status_code": 200}, manifest,
            dict(system=teacher.template, environment=teacher.environment), {"variant": "current"},
        )
    finally:
        teacher.close()
    metadata = dict(
        behavior="student", policy_version=0, teacher_model="pear", teacher_samples=2,
        teacher_temperature=.7, teacher_context_mode="one_transition",
        teacher_context_sha256=protocol_sha256(manifest), robot_action_contract="upstream",
        teacher_request_id="mock-gripper-request",
    )
    return observation, target, metadata, evidence


def test_upstream_control_http_archive_roundtrip_keeps_all_samples(
    tmp_path, upstream_http_evidence,
):
    observation, target, metadata, evidence = upstream_http_evidence
    path = tmp_path / "archive"
    save_labeled_observation(path, "row", observation, target, metadata, teacher_evidence=evidence)
    restored, restored_target, restored_metadata = load_labeled_observation(
        path, "row", require_teacher_evidence=True,
    )
    assert restored.context == observation.context
    np.testing.assert_array_equal(restored_target.values, target.values)
    assert restored_metadata == metadata


@pytest.mark.parametrize("fault", ["current_command", "prior_command", "schema", "text_hash",
                                   "observation_schema", "version", "missing_facts"])
def test_forged_control_observations_cannot_be_archived(tmp_path, upstream_http_evidence, fault):
    observation, target, metadata, evidence = upstream_http_evidence
    proof = copy.deepcopy(evidence)
    if fault in ("current_command", "prior_command", "missing_facts"):
        index = -1 if fault != "prior_command" else 1
        part = proof["request"]["messages"][index]["content"][0]
        if fault == "missing_facts":
            part["text"] = part["text"].split(UPSTREAM_OBSERVATION_PREFIX)[0]
        else:
            old, new = ("-1.0", "1.0") if fault == "current_command" else ("1.0", "-1.0")
            part["text"] = part["text"].replace(
                '"gripper_command": ' + old, '"gripper_command": ' + new,
            )
    elif fault == "schema":
        proof["protocol"]["control_contract"] = CONTROL_CONTRACT_SCHEMA
    elif fault == "text_hash":
        proof["protocol"]["control_contract_sha256"] = "0" * 64
    elif fault == "observation_schema":
        proof["protocol"]["control_observation_schema"] = "inferred-object-grasp"
    else:
        proof["protocol"]["schema_version"] = 1
        proof["protocol"]["kind"] = "pear-teacher-request-contract-v1"
    metadata["teacher_context_sha256"] = protocol_sha256(proof["protocol"])
    with pytest.raises(ValueError):
        save_labeled_observation(tmp_path / "archive", "row", observation, target, metadata,
                                 teacher_evidence=proof)
    assert not list((tmp_path / "archive").rglob("*.json"))


def test_upstream_clarification_is_semantic_not_a_task_policy():
    text = control_contract_suffix(True, action_contract="upstream")
    assert "negative fully closes" in text and "exactly zero holds" in text
    assert "nonzero measured gap" in text and "contact" in text
    assert "Neither the actuator command nor the gap proves" in text
    assert all(word not in text for word in ("cream cheese", "basket", "lift", "target pose"))
