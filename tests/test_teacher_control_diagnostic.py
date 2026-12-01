"""Teacher audit must preserve the baseline and expose failures before any motion."""

import base64
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

from ssr_opd.config import Config
from ssr_opd.pear import PearTeacher, encode_action
from ssr_opd.types import Observation

SPEC = importlib.util.spec_from_file_location(
    "teacher_control_diagnostic", Path(__file__).parents[1] / "scripts/diagnose_teacher_control.py"
)
diagnostic = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = diagnostic
SPEC.loader.exec_module(diagnostic)


def observation(native=0, limit=3):
    return Observation(np.zeros(7), dict(
        state={"arm": dict(x=0, y=0, z=0, roll=0, pitch=0, yaw=0), "gripper": {"width": 8}},
        instruction="put the black bowl on the plate",
        images=[base64.b64encode(b"agentview").decode(), base64.b64encode(b"wrist").decode()],
        native_steps=native, native_step_limit=limit, motion_outcome="reached",
    ))


def config(tmp_path):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}TASK {instruction}")
    (folder / "environment_prompt.md").write_text("camera orientation")
    return Config(
        environment="pear_libero", pear_root=str(tmp_path), simulator_python="unused",
        teacher_samples=2, teacher_temperature=0.7, teacher_max_tokens=4096,
        handoff={"min_validation_episodes": 10},
    )


def choice(action, finish="stop", index=0):
    return dict(index=index, finish_reason=finish, message=dict(
        content="```json\n" + json.dumps(action) + "\n```", reasoning="private model reasoning",
    ))


def teacher_for(config, handler):
    return PearTeacher(
        config.teacher_url, config.teacher_model, config.pear_root,
        samples=config.teacher_samples, temperature=config.teacher_temperature,
        max_tokens=config.teacher_max_tokens, transport=httpx.MockTransport(handler),
        history_turns=config.teacher_history_turns,
        reasoning_effort=config.teacher_reasoning_effort,
        control_contract=config.teacher_control_contract,
    )


@pytest.mark.parametrize("primary_content", [False, True])
@pytest.mark.parametrize("reasoning_field", ["reasoning", "reasoning_content"])
def test_sanitized_reasoning_only_k2_preserves_raw_http_and_choice_sources(
    tmp_path, primary_content, reasoning_field,
):
    """Structure from raw SHA d8adb948488e96fc63e1c5fb69040ff28986e11c214b988a1293928acd7d6678.

    The fixture removes every original reasoning paragraph; it is not run evidence.
    """
    fixture = Path(__file__).parent / "fixtures/pear_null_content_reasoning.json"
    body = json.loads(fixture.read_text())
    if reasoning_field == "reasoning_content":
        message = body["choices"][0]["message"]
        message["reasoning_content"] = message.pop("reasoning")
    expected = np.zeros((2, 7), dtype=np.float32)
    expected[:, -1] = -.125
    sources = [reasoning_field, "content"]
    if primary_content:
        action = encode_action(np.array([.2, 0, 0, 0, 0, 0, 1], dtype=np.float32))
        body["choices"][0]["message"]["content"] = "```json\n" + json.dumps(action) + "\n```"
        expected[0] = [.2, 0, 0, 0, 0, 0, 1]
        sources[0] = "content"
    cfg = config(tmp_path)
    teacher = teacher_for(cfg, lambda _: httpx.Response(200, json=body))
    turn = tmp_path / "turn"
    turn.mkdir()
    try:
        actions, returned = diagnostic.request_actions(teacher, dict(n=2), turn)
    finally:
        teacher.close()
    np.testing.assert_array_equal(actions, expected)
    assert returned == body == json.loads((turn / "response.txt").read_text())
    assert json.loads((turn / "action-parsing.json").read_text()) == dict(
        version=diagnostic.PEAR_ACTION_PARSING_VERSION, choice_sources=sources,
    )


@pytest.mark.parametrize("fault", ["truncated", "trailing_text", "malformed_primary"])
def test_one_bad_choice_rejects_entire_reasoning_fallback_k2(tmp_path, fault):
    fixture = Path(__file__).parent / "fixtures/pear_null_content_reasoning.json"
    body = json.loads(fixture.read_text())
    if fault == "truncated":
        body["choices"][0]["finish_reason"] = "length"
    elif fault == "trailing_text":
        body["choices"][0]["message"]["reasoning"] += "\nUnfinished continuation."
    else:
        body["choices"][0]["message"]["content"] = "No usable action."
    cfg = config(tmp_path)
    teacher = teacher_for(cfg, lambda _: httpx.Response(200, json=body))
    turn = tmp_path / "turn"
    turn.mkdir()
    try:
        with pytest.raises(ValueError):
            diagnostic.request_actions(teacher, dict(n=2), turn)
    finally:
        teacher.close()
    assert json.loads((turn / "response.txt").read_text()) == body
    assert not (turn / "action-parsing.json").exists()


def test_current_payload_exactly_matches_existing_adapter(tmp_path):
    cfg = config(tmp_path)
    captured = []

    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [choice(encode_action(np.zeros(7)))] * 2})

    teacher = teacher_for(cfg, handler)
    try:
        teacher.label(observation())
        settings = diagnostic.Settings()
        actual = diagnostic.make_payload(
            teacher, observation(), settings, settings.request_parameters(cfg),
            diagnostic.ExecutionHistory(),
        )
    finally:
        teacher.close()
    assert actual == captured[0]
    assert "chat_template_kwargs" not in actual
    with pytest.raises(ValueError, match="preserve"):
        diagnostic.Settings(temperature=1.0).request_parameters(cfg)


@pytest.mark.parametrize("variant", ["current", "current-history"])
@pytest.mark.parametrize("effort", [None, "low", "medium", "xhigh"])
@pytest.mark.parametrize("control_contract", [False, True])
def test_current_variants_derive_exact_configured_reasoning_payload(
    tmp_path, variant, effort, control_contract,
):
    from ssr_opd.teacher_control_contract import CONTROL_CONTRACT_TEXT

    cfg = config(tmp_path)
    cfg.teacher_reasoning_effort = effort
    cfg.teacher_history_turns = 4 if variant == "current-history" else 0
    cfg.teacher_control_contract = control_contract
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [choice(encode_action(np.zeros(7)))] * 2})

    teacher = teacher_for(cfg, handler)
    history = diagnostic.ExecutionHistory()
    before, current = observation(0), observation(1)
    history.record(before, encode_action(np.zeros(7)), current,
                   actor="student", done=False, success=False)
    current.context["executed_history"] = dict(omitted_earlier_turns=0, turns=history.records)
    settings = diagnostic.Settings(variant=variant)
    parameters = settings.request_parameters(cfg)
    try:
        teacher.label(current)
        expected = diagnostic.make_payload(teacher, current, settings, parameters, history)
        assert calls == [expected]
        assert expected["messages"][-1]["content"][0]["text"].count(CONTROL_CONTRACT_TEXT) == (
            1 if control_contract else 0
        )
        if effort is None:
            assert "chat_template_kwargs" not in expected
        else:
            assert expected["chat_template_kwargs"] == {"reasoning_effort": effort}
        assert (expected["n"], expected["temperature"], expected["max_tokens"]) == (2, .7, 4096)
        with pytest.raises(ValueError, match="preserve"):
            diagnostic.Settings(variant=variant, reasoning_effort="medium").request_parameters(cfg)
    finally:
        teacher.close()


@pytest.mark.parametrize("variant", ["explicit", "text-history"])
def test_explicit_variants_keep_selected_effort_or_existing_xhigh_default(tmp_path, variant):
    cfg = config(tmp_path)
    cfg.teacher_reasoning_effort = "low"
    default = diagnostic.Settings(variant=variant).request_parameters(cfg)
    selected = diagnostic.Settings(variant=variant, reasoning_effort="medium").request_parameters(
        cfg,
    )
    assert default["chat_template_kwargs"] == dict(
        enable_thinking=True, preserve_thinking=True, reasoning_effort="xhigh",
    )
    assert selected["chat_template_kwargs"]["reasoning_effort"] == "medium"


def test_explicit_sampling_and_text_history_are_controlled_independently(tmp_path):
    cfg = config(tmp_path)
    explicit = diagnostic.Settings(variant="explicit", reasoning_effort="low", samples=1)
    history_settings = diagnostic.Settings(
        variant="text-history", reasoning_effort="low", samples=1,
    )
    parameters = explicit.request_parameters(cfg)
    assert parameters == history_settings.request_parameters(cfg)
    assert parameters["top_p"] == 0.95 and parameters["top_k"] == -1
    assert parameters["temperature"] == 1.0
    assert parameters["chat_template_kwargs"] == dict(
        enable_thinking=True, preserve_thinking=True, reasoning_effort="low",
    )


def test_current_history_changes_only_actual_executed_history(tmp_path):
    cfg = config(tmp_path)
    teacher = teacher_for(cfg, lambda _: pytest.fail("No network calls expected"))
    settings = diagnostic.Settings(variant="current-history")
    current = diagnostic.Settings()
    params = settings.request_parameters(cfg)
    assert params == current.request_parameters(cfg)
    history = diagnostic.ExecutionHistory()
    try:
        baseline = diagnostic.make_payload(teacher, observation(), current, params, history)
        empty_history = diagnostic.make_payload(teacher, observation(), settings, params, history)
        assert empty_history == baseline
        history.record(observation(), encode_action(np.array([0, 0, 0, 0, 0, 0, -1])),
                       observation(1), actor="teacher", done=False, success=False)
        baseline = diagnostic.make_payload(teacher, observation(1), current, params, history)
        payload = diagnostic.make_payload(teacher, observation(1), settings, params, history)
        assert "Actual executed trajectory history" in payload["messages"][-1]["content"][0]["text"]
        payload["messages"][-1]["content"][0] = baseline["messages"][-1]["content"][0]
        assert payload == baseline
        with pytest.raises(ValueError, match="preserve"):
            diagnostic.Settings(variant="current-history", samples=1).request_parameters(cfg)
    finally:
        teacher.close()


@pytest.mark.parametrize("variant", ["current", "current-history", "explicit", "text-history"])
def test_action_purpose_changes_only_sample_count_and_labels_keep_configured_k(tmp_path, variant):
    cfg = config(tmp_path)
    cfg.teacher_reasoning_effort = "medium"
    settings = diagnostic.Settings(variant=variant)
    labels = settings.request_parameters(cfg)
    actions = settings.request_parameters(cfg, purpose="action")
    assert labels["n"] == cfg.teacher_samples == 2
    assert actions == {**labels, "n": 1}
    explicit_one = diagnostic.Settings(variant=variant, samples=1)
    assert explicit_one.request_parameters(cfg, purpose="action") == actions
    with pytest.raises(ValueError, match="action requests require samples=1"):
        diagnostic.Settings(variant=variant, samples=2).request_parameters(cfg, purpose="action")


def test_current_action_payload_matches_single_action_adapter_exactly(tmp_path):
    cfg = config(tmp_path)
    cfg.teacher_reasoning_effort = "medium"
    cfg.teacher_control_contract = True
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [choice(encode_action(np.zeros(7)))]})

    teacher = teacher_for(cfg, handler)
    settings = diagnostic.Settings()
    try:
        teacher.act(observation())
        expected = diagnostic.make_payload(
            teacher, observation(), settings, settings.request_parameters(cfg, purpose="action"),
            diagnostic.ExecutionHistory(),
        )
    finally:
        teacher.close()
    assert requests == [expected]
    assert expected["n"] == 1 and cfg.teacher_samples == 2


def test_history_contains_only_committed_execution_and_only_two_current_images(tmp_path):
    cfg = config(tmp_path)
    teacher = teacher_for(cfg, lambda _: pytest.fail("No network calls expected"))
    settings = diagnostic.Settings(variant="text-history", history_turns=1)
    history = diagnostic.ExecutionHistory()
    # These are the commands actually executed after clipping, not sampled alternatives.
    first = encode_action(np.array([8, 0, 0, 0, 0, 0, 1]))
    second = encode_action(np.array([0, 0.2, 0, 0, 0, 0, 0]))
    history.record(observation(), first, observation(1), actor="teacher", done=False, success=False)
    history.record(
        observation(1), second, observation(2), actor="student", done=False, success=False,
    )
    second["arm"]["y"] = 999  # Committed history owns a copy.
    try:
        payload = diagnostic.make_payload(
            teacher, observation(2), settings, settings.request_parameters(cfg), history,
        )
    finally:
        teacher.close()
    content = payload["messages"][-1]["content"]
    text = content[0]["text"]
    ledger = json.loads(text.split("current state and camera frames.\n")[1])
    assert ledger["omitted_earlier_turns"] == 1
    assert ledger["turns"][0]["actor"] == "student"
    assert ledger["turns"][0]["executed_action"]["arm"]["y"] == pytest.approx(4)
    assert sum(part["type"] == "image_url" for part in content) == 2
    assert "reasoning omitted" in text


class FakeEnv:
    def __init__(self, *, done=True, success=False, native=3):
        self.steps = []
        self.done, self.success, self.native = done, success, native

    def reset(self, _trial):
        return observation()

    def step(self, action):
        self.steps.append(action.copy())
        return observation(self.native), self.done, self.success


def episode(tmp_path, handler, env, max_actions=1):
    cfg = config(tmp_path)
    settings = diagnostic.Settings()
    output = tmp_path / "audit"
    output.mkdir()
    teacher = teacher_for(cfg, handler)
    try:
        result = diagnostic.evaluate_trial(
            env, teacher, 0, cfg, settings,
            settings.request_parameters(cfg, purpose="action"), output,
            max_actions, np.random.default_rng(1),
        )
    finally:
        teacher.close()
    return result, output / "trial-0/turn-000"


@pytest.mark.parametrize("fault", ["length", "invalid", "count", "http"])
def test_failed_generation_never_moves_and_raw_response_is_retained(tmp_path, fault):
    calls = []

    def handler(request):
        calls.append(request)
        if fault == "http":
            return httpx.Response(400, text="maximum context length exceeded")
        assert json.loads(request.content)["n"] == 1
        choices = [choice(encode_action(np.zeros(7)))]
        if fault == "length":
            choices[-1] = choice(encode_action(np.zeros(7)), finish="length")
        elif fault == "invalid":
            choices[-1] = choice({})
        elif fault == "count":
            choices.pop()
        return httpx.Response(200, json={"choices": choices})

    env = FakeEnv()
    result, turn = episode(tmp_path, handler, env)
    assert result["aborted"] and not result["completed"] and not result["success"]
    assert result["executed_actions"] == 0 and env.steps == []
    assert len(calls) == 1  # No silent retries or sample filtering.
    assert (turn / "response.txt").is_file() and (turn / "error.json").is_file()


def test_clipping_and_full_native_failure_are_visible(tmp_path):
    macro = encode_action(np.zeros(7))
    macro["arm"]["x"] = 30
    env = FakeEnv()
    result, turn = episode(
        tmp_path, lambda _: httpx.Response(200, json={"choices": [choice(macro)]}), env,
    )
    assert result["completed"] and not result["success"] and not result["aborted"]
    assert result["native_steps"] == result["native_step_limit"] == 3
    decision = json.loads((turn / "action.json").read_text())
    assert decision["requested_macro"]["arm"]["x"] == pytest.approx(30)
    assert decision["executed_macro"]["arm"]["x"] == pytest.approx(20)
    assert decision["clipped_component_indices"] == [0] and decision["action_executed"]
    request = json.loads((turn / "request.json").read_text())
    assert request["n"] == 1
    assert decision["selected_choice_position"] == 0
    artifact = request["messages"][-1]["content"][2]["image_url"]
    assert (tmp_path / "audit" / artifact["path"]).read_bytes() == b"agentview"
    assert "private model reasoning" in (turn / "response.txt").read_text()


def test_simulator_timeout_does_not_claim_the_submitted_action_was_unexecuted(tmp_path):
    class TimedOutEnv(FakeEnv):
        def step(self, _action):
            raise TimeoutError("simulator reply lost")

    result, turn = episode(
        tmp_path, lambda _: httpx.Response(
            200, json={"choices": [choice(encode_action(np.zeros(7)))]},
        ), TimedOutEnv(),
    )
    decision = json.loads((turn / "action.json").read_text())
    assert result["aborted"] and result["execution_uncertain"]
    assert decision["action_executed"] is None
    assert decision["execution_status"] == "submitted_awaiting_confirmation"


@pytest.mark.parametrize(
    "env,expected", [
        (FakeEnv(done=False, native=1), "diagnostic_action_limit"),
        (FakeEnv(done=True, native=1), "diagnostic_error"),
        (FakeEnv(done=True, success=True, native=1), "success"),
    ],
)
def test_action_cap_is_not_counted_as_native_completion(tmp_path, env, expected):
    result, _ = episode(
        tmp_path, lambda _: httpx.Response(
            200, json={"choices": [choice(encode_action(np.zeros(7)))]},
        ), env,
    )
    assert result["termination_reason"] == expected
    assert result["completed"] == (expected == "success")
    assert result["truncated"] == (expected == "diagnostic_action_limit")


@pytest.mark.parametrize("trials", [[30], [40], [0, 0], [0, 1, 2, 3], []])
def test_only_one_to_three_training_trials_before_any_resource_start(tmp_path, monkeypatch, trials):
    cfg = config(tmp_path)
    monkeypatch.setattr(diagnostic, "PearTeacher", lambda *a, **k: pytest.fail("Teacher started"))
    output = tmp_path / "forbidden"
    with pytest.raises(ValueError, match="training trials"):
        diagnostic.run(cfg, diagnostic.Settings(), output, trials)
    assert not output.exists()


def test_startup_failure_is_preserved_in_summary_without_opening_simulator(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    teacher = teacher_for(cfg, lambda _: httpx.Response(503, text="teacher unavailable"))
    monkeypatch.setattr(diagnostic, "PearTeacher", lambda *a, **k: teacher)
    monkeypatch.setattr(diagnostic, "source_hashes", lambda _: {"test": "fixed"})
    monkeypatch.setattr(diagnostic, "PearLibero", lambda *a, **k: pytest.fail("Simulator opened"))
    output = tmp_path / "startup-failure"
    with pytest.raises(httpx.HTTPStatusError):
        diagnostic.run(cfg, diagnostic.Settings(), output, [0])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["run_error"]["type"] == "HTTPStatusError"
    assert summary["successes"] == summary["completed_episodes"] == 0
    assert summary["training_updates"] == 0 and teacher.client.is_closed
