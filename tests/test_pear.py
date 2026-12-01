import json
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import httpx
import numpy as np
import pytest

from ssr_opd.pear import PearTeacher, decode_action, encode_action
from ssr_opd.types import Observation


def response(action):
    return "reasoning\n```json\n" + json.dumps(action) + "\n```"


def test_action_units_roundtrip_and_execution_bounds():
    value = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7])
    action = encode_action(value)
    assert action["arm"]["x"] == pytest.approx(2)
    assert action["arm"]["roll"] == pytest.approx(-0.4 * np.pi)
    np.testing.assert_allclose(decode_action(response(action)), value, atol=1e-6)
    assert encode_action(np.full(7, 100))["arm"]["x"] == 20


@pytest.mark.parametrize(
    "text", ["no action", "```json\n{}\n```", response({"arm": {}, "gripper": {"width": False}})]
)
def test_rejects_invalid_generated_actions(text):
    with pytest.raises(ValueError):
        decode_action(text)


def test_teacher_requests_multiple_samples_with_images_and_no_argmax(tmp_path):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}TASK {instruction}")
    (folder / "environment_prompt.md").write_text("camera orientation")
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        calls.append(payload)
        assert request.url.path == "/v1/chat/completions"
        choices = [
            dict(finish_reason="stop", message={"content": response(encode_action(np.full(7, v)))})
            for v in [-0.2, 0.3]
        ]
        return httpx.Response(200, json={"choices": choices})

    teacher = PearTeacher(
        "http://localhost/v1",
        "pear",
        str(tmp_path),
        samples=2,
        transport=httpx.MockTransport(handler),
    )
    obs = Observation(
        np.zeros(7), {"instruction": "pick up the cup", "state": {}, "images": ["first", "second"]}
    )
    try:
        target = teacher.label(obs)
    finally:
        teacher.close()
    assert calls[0]["n"] == 2
    assert calls[0]["temperature"] > 0
    assert target.values.shape == (2, 7)
    assert target.values[0, 0] == pytest.approx(-0.2)
    assert target.values[1, 0] == pytest.approx(0.3)


def action_teacher(tmp_path, handler, **kwargs):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}TASK {instruction}")
    (folder / "environment_prompt.md").write_text("camera orientation")
    return PearTeacher("http://localhost/v1", "pear", str(tmp_path), samples=2,
                       transport=httpx.MockTransport(handler), **kwargs)


def test_action_and_labels_share_exact_payload_except_count_and_do_not_clip(tmp_path):
    from ssr_opd.execution_history import ExecutionLedger

    requests = []
    raw = encode_action(np.zeros(7))
    raw["arm"]["x"] = 30

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(200, json={"choices": [dict(
            finish_reason="stop", message={"content": response(raw)},
        )] * payload["n"]})

    before = Observation(np.zeros(7), dict(
        instruction="lift", state=encode_action(np.zeros(7)), images=["first", "second"],
        native_steps=0,
    ))
    after = Observation(np.zeros(7), {**before.context, "native_steps": 1})
    ledger = ExecutionLedger()
    ledger.record(before, encode_action(np.zeros(7)), after,
                  actor="student", done=False, success=False)
    after.context["executed_history"] = ledger.snapshot()
    teacher = action_teacher(tmp_path, handler, history_turns=4, control_contract=True,
                             reasoning_effort="medium")
    try:
        action = teacher.act(after)
        target = teacher.label(after)
        assert teacher.samples == 2
        assert teacher.request_manifest["action_samples"] == 1
        assert teacher.request_manifest["label_samples"] == 2
    finally:
        teacher.close()
    assert action.shape == (7,) and target.values.shape == (2, 7)
    assert action[0] == 1.5  # Shared execution codec, not request decoding, clips this.
    np.testing.assert_array_equal(action, target.values[0])
    assert requests[0] == {**requests[1], "n": 1}
    text = requests[0]["messages"][-1]["content"][0]["text"]
    assert text.count("Actual executed trajectory history") == 1
    assert text.count("Robot control contract:") == 1


@pytest.mark.parametrize("method,count", [("act", 1), ("label", 2)])
@pytest.mark.parametrize("fault", ["length", "invalid", "count"])
def test_action_and_label_failures_never_retry_or_filter(tmp_path, method, count, fault):
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        calls.append(payload)
        assert payload["n"] == count
        choices = [dict(finish_reason="stop", message={
            "content": response(encode_action(np.zeros(7))),
        }) for _ in range(count)]
        if fault == "count":
            choices.pop()
        elif fault == "length":
            choices[-1]["finish_reason"] = "length"
        else:
            choices[-1]["message"]["content"] = "invalid"
        return httpx.Response(200, json={"choices": choices})

    teacher = action_teacher(tmp_path, handler)
    obs = Observation(np.zeros(7), dict(instruction="lift", state={}, images=["a", "b"]))
    try:
        with pytest.raises(ValueError):
            getattr(teacher, method)(obs)
    finally:
        teacher.close()
    assert len(calls) == 1


@pytest.mark.parametrize("method,count", [("act", 1), ("label", 2)])
def test_teacher_read_error_propagates_after_exactly_one_post(tmp_path, method, count):
    requests = []

    def handler(request):
        requests.append(request)
        assert request.method == "POST"
        assert request.headers["connection"] == "close"
        assert json.loads(request.content)["n"] == count
        raise httpx.ReadError("[Errno 32] Broken pipe", request=request)

    teacher = action_teacher(tmp_path, handler)
    observation = Observation(np.zeros(7), dict(instruction="lift", state={}, images=["a", "b"]))
    try:
        with pytest.raises(httpx.ReadError, match="Broken pipe"):
            getattr(teacher, method)(observation)
    finally:
        teacher.close()
    assert len(requests) == 1


def test_teacher_does_not_reuse_completed_http_connections(tmp_path):
    peers = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            peers.append(self.client_address)
            body = json.dumps({"data": [{"id": "pear"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}{instruction}")
    (folder / "environment_prompt.md").write_text("cameras")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    teacher = PearTeacher(
        f"http://127.0.0.1:{server.server_port}/v1", "pear", str(tmp_path), timeout=2,
    )
    try:
        assert teacher.healthcheck() == ["pear"]
        assert teacher.healthcheck() == ["pear"]
    finally:
        teacher.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert len(peers) == 2 and peers[0] != peers[1]
    assert not thread.is_alive()


def test_action_request_does_not_change_concurrent_distributional_sample_count(tmp_path):
    action_started, label_finished = Event(), Event()

    def handler(request):
        payload = json.loads(request.content)
        if payload["n"] == 1:
            action_started.set()
            assert label_finished.wait(5)
        else:
            assert payload["n"] == teacher.samples == 2
            label_finished.set()
        return httpx.Response(200, json={"choices": [dict(finish_reason="stop", message={
            "content": response(encode_action(np.zeros(7))),
        })] * payload["n"]})

    teacher = action_teacher(tmp_path, handler)
    obs = Observation(np.zeros(7), dict(instruction="lift", state={}, images=["a", "b"]))
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            action = executor.submit(teacher.act, obs)
            assert action_started.wait(5)
            target = executor.submit(teacher.label, obs).result(timeout=5)
            assert target.values.shape == (2, 7)
            assert action.result(timeout=5).shape == (7,)
    finally:
        teacher.close()


@pytest.mark.parametrize(
    "metadata",
    [
        {"id": "pear"},
        {
            "id": "pear",
            "metadata": {"revision": "test-revision", "quantization": "nf4", "reasoning": "low"},
        },
    ],
)
def test_teacher_healthcheck_preserves_optional_model_provenance(tmp_path, metadata):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}{instruction}")
    (folder / "environment_prompt.md").write_text("cameras")

    def handler(request):
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "other"}, metadata]})

    teacher = PearTeacher(
        "http://localhost/v1", "pear", str(tmp_path), transport=httpx.MockTransport(handler)
    )
    try:
        assert teacher.healthcheck() == ["other", "pear"]
        assert teacher.manifest == metadata
    finally:
        teacher.close()


def test_optional_reasoning_changes_only_template_effort_and_records_request_provenance(tmp_path):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}TASK {instruction}")
    (folder / "environment_prompt.md").write_text("camera orientation")
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [dict(
            finish_reason="stop", message={"content": response(encode_action(np.zeros(7)))},
        )] * 2})

    obs = Observation(np.zeros(7), dict(instruction="lift", state={}, images=["first", "second"]))
    for effort in (None, "low", "medium", "xhigh"):
        teacher = PearTeacher("http://localhost/v1", "pear", str(tmp_path), samples=2,
                              reasoning_effort=effort, transport=httpx.MockTransport(handler))
        try:
            teacher.label(obs)
            if effort is None:
                assert "chat_template_kwargs" not in calls[-1]
                assert "chat_template_kwargs" not in teacher.request_manifest
            else:
                current = calls[-1].copy()
                assert current.pop("chat_template_kwargs") == {"reasoning_effort": effort}
                assert current == calls[0]
                assert teacher.request_manifest["chat_template_kwargs"] == {
                    "reasoning_effort": effort,
                }
        finally:
            teacher.close()


@pytest.mark.parametrize("invalid", ["high", "invalid", True, 1])
def test_unsupported_reasoning_configuration_fails_before_teacher_setup(tmp_path, invalid):
    from ssr_opd.config import Config

    assert Config().teacher_reasoning_effort is None
    with pytest.raises(ValueError, match="teacher_reasoning_effort"):
        Config(teacher_reasoning_effort=invalid)
    with pytest.raises(ValueError, match="reasoning_effort"):
        PearTeacher("http://localhost/v1", "pear", str(tmp_path), reasoning_effort=invalid)
