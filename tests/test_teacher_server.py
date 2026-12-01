import base64
import io
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest
import torch
from PIL import Image

from ssr_opd.teacher_server import (
    RequestError,
    TransformersTeacher,
    make_handler,
    validate_request,
)


def request(**updates):
    payload = dict(
        model="pear",
        messages=[{"role": "user", "content": "lift"}],
        n=2,
        temperature=0.7,
        max_tokens=4,
    )
    return {**payload, **updates}


@pytest.mark.parametrize(
    "updates",
    [
        {"model": "other"},
        {"n": True},
        {"n": 0},
        {"n": 17},
        {"max_tokens": 0},
        {"max_tokens": 4097},
        {"temperature": float("nan")},
        {"temperature": -1},
        {"stream": True},
        {"stop": "json"},
        {"messages": []},
    ],
)
def test_request_rejects_invalid_or_silently_ignored_options(updates):
    with pytest.raises(RequestError):
        validate_request(request(**updates), "pear")


def test_multimodal_conversion_keeps_camera_order_and_rejects_network_fetches():
    def encoded(color):
        buffer = io.BytesIO()
        Image.new("RGB", (2, 2), color).save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    content = [
        {"type": "text", "text": "[agentview]"},
        {"type": "image_url", "image_url": {"url": encoded("red")}},
        {"type": "text", "text": "[wrist]"},
        {"type": "image_url", "image_url": {"url": encoded("blue")}},
    ]
    result = validate_request(
        request(
            messages=[
                {"role": "system", "content": "robot prompt"},
                {"role": "user", "content": content},
            ]
        ),
        "pear",
    )
    assert result["messages"][0]["content"] == "robot prompt"
    assert result["messages"][1]["content"][1] == {"type": "image"}
    assert [im.getpixel((0, 0)) for im in result["images"]] == [(255, 0, 0), (0, 0, 255)]
    content[1]["image_url"]["url"] = "http://127.0.0.1/private"
    with pytest.raises(RequestError, match="inline PNG/JPEG"):
        validate_request(request(messages=[{"role": "user", "content": content}]), "pear")


def fake_teacher():
    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["reasoning_effort"] == "low"
            assert kwargs["add_generation_prompt"] is True
            return "prompt"

        def __call__(self, **kwargs):
            return Inputs(input_ids=torch.tensor([[10, 11]]))

        def decode(self, tokens, **kwargs):
            return str(tokens.tolist())

    class Model:
        device = torch.device("cpu")
        generation_config = SimpleNamespace(eos_token_id=[99])
        calls = 0

        def generate(self, **kwargs):
            assert "num_return_sequences" not in kwargs
            assert kwargs["temperature"] == 0.7
            assert kwargs["top_k"] == 0
            self.calls += 1
            return torch.tensor([[10, 11, 20, 99 if self.calls == 1 else 20]])

    backend = TransformersTeacher.__new__(TransformersTeacher)
    backend.processor, backend.model = Processor(), Model()
    backend.model_name = "pear"
    backend.manifest = {"id": "pear", "object": "model", "quantization": "nf4"}
    backend.max_context_tokens, backend.max_output_tokens, backend.max_samples = 16, 8, 16
    backend.reasoning_effort, backend.top_p, backend.top_k = "low", 0.95, 0
    backend.lock = threading.Lock()
    return backend


def test_generation_is_sequential_and_preserves_truncation():
    teacher = fake_teacher()
    result = teacher.complete(request())
    assert teacher.model.calls == 2
    assert [c["finish_reason"] for c in result["choices"]] == ["stop", "length"]
    assert result["usage"] == dict(prompt_tokens=2, completion_tokens=4, total_tokens=6)
    teacher.max_context_tokens = 5
    with pytest.raises(RequestError, match="exceeds context limit"):
        teacher.complete(request())
    assert teacher.model.calls == 2  # Oversized inputs are never silently truncated.


def test_http_model_discovery_and_generation_failures_are_not_partial_success():
    teacher = fake_teacher()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(teacher))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}") as client:
            assert client.get("/v1/models").json()["data"][0]["quantization"] == "nf4"
            assert client.post("/v1/chat/completions", json=request(n=0)).status_code == 400
            original_generate = teacher.model.generate

            def fail_on_second(**kwargs):
                if teacher.model.calls:
                    raise RuntimeError("CUDA out of memory")
                return original_generate(**kwargs)

            teacher.model.generate = fail_on_second
            response = client.post("/v1/chat/completions", json=request())
            assert response.status_code == 500
            assert "choices" not in response.json()
            assert response.json()["error"]["type"] == "generation_error"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
