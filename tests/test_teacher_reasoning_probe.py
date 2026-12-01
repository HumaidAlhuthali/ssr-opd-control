import copy
import importlib.util
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from ssr_opd.config import Config
from ssr_opd.pear import encode_action, image_to_base64

SPEC = importlib.util.spec_from_file_location(
    "teacher_reasoning_probe", Path(__file__).parents[1] / "scripts/probe_teacher_reasoning.py",
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    directory = root / "trial-0/turn-005"
    directory.mkdir(parents=True)
    config = Config(teacher_model="archived-model", teacher_samples=7,
                    teacher_temperature=1.2, teacher_max_tokens=12)
    payload = dict(
        model="archived-model", n=2, temperature=.7, max_tokens=4096,
        messages=[dict(role="system", content="Exact original system prompt."),
                  dict(role="user", content=[
                      dict(type="text", text="Exact state and four executed history turns."),
                      *[dict(type="image_url", image_url={
                          "url": "data:image/png;base64," + image_to_base64(
                              Image.new("RGB", (2, 2), color),
                          ),
                      }) for color in ("red", "blue")],
                  ])],
    )
    probe.control.write_json(directory / "request.json", probe.control.audit_request(payload, root))

    def response(gripper, finish="stop"):
        action = np.zeros(7)
        action[-1] = gripper
        return dict(choices=[dict(index=index, finish_reason=finish, message=dict(
            content="```json\n" + json.dumps(encode_action(action)) + "\n```",
            reasoning=f"Original complete reasoning {index}",
        )) for index in range(2)])

    probe.control.write_json(directory / "response.txt", response(-1))
    requests, replies = [], [response(0)]

    def handler(request):
        assert request.method == "POST" and request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=replies[0])

    monkeypatch.setattr(probe.memory, "PearTeacher",
                        lambda *a, **k: pytest.fail("No teacher setup"))
    monkeypatch.setattr(probe.control, "PearLibero", lambda *a, **k: pytest.fail("No simulator"))
    return config, root, payload, requests, replies, httpx.MockTransport(handler)


@pytest.mark.parametrize("effort", ["medium", "high", "xhigh"])
def test_exact_archived_request_changes_only_reasoning_and_posts_once(archive, tmp_path, effort):
    config, root, original, requests, _, transport = archive
    before = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    output = tmp_path / "probe"
    summary = probe.run(config, root, 5, output, effort, transport=transport)
    expected = copy.deepcopy(original)
    expected["chat_template_kwargs"] = {"reasoning_effort": effort}
    assert requests == [expected]
    assert summary["teacher_requests"] == 1
    assert summary["executed_actions"] == summary["simulator_steps"] == 0
    assert summary["training_updates"] == 0
    assert summary["archive_unchanged"] and not summary["long_run_authorized"]
    assert summary["original"]["gripper_modes"] == ["close", "close"]
    assert summary["reasoning_probe"]["gripper_modes"] == ["hold", "hold"]
    assert summary["original"]["samples"][0]["reasoning"] == "Original complete reasoning 0"
    assert (output / "original-response.txt").read_bytes() == before[str(
        root / "trial-0/turn-005/response.txt",
    )]
    assert before == {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    manifest = json.loads((output / "manifest.json").read_text())
    assert len(manifest["archive_files_sha256"]) == 4  # request, response, two images
    assert manifest["changed_fields"] == ["chat_template_kwargs.reasoning_effort"]
    assert (output / "response.txt").exists() and (output / "comparison.json").exists()


def test_existing_template_kwargs_are_preserved_exactly(archive, tmp_path):
    config, root, original, requests, _, transport = archive
    path = root / "trial-0/turn-005/request.json"
    audited = json.loads(path.read_text())
    kwargs = dict(enable_thinking=True, preserve_thinking=True, reasoning_effort="low")
    audited["chat_template_kwargs"] = copy.deepcopy(kwargs)
    probe.control.write_json(path, audited)
    original["chat_template_kwargs"] = kwargs
    probe.run(config, root, 5, tmp_path / "existing", "high", transport=transport)
    original["chat_template_kwargs"]["reasoning_effort"] = "high"
    assert requests == [original]


@pytest.mark.parametrize("invalid", ["image", "n", "model", "image_path"])
def test_invalid_archive_fails_before_any_request(archive, tmp_path, invalid):
    config, root, _, requests, _, transport = archive
    path = root / "trial-0/turn-005/request.json"
    payload = json.loads(path.read_text())
    if invalid == "image":
        image = next((root / "images").glob("*.png"))
        image.write_bytes(image.read_bytes() + b"modified")
    elif invalid == "n":
        payload["n"] = 1
    elif invalid == "model":
        payload["model"] = "other-model"
    else:
        payload["messages"][-1]["content"][1]["image_url"]["path"] = "../../elsewhere.png"
    probe.control.write_json(path, payload)
    with pytest.raises(ValueError):
        probe.run(config, root, 5, tmp_path / "invalid", "high", transport=transport)
    assert requests == []
    summary = json.loads((tmp_path / "invalid/summary.json").read_text())
    assert summary["teacher_requests"] == summary["executed_actions"] == 0


def test_truncation_is_preserved_without_retry_and_archive_remains_unchanged(archive, tmp_path):
    config, root, _, requests, replies, transport = archive
    replies[0]["choices"][0]["finish_reason"] = "length"
    with pytest.raises(ValueError, match="truncated"):
        probe.run(config, root, 5, tmp_path / "truncated", "high", transport=transport)
    assert len(requests) == 1
    assert (tmp_path / "truncated/response.txt").exists()
    summary = json.loads((tmp_path / "truncated/summary.json").read_text())
    assert summary["teacher_requests"] == 1 and summary["archive_unchanged"]
    assert summary["training_updates"] == summary["executed_actions"] == 0


def test_probe_cannot_write_into_original_archive(archive):
    config, root, _, requests, _, transport = archive
    with pytest.raises(ValueError, match="outside"):
        probe.run(config, root, 5, root / "probe", "high", transport=transport)
    assert requests == [] and not (root / "probe").exists()


def test_archived_truncation_is_evidence_not_an_action_target(archive, tmp_path):
    config, root, _, requests, _, transport = archive
    path = root / "trial-0/turn-005/response.txt"
    original = json.loads(path.read_text())
    original["choices"][0]["finish_reason"] = "length"
    original["choices"][0]["message"]["content"] = None
    probe.control.write_json(path, original)
    summary = probe.run(config, root, 5, tmp_path / "failed-original", "medium",
                        transport=transport)
    assert len(requests) == 1
    assert summary["original"]["actions"][0] is None
    assert summary["original"]["gripper_modes"] == [None, "close"]
    assert not summary["original"]["all_samples_complete"]
    assert summary["reasoning_probe"]["all_samples_complete"]
    assert summary["archive_unchanged"] and summary["executed_actions"] == 0


def test_new_comparison_never_accepts_truncated_action():
    body = {"choices": [{"finish_reason": "length", "message": {"content": None}}] * 2}
    with pytest.raises(ValueError, match="finish normally"):
        probe.response_comparison(body)


def test_explicit_larger_budget_changes_only_effort_and_declared_maximum(archive, tmp_path):
    config, root, original, requests, _, transport = archive
    output = tmp_path / "larger-budget"
    summary = probe.run(config, root, 5, output, "xhigh", max_tokens=6000, transport=transport)
    expected = copy.deepcopy(original)
    expected["chat_template_kwargs"] = {"reasoning_effort": "xhigh"}
    expected["max_tokens"] = 6000
    assert requests == [expected]
    assert summary["changed_fields"] == ["chat_template_kwargs.reasoning_effort", "max_tokens"]
    assert summary["max_tokens_override"] == 6000 and summary["teacher_requests"] == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["changed_fields"] == summary["changed_fields"]
    assert summary["archive_unchanged"] and summary["executed_actions"] == 0


@pytest.mark.parametrize("budget", [0, 4095, 4096, 6001, True, 5000.5])
def test_budget_override_must_explicitly_increase_and_remain_bounded(archive, tmp_path, budget):
    config, root, _, requests, _, transport = archive
    with pytest.raises(ValueError, match="increase.*6000"):
        probe.run(config, root, 5, tmp_path / "invalid-budget", "xhigh",
                  max_tokens=budget, transport=transport)
    assert requests == []
