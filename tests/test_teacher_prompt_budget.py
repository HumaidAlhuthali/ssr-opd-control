"""Pinned offline counting fails before transport; no model or teacher is queried."""
import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from ssr_opd import teacher_prompt_budget as budget


def image_url(size=(512, 512), mode="RGB", format="PNG"):
    stream = io.BytesIO()
    Image.new(mode, size).save(stream, format=format)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def payload(count=2, maximum=5000):
    return dict(model="pinned", max_tokens=maximum, messages=[
        dict(role="system", content="system"),
        dict(role="user", content=[dict(type="text", text="current state")] + [
            dict(type="image_url", image_url=dict(url=image_url())) for _ in range(count)
        ]),
    ], chat_template_kwargs=dict(reasoning_effort="medium", enable_thinking=True,
                                 preserve_thinking=True))


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    path = tmp_path / budget.REVISION
    path.mkdir()
    hashes = {}
    for name in budget.ASSET_SHA256:
        data = ("fixture:" + name).encode()
        (path / name).write_bytes(data)
        hashes[name] = budget._digest(data)
    monkeypatch.setattr(budget, "ASSET_SHA256", hashes)
    return path


def result_for(counter, request, count=1141):
    images, hashes = budget._decode_images(request)
    return dict(prompt_tokens=count, image_count=len(images), images_sha256=hashes,
                image_grid_thw=[[1, 32, 32]] * len(images),
                request_sha256=budget._digest(budget._json_bytes(request)),
                assets_sha256=counter.manifest["assets_sha256"],
                transformers_version=budget.TRANSFORMERS_VERSION,
                counter_source_sha256=counter.manifest["counter_source_sha256"],
                generation_requests=0, loaded_model_weights=False, device="cpu",
                rendered_prompt_sha256="a" * 64)


@pytest.mark.parametrize("count,expected", [(2, 1141), (4, 1966)])
def test_exact_request_is_counted_offline_without_mutation(snapshot, monkeypatch, count, expected):
    counter = budget.LocalPromptBudget(snapshot, 10240)
    request = payload(count)
    original = budget._json_bytes(request)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert command[0] == sys.executable
        assert command[1:4] == ["-I", "-B", budget.__file__]
        assert command[4:] == ["--worker", str(snapshot)]
        assert kwargs["input"] == original
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert kwargs["env"]["TRANSFORMERS_OFFLINE"] == "1"
        assert kwargs["check"] and kwargs["capture_output"] and kwargs["timeout"] == 120
        return SimpleNamespace(stdout=json.dumps(result_for(counter, request, expected)))

    monkeypatch.setattr(subprocess, "run", run)
    result = counter.validate(request)
    assert len(calls) == 1
    assert budget._json_bytes(request) == original
    assert result["total_token_budget"] == expected + 5000
    assert result["remaining_context_margin"] == 10240 - expected - 5000
    manifest = counter.manifest
    manifest["assets_sha256"].clear()
    assert len(counter.manifest["assets_sha256"]) == 6


@pytest.mark.parametrize("count", [0, 1, 3, 5])
def test_non_native_image_counts_fail_before_worker(snapshot, monkeypatch, count):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("No worker permitted"))
    with pytest.raises(ValueError, match="two current or four"):
        budget.LocalPromptBudget(snapshot, 10240).validate(payload(count))


@pytest.mark.parametrize("url", [
    "https://example.invalid/image.png", "data:image/png;base64,bad!",
    image_url((256, 256)), image_url(mode="RGBA"), image_url(format="JPEG"),
])
def test_non_original_images_fail_before_worker(snapshot, monkeypatch, url):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("No worker permitted"))
    request = payload()
    request["messages"][-1]["content"][-1]["image_url"]["url"] = url
    with pytest.raises((ValueError, OSError)):
        budget.LocalPromptBudget(snapshot, 10240).validate(request)


def test_four_images_cannot_bypass_declared_two_image_server(snapshot, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("No worker permitted"))
    with pytest.raises(ValueError, match="declared image limit"):
        budget.LocalPromptBudget(snapshot, 10240, image_limit=2).validate(payload(4))


@pytest.mark.parametrize("maximum", [True, 0, -1, 10240, 11000])
def test_invalid_output_budget_fails_before_worker(snapshot, monkeypatch, maximum):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("No worker permitted"))
    with pytest.raises(ValueError, match="output budget"):
        budget.LocalPromptBudget(snapshot, 10240).validate(payload(maximum=maximum))


def test_context_boundary_is_exact_and_never_truncated(snapshot, monkeypatch):
    counter = budget.LocalPromptBudget(snapshot, 6141)
    request = payload()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=json.dumps(result_for(counter, request)),
    ))
    assert counter.validate(request)["remaining_context_margin"] == 0
    counter.max_model_len = 6140
    with pytest.raises(ValueError, match="plus output exceeds"):
        counter.validate(request)


def test_rebound_request_or_assets_cannot_reuse_an_unrelated_count(snapshot, monkeypatch):
    counter = budget.LocalPromptBudget(snapshot, 10240)
    request = payload()
    unrelated = result_for(counter, request)
    unrelated["request_sha256"] = "b" * 64
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=json.dumps(unrelated),
    ))
    with pytest.raises(ValueError, match="bound to this exact request"):
        counter.validate(request)
    (snapshot / "tokenizer.json").write_text("mutated after construction")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("No worker permitted"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        counter.validate(request)


def test_worker_failure_is_not_retried_or_approximated(snapshot, monkeypatch):
    calls = []

    def run(*args, **kwargs):
        calls.append(1)
        raise subprocess.CalledProcessError(1, args[0], stderr=b"wrong processor version")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        budget.LocalPromptBudget(snapshot, 10240).validate(payload())
    assert len(calls) == 1


def test_actual_package_path_worker_bootstraps_without_stdlib_shadowing(tmp_path):
    """Execute the real worker path, never a relocated copy or mocked subprocess.

    Deliberately fail its CPU/offline guard after imports, before processor/model
    work. This pinpoints Python startup independently of cached teacher assets.
    """
    package = Path(budget.__file__).parent
    assert (package / "types.py").is_file()  # The real collision that broke the pilot.
    (tmp_path / "types.py").write_text("raise RuntimeError('cwd types shadow was imported')\n")
    (tmp_path / "sitecustomize.py").write_text("raise RuntimeError('user startup hook ran')\n")
    environment = dict(os.environ, PYTHONPATH=str(tmp_path) + os.pathsep + str(package),
                       CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="1")
    completed = subprocess.run(
        budget.worker_command(sys.executable, tmp_path / "unused-snapshot"),
        cwd=tmp_path, env=environment, input=b"{}", capture_output=True, check=False, timeout=20,
    )
    assert completed.returncode == 1
    assert completed.stdout == b""
    assert completed.stderr.decode().strip() == "Offline CPU-only worker environment is required"


def test_worker_uses_exact_cpu_processor_without_truncation_or_model(snapshot, monkeypatch):
    events = []

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            events.append("template")
            assert kwargs == dict(tokenize=False, add_generation_prompt=True,
                                  reasoning_effort="medium", enable_thinking=True,
                                  preserve_thinking=True)
            assert all(block["type"] == "image" for block in messages[-1]["content"][1:])
            return "expanded template"

        def __call__(self, **kwargs):
            events.append("processor")
            assert kwargs["truncation"] is False and kwargs["padding"] is False
            assert kwargs["max_pixels"] == 262144 and kwargs["return_tensors"] == "pt"
            assert len(kwargs["images"]) == 2
            return dict(input_ids=torch.zeros(1, 1141, dtype=torch.long),
                        image_grid_thw=torch.tensor([[1, 32, 32], [1, 32, 32]]))

    def from_pretrained(path, **kwargs):
        assert path == snapshot
        assert kwargs == dict(local_files_only=True, trust_remote_code=False)
        events.append("load processor only")
        return Processor()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        __version__=budget.TRANSFORMERS_VERSION,
        AutoProcessor=SimpleNamespace(from_pretrained=from_pretrained),
    ))
    result = budget._count_payload(snapshot, payload())
    assert result["prompt_tokens"] == 1141 and result["device"] == "cpu"
    assert result["generation_requests"] == 0 and not result["loaded_model_weights"]
    assert events == ["load processor only", "template", "processor"]


def test_worker_rejects_different_transformers_before_loading_processor(snapshot, monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        __version__="other", AutoProcessor=SimpleNamespace(
            from_pretrained=lambda *a, **k: pytest.fail("No processor load allowed")),
    ))
    with pytest.raises(ValueError, match="pinned Transformers"):
        budget._count_payload(snapshot, payload())


@pytest.mark.parametrize("fields,expected", [
    ({"reasoning": "check the prior grasp"}, "check the prior grasp"),
    ({"reasoning_content": "legacy saved thoughts"}, "legacy saved thoughts"),
    ({"reasoning": "modern wins", "reasoning_content": "discard legacy"}, "modern wins"),
    ({"reasoning": "", "reasoning_content": "must not reappear"}, ""),
    ({"reasoning": None, "reasoning_content": "legacy fallback"}, "legacy fallback"),
    ({"reasoning": None, "reasoning_content": None}, ""),
])
def test_worker_counts_saved_reasoning_with_vllm_alias_precedence(
    snapshot, monkeypatch, fields, expected,
):
    """Use the pinned template's assistant branch to expose lost thought tokens.

    Only processor/tokenizer mechanics are stubbed: no weights, network, or GPU.
    The rendered prompt and its counted length must include the canonical
    reasoning; conflicting legacy text must not enter either one.
    """
    from jinja2 import Template

    # Exact reasoning selection/rendering from pinned chat_template.jinja:111–117.
    template = Template(
        "{%- set reasoning_content = '' %}"
        "{%- if message.reasoning_content is string %}"
        "{%- set reasoning_content = message.reasoning_content %}{%- endif %}"
        "{%- set reasoning_content = reasoning_content|trim %}"
        "{{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content"
        " + '\\n</think>\\n\\n' + message.content }}"
    )
    request = payload()
    request["messages"].insert(1, dict(role="assistant", content="action JSON", **fields))
    original = budget._json_bytes(request)
    expected_rendered = "<|im_start|>assistant\n<think>\n" + expected + "\n</think>\n\naction JSON"

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["preserve_thinking"] is True
            rendered = template.render(message=messages[1])
            assert rendered == expected_rendered
            return rendered

        def __call__(self, **kwargs):
            assert kwargs["text"] == [expected_rendered]
            # Deterministic character tokenizer makes every retained thought
            # character affect the count; this is not a PEAR token estimate.
            return dict(input_ids=torch.zeros(1, len(expected_rendered), dtype=torch.long),
                        image_grid_thw=torch.tensor([[1, 32, 32], [1, 32, 32]]))

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        __version__=budget.TRANSFORMERS_VERSION,
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: Processor()),
    ))
    result = budget._count_payload(snapshot, request)
    assert result["prompt_tokens"] == len(expected_rendered)
    assert result["rendered_prompt_sha256"] == budget._digest(expected_rendered.encode())
    assert result["request_sha256"] == budget._digest(original)
    assert budget._json_bytes(request) == original


@pytest.mark.parametrize("reasoning", [False, 7, [], {}])
def test_non_text_assistant_reasoning_cannot_silently_disappear(reasoning):
    with pytest.raises(ValueError, match="reasoning must be text"):
        budget._template_messages([dict(role="assistant", content="answer", reasoning=reasoning)])


def test_pin_mismatch_rejected_at_construction(snapshot):
    (snapshot / "chat_template.jinja").write_text("different template")
    with pytest.raises(ValueError, match="checksum mismatch"):
        budget.LocalPromptBudget(snapshot, 10240)


@pytest.mark.parametrize("sidecar", budget.UNBOUND_SIDECARS)
def test_added_processor_override_cannot_change_counting(snapshot, sidecar):
    (snapshot / sidecar).write_text("unbound override")
    with pytest.raises(ValueError, match="Unbound.*sidecar"):
        budget.LocalPromptBudget(snapshot, 10240)


def test_bf16_snapshot_and_full_history_keep_all_camera_pairs(snapshot, monkeypatch):
    bf16 = snapshot.with_name(budget.BF16_REVISION)
    snapshot.rename(bf16)
    monkeypatch.setattr(budget, "BF16_ASSET_SHA256", budget.ASSET_SHA256.copy())
    counter = budget.LocalPromptBudget(bf16, 65536, image_limit=64)
    assert counter.manifest["model_id"] == "mit-han-lab/Qwen3.8-27B-PEAR"
    assert counter.manifest["revision"] == budget.BF16_REVISION
    request = payload(6, maximum=8192)
    images, hashes = budget._decode_images(request, image_limit=64)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert command[-2:] == ["--image-limit", "64"]
        assert json.loads(kwargs["input"]) == request
        result = dict(prompt_tokens=3000, image_count=len(images), images_sha256=hashes,
                      image_grid_thw=[[1, 32, 32]] * len(images),
                      request_sha256=budget._digest(budget._json_bytes(request)),
                      assets_sha256=counter.manifest["assets_sha256"],
                      transformers_version=budget.TRANSFORMERS_VERSION,
                      counter_source_sha256=counter.manifest["counter_source_sha256"],
                      generation_requests=0, loaded_model_weights=False, device="cpu")
        return SimpleNamespace(stdout=json.dumps(result))

    monkeypatch.setattr(subprocess, "run", run)
    result = counter.validate(request)
    assert result["image_count"] == 6 and result["total_token_budget"] == 11192
    assert len(calls) == 1
    with pytest.raises(ValueError, match="complete camera pairs"):
        counter.validate(payload(65))
    with pytest.raises(ValueError, match="complete camera pairs"):
        budget.LocalPromptBudget(bf16, 65536).validate(request)


def test_bf16_pin_does_not_accept_nvfp4_model_config(snapshot, monkeypatch):
    bf16 = snapshot.with_name(budget.BF16_REVISION)
    snapshot.rename(bf16)
    monkeypatch.setattr(budget, "BF16_ASSET_SHA256", {
        **budget.ASSET_SHA256, "config.json": "a" * 64,
    })
    with pytest.raises(ValueError, match="checksum mismatch"):
        budget.LocalPromptBudget(bf16, 65536, image_limit=64)


@pytest.mark.parametrize("limit", [True, 1, 3, 65, 66, 4.0])
def test_extended_image_limit_must_be_explicit_bounded_pairs(snapshot, limit):
    with pytest.raises(ValueError, match="even number from 2 to 64"):
        budget.LocalPromptBudget(snapshot, 65536, image_limit=limit)
