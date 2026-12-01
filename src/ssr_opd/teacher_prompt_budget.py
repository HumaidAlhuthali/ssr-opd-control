"""Offline, pinned PEAR multimodal token counting; no model weights or HTTP.

Run the counter with the teacher's dedicated Python to avoid learner-side
Transformers version drift. This checks the declared context budget; it does
not attest the active server's settings or replace its request validation.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image

REVISION = "550e58fc944fce57739253a9a880b7615177acc5"
BF16_REVISION = "65176e435e5fa80a059ebfafaf8215e6ad00a83e"
TRANSFORMERS_VERSION = "5.10.4"
ASSET_SHA256 = {
    "config.json": "b046055102e3086b587d5ad767c33c8ae8ebdb4d18d758a1f784d409fb132a06",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "tokenizer_config.json": "792fa3f0cb88b111e54ef3134c873531008c4df471d108da17903426e308aa7b",
    "processor_config.json": "d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1",
    "generation_config.json": "9637f94792e17e82fd83297585089af02f5954039e9fcaf22ab96ad6f5a2b784",
}
BF16_ASSET_SHA256 = {
    **ASSET_SHA256,
    "config.json": "1800260965c8239502dd9cc52258f92c362d204a39897d8ecf6a1c109c273f8f",
}
# AutoProcessor/AutoTokenizer may prefer these sidecars if somebody adds them
# beside the pinned assets. Do not silently count with an unbound override.
UNBOUND_SIDECARS = (
    "preprocessor_config.json", "video_preprocessor_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt", "tokenizer.model",
    "spiece.model", "chat_template.json", "chat_templates",
)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def worker_command(python_executable, snapshot, *, image_limit=4):
    # The module lives beside ssr_opd/types.py. Ordinary script execution adds
    # that directory to sys.path and shadows stdlib types before imports finish.
    # Isolated mode excludes the script directory, cwd, PYTHONPATH and user site
    # while preserving the dedicated interpreter's installed package environment.
    command = [str(python_executable), "-I", "-B", str(Path(__file__).resolve()),
               "--worker", str(snapshot)]
    return command + (["--image-limit", str(image_limit)] if image_limit != 4 else [])


def _assets(snapshot):
    if any((snapshot / name).exists() for name in UNBOUND_SIDECARS):
        raise ValueError("Unbound teacher tokenizer/processor sidecar is not supported")
    expected = BF16_ASSET_SHA256 if snapshot.name == BF16_REVISION else ASSET_SHA256
    hashes = {name: _digest((snapshot / name).read_bytes()) for name in expected}
    if hashes != expected:
        raise ValueError("Pinned teacher tokenizer/processor asset checksum mismatch")
    return hashes


def _decode_images(payload, *, image_limit=4):
    """Decode exact input bytes; never resize, convert, or recompress images."""
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Token counter needs chat messages")
    decoded, hashes = [], []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise ValueError("Unsupported chat content for exact token counting")
        for block in content:
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                continue
            if set(block) != {"type", "image_url"} or block["type"] != "image_url":
                raise ValueError("Only text and original PNG image_url blocks are supported")
            descriptor = block["image_url"]
            prefix = "data:image/png;base64,"
            if (not isinstance(descriptor, dict) or set(descriptor) != {"url"}
                    or not isinstance(descriptor["url"], str)
                    or not descriptor["url"].startswith(prefix)):
                raise ValueError("Token counter requires inline original PNG images")
            raw = base64.b64decode(descriptor["url"][len(prefix):], validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                if (image.format != "PNG" or image.size != (512, 512) or image.mode != "RGB"
                        or getattr(image, "n_frames", 1) != 1):
                    raise ValueError("Token counter requires single-frame 512x512 RGB PNG images")
                image.verify()
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                decoded.append(image.copy())
            hashes.append(_digest(raw))
    if not decoded or len(decoded) % 2 or len(decoded) > image_limit:
        raise ValueError("Exact PEAR prompt requires two current or four transition images, "
                         "or complete camera pairs within an explicit larger image limit")
    return decoded, hashes


def _template_messages(messages):
    """Mirror vLLM 0.28's reasoning aliases before direct HF templating.

    ChatCompletionRequest normalizes legacy ``reasoning_content`` to
    ``reasoning``; chat_utils then gives assistant messages both aliases. The
    pinned PEAR template reads only ``reasoning_content``. A non-null modern
    field wins a conflict, including an empty string, exactly as on the server.
    Keep this conversion separate from the immutable wire-payload checksum.
    """
    messages = copy.deepcopy(messages)
    for message in messages:
        legacy = message.pop("reasoning_content", None)
        if legacy is not None and message.get("reasoning") is None:
            message["reasoning"] = legacy
        reasoning = message.get("reasoning")
        if message.get("role") == "assistant" and reasoning is not None:
            if not isinstance(reasoning, str):
                raise ValueError("Assistant reasoning must be text or null")
            message["reasoning_content"] = reasoning
    return messages


def _count_payload(snapshot, payload, *, image_limit=4):
    """Worker-only CPU path. Lazy imports never instantiate a model."""
    import torch
    import transformers
    from transformers import AutoProcessor

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise ValueError("Teacher token counter requires pinned Transformers "
                         + TRANSFORMERS_VERSION)
    torch.set_num_threads(2)
    assets = _assets(snapshot)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True,
                                              trust_remote_code=False)
    images, image_hashes = _decode_images(payload, image_limit=image_limit)
    messages = _template_messages(payload["messages"])
    image_index = 0
    for message in messages:
        if not isinstance(message["content"], list):
            continue
        for block in message["content"]:
            if block["type"] == "image_url":
                block.clear()
                block.update(type="image", image=images[image_index])
                image_index += 1
    chat = payload.get("chat_template_kwargs", {})
    if not isinstance(chat, dict) or set(chat) - {
        "reasoning_effort", "enable_thinking", "preserve_thinking",
    }:
        raise ValueError("Unsupported chat-template arguments for exact token counting")
    rendered = processor.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True, **chat)
    encoded = processor(text=[rendered], images=images, return_tensors="pt",
                        max_pixels=262144, truncation=False, padding=False)
    if any(value.device.type != "cpu" for value in encoded.values() if torch.is_tensor(value)):
        raise ValueError("Teacher token counting must remain on CPU")
    if encoded["input_ids"].ndim != 2 or encoded["input_ids"].shape[0] != 1:
        raise ValueError("Expected one untruncated teacher prompt")
    grids = encoded["image_grid_thw"].tolist()
    if grids != [[1, 32, 32]] * len(images):
        raise ValueError("Teacher image expansion differs from pinned native-image contract")
    if _assets(snapshot) != assets:
        raise ValueError("Teacher processor assets changed while counting")
    return dict(prompt_tokens=int(encoded["input_ids"].shape[-1]), image_count=len(images),
                image_grid_thw=grids, images_sha256=image_hashes,
                request_sha256=_digest(_json_bytes(payload)),
                rendered_prompt_sha256=_digest(rendered.encode()),
                assets_sha256=assets, transformers_version=transformers.__version__,
                counter_source_sha256=_digest(Path(__file__).read_bytes()),
                generation_requests=0, loaded_model_weights=False, device="cpu")


class LocalPromptBudget:
    def __init__(self, snapshot_path, max_model_len, image_limit=4, python_executable=None):
        if type(max_model_len) is not int or max_model_len < 1:
            raise ValueError("Teacher context limit must be an explicit positive integer")
        if type(image_limit) is not int or not 2 <= image_limit <= 64 or image_limit % 2:
            raise ValueError("Teacher image limit must explicitly be an even number from 2 to 64")
        self.snapshot = Path(snapshot_path).expanduser().resolve()
        if self.snapshot.name not in (REVISION, BF16_REVISION) or not self.snapshot.is_dir():
            raise ValueError("Teacher tokenizer must use a pinned local PEAR snapshot")
        self.python = Path(python_executable or sys.executable).expanduser().absolute()
        if not self.python.is_file() or not os.access(self.python, os.X_OK):
            raise ValueError("Teacher tokenizer Python must be a local executable")
        self.max_model_len, self.image_limit = max_model_len, image_limit
        self._manifest = dict(
            kind="pear-offline-token-budget-v1", snapshot=str(self.snapshot),
            revision=self.snapshot.name,
            model_id="mit-han-lab/Qwen3.8-27B-PEAR" + (
                "-NVFP4" if self.snapshot.name == REVISION else ""),
            python_executable=str(self.python), transformers_version=TRANSFORMERS_VERSION,
            assets_sha256=_assets(self.snapshot),
            counter_source_sha256=_digest(Path(__file__).read_bytes()),
            max_model_len=max_model_len, image_limit=image_limit,
            image_size=[512, 512], image_color_mode="RGB", max_pixels=262144,
            truncation=False, padding=False, local_files_only=True,
        )

    @property
    def manifest(self):
        return copy.deepcopy(self._manifest)

    def validate(self, payload):
        # Snapshot the full request before dispatch, including immutable image bytes.
        payload = copy.deepcopy(payload)
        images, image_hashes = _decode_images(payload, image_limit=max(4, self.image_limit))
        if len(images) > self.image_limit:
            raise ValueError("Teacher request exceeds the declared image limit")
        maximum = payload.get("max_tokens")
        if type(maximum) is not int or maximum < 1 or maximum >= self.max_model_len:
            raise ValueError("Teacher output budget leaves no room for its prompt")
        if (_assets(self.snapshot) != self._manifest["assets_sha256"]
                or _digest(Path(__file__).read_bytes()) != self._manifest["counter_source_sha256"]):
            raise ValueError("Teacher token-counter assets or source changed")
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                           TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                           TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        completed = subprocess.run(
            worker_command(self.python, self.snapshot, image_limit=self.image_limit),
            input=_json_bytes(payload), capture_output=True, timeout=120, check=True,
            env=environment,
        )
        result = json.loads(completed.stdout)
        expected = dict(
            image_count=len(images), images_sha256=image_hashes,
            image_grid_thw=[[1, 32, 32]] * len(images),
            request_sha256=_digest(_json_bytes(payload)),
            assets_sha256=self._manifest["assets_sha256"],
            transformers_version=TRANSFORMERS_VERSION,
            counter_source_sha256=self._manifest["counter_source_sha256"],
            generation_requests=0, loaded_model_weights=False, device="cpu",
        )
        if any(result.get(key) != value for key, value in expected.items()):
            raise ValueError("Teacher token-counter result is not bound to this exact request")
        count = result.get("prompt_tokens")
        if type(count) is not int or count < 1:
            raise ValueError("Teacher token counter returned an invalid prompt count")
        if count + maximum > self.max_model_len:
            raise ValueError("Teacher prompt plus output exceeds the declared context limit")
        if (_assets(self.snapshot) != self._manifest["assets_sha256"]
                or _digest(Path(__file__).read_bytes()) != self._manifest["counter_source_sha256"]):
            raise ValueError("Teacher token-counter assets or source changed while counting")
        return dict(result, max_tokens=maximum, total_token_budget=count + maximum,
                    remaining_context_margin=self.max_model_len - count - maximum,
                    counter_manifest=self.manifest)


if __name__ == "__main__":
    if (len(sys.argv) not in (3, 5) or sys.argv[1] != "--worker"
            or (len(sys.argv) == 5 and sys.argv[3] != "--image-limit")):
        raise SystemExit("Use LocalPromptBudget with the dedicated teacher Python")
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or os.environ.get("HF_HUB_OFFLINE") != "1"
            or os.environ.get("TRANSFORMERS_OFFLINE") != "1"):
        raise SystemExit("Offline CPU-only worker environment is required")
    image_limit = int(sys.argv[4]) if len(sys.argv) == 5 else 4
    if not 2 <= image_limit <= 64 or image_limit % 2:
        raise SystemExit("Invalid image limit")
    print(json.dumps(_count_payload(Path(sys.argv[2]), json.loads(sys.stdin.buffer.read()),
                                    image_limit=image_limit),
                     allow_nan=False))
