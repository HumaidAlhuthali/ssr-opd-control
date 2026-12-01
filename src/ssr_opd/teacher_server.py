"""Single-GPU PEAR NF4 inference for distributional OPD.

Run in a separate Transformers 5 environment. It deliberately serializes both
requests and samples to bound VRAM usage. There is no fallback teacher and no
partial sample response on a generation failure. Bind to loopback and use SSH
port forwarding for remote access.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import math
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

DEFAULT_MODEL = "mit-han-lab/Qwen3.8-27B-PEAR"
DEFAULT_REVISION = "65176e435e5fa80a059ebfafaf8215e6ad00a83e"
MAX_BODY_BYTES = 16 * 1024 * 1024


class RequestError(ValueError):
    """An invalid or unsupported API request, safe to report as HTTP 400."""


def validate_request(payload, model_name, max_output_tokens=4096, max_samples=16):
    if not isinstance(payload, dict):
        raise RequestError("Expected a JSON object")
    if payload.get("model") != model_name:
        raise RequestError(f"Only model {model_name!r} is served")
    if payload.get("stream", False) is not False:
        raise RequestError("Streaming is not supported")
    n, tokens = payload.get("n", 1), payload.get("max_tokens", max_output_tokens)
    if type(n) is not int or not 1 <= n <= max_samples:
        raise RequestError(f"n must be an integer in [1, {max_samples}]")
    if type(tokens) is not int or not 1 <= tokens <= max_output_tokens:
        raise RequestError(f"max_tokens must be an integer in [1, {max_output_tokens}]")
    temperature = payload.get("temperature", 0.7)
    if (
        type(temperature) not in (int, float)
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise RequestError("temperature must be finite and in [0, 2]")
    # Reject options that would silently change the requested distribution if ignored.
    unsupported = set(payload) - {"model", "messages", "stream", "n", "max_tokens", "temperature"}
    if unsupported:
        raise RequestError(f"Unsupported request options: {sorted(unsupported)}")
    messages, images = prepare_messages(payload.get("messages"))
    return dict(messages=messages, images=images, n=n, max_tokens=tokens, temperature=temperature)


def prepare_messages(messages):
    """Translate OpenAI image_url blocks into Qwen image placeholders and PILs.

    Only inline data URLs are accepted: model clients cannot read server files or
    make the server fetch arbitrary network addresses.
    """
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a nonempty list")
    converted, images = [], []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
            "system",
            "user",
            "assistant",
        ):
            raise RequestError("Each message needs a system, user, or assistant role")
        content = message.get("content")
        if isinstance(content, str):
            converted.append({"role": message["role"], "content": content})
            continue
        if not isinstance(content, list) or not content:
            raise RequestError("Message content must be text or a nonempty block list")
        blocks = []
        for block in content:
            if not isinstance(block, dict):
                raise RequestError("Content blocks must be objects")
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                blocks.append({"type": "text", "text": block["text"]})
            elif block.get("type") == "image_url":
                source = block.get("image_url")
                url = source.get("url") if isinstance(source, dict) else None
                if not isinstance(url, str) or not url.startswith(
                    ("data:image/png;base64,", "data:image/jpeg;base64,")
                ):
                    raise RequestError("Images must be inline PNG/JPEG base64 data URLs")
                try:
                    raw = base64.b64decode(url.split(",", 1)[1], validate=True)
                    with Image.open(io.BytesIO(raw)) as image:
                        if image.width * image.height > 4_000_000:
                            raise RequestError("Image exceeds four million pixels")
                        image.load()
                        images.append(image.convert("RGB"))
                except (ValueError, binascii.Error, OSError, Image.DecompressionBombError) as exc:
                    raise RequestError(f"Invalid image: {exc}") from exc
                if len(images) > 8:
                    raise RequestError("At most eight images are supported")
                blocks.append({"type": "image"})
            else:
                raise RequestError("Only text and image_url content blocks are supported")
        converted.append({"role": message["role"], "content": blocks})
    return converted, images


class TransformersTeacher:
    def __init__(
        self,
        model=DEFAULT_MODEL,
        revision=DEFAULT_REVISION,
        model_name="pear-27b-nf4",
        max_context_tokens=8192,
        max_output_tokens=4096,
        max_samples=16,
        cache_dir=None,
        reasoning_effort="xhigh",
        top_p=0.95,
        top_k=0,
    ):
        # Imports are lazy so request validation and API tests need no CUDA stack.
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("The NF4 PEAR teacher requires a CUDA GPU")
        self.model_name = model_name
        self.max_context_tokens = max_context_tokens
        self.max_output_tokens = max_output_tokens
        self.max_samples = max_samples
        self.reasoning_effort, self.top_p, self.top_k = reasoning_effort, top_p, top_k
        self.manifest = dict(
            id=model_name,
            object="model",
            owned_by="local",
            source_model=model,
            revision=revision,
            quantization="bitsandbytes_nf4_double",
            reasoning_effort=reasoning_effort,
            top_p=top_p,
            top_k=top_k,
            max_context_tokens=max_context_tokens,
            max_output_tokens=max_output_tokens,
            samples_are_sequential=True,
        )
        self.lock = threading.Lock()
        self.processor = AutoProcessor.from_pretrained(
            model, revision=revision, cache_dir=cache_dir, trust_remote_code=False
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model,
            revision=revision,
            cache_dir=cache_dir,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                # Keep the vision stack, output head and sensitive recurrent gates
                # in BF16; quantize the large language-model projections.
                llm_int8_skip_modules=["model.visual", "lm_head", "in_proj_a", "in_proj_b"],
            ),
        ).eval()
        print(
            json.dumps(
                dict(
                    event="teacher_loaded",
                    model=model,
                    revision=revision,
                    served_name=model_name,
                    quantization="nf4",
                    gpu=torch.cuda.get_device_name(0),
                    allocated_bytes=torch.cuda.memory_allocated(0),
                    model_footprint_bytes=self.model.get_memory_footprint(),
                )
            ),
            flush=True,
        )

    def complete(self, payload):
        request = validate_request(
            payload, self.model_name, self.max_output_tokens, self.max_samples
        )
        # The lock includes processor work and all n independent samples.
        with self.lock:
            return self._generate(request)

    def _generate(self, request):
        import torch

        text = self.processor.apply_chat_template(
            request["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            reasoning_effort=self.reasoning_effort,
        )
        inputs = self.processor(
            text=[text], images=request["images"] or None, return_tensors="pt"
        ).to(self.model.device)
        prompt_tokens = inputs["input_ids"].shape[-1]
        if prompt_tokens + request["max_tokens"] > self.max_context_tokens:
            raise RequestError(
                f"Prompt ({prompt_tokens}) + requested output ({request['max_tokens']}) "
                f"exceeds context limit {self.max_context_tokens}"
            )
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        choices, output_tokens = [], 0
        start = time.perf_counter()
        with torch.inference_mode():
            for index in range(request["n"]):
                kwargs = dict(max_new_tokens=request["max_tokens"], use_cache=True)
                if request["temperature"] > 0:
                    kwargs.update(
                        do_sample=True,
                        temperature=request["temperature"],
                        top_p=self.top_p,
                        top_k=self.top_k,
                    )
                else:
                    kwargs.update(do_sample=False)
                # Do not use num_return_sequences: sequential samples keep memory bounded.
                generated = self.model.generate(**inputs, **kwargs)
                tokens = generated[0, prompt_tokens:]
                output_tokens += len(tokens)
                finish = "stop" if len(tokens) and int(tokens[-1]) in eos_ids else "length"
                content = self.processor.decode(tokens, skip_special_tokens=True)
                choices.append(
                    dict(
                        index=index,
                        message=dict(role="assistant", content=content),
                        finish_reason=finish,
                    )
                )
                del generated, tokens
        elapsed = time.perf_counter() - start
        print(
            json.dumps(
                dict(
                    event="completion",
                    samples=len(choices),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=output_tokens,
                    seconds=elapsed,
                )
            ),
            flush=True,
        )
        return dict(
            id="chatcmpl-" + uuid.uuid4().hex,
            object="chat.completion",
            created=int(time.time()),
            model=self.model_name,
            choices=choices,
            usage=dict(
                prompt_tokens=prompt_tokens,
                completion_tokens=output_tokens,
                total_tokens=prompt_tokens + output_tokens,
            ),
        )


def make_handler(backend):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            data = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                self.reply(200, {"object": "list", "data": [backend.manifest]})
            else:
                self.reply(404, {"error": {"message": "Unknown endpoint"}})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.reply(404, {"error": {"message": "Unknown endpoint"}})
                return
            try:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError as exc:
                    raise RequestError("Invalid Content-Length") from exc
                if not 0 < length <= MAX_BODY_BYTES:
                    raise RequestError("Request body is empty or exceeds 16 MiB")
                payload = json.loads(self.rfile.read(length))
                result = backend.complete(payload)
            except (RequestError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                self.reply(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except Exception as exc:
                traceback.print_exc()
                self.reply(500, {"error": {"message": str(exc), "type": "generation_error"}})
            else:
                self.reply(200, result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--model-name", default="pear-27b-nf4")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--cache-dir")
    parser.add_argument(
        "--reasoning-effort", choices=["low", "medium", "high", "xhigh"], default="xhigh"
    )
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=0)
    args = parser.parse_args()
    backend = TransformersTeacher(
        args.model,
        args.revision,
        args.model_name,
        args.max_context_tokens,
        args.max_output_tokens,
        args.max_samples,
        args.cache_dir,
        args.reasoning_effort,
        args.top_p,
        args.top_k,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend))
    print(f"Serving {args.model_name} at http://{args.host}:{args.port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
