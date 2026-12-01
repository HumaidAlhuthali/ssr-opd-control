"""Ephemeral BF16 PEAR server with a narrow authenticated forwarding endpoint."""

import asyncio
import hmac
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response

MODEL = "mit-han-lab/Qwen3.8-27B-PEAR"
REVISION = "65176e435e5fa80a059ebfafaf8215e6ad00a83e"
SETTINGS = dict(
    revision=REVISION,
    tokenizer=MODEL,
    tokenizer_revision=REVISION,
    served_model_name="pear-bf16-65176e4",
    dtype="bfloat16",
    max_model_len=65536,
    max_num_seqs=1,
    max_num_batched_tokens=2048,
    gpu_memory_utilization=0.85,
    compilation_config={
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1],
        "max_cudagraph_capture_size": 1,
    },
    limit_mm_per_prompt={"image": 64, "video": 0},
    mm_processor_kwargs={"max_pixels": 262144},
    reasoning_parser="qwen3",
    default_chat_template_kwargs={
        "enable_thinking": True,
        "preserve_thinking": True,
        "reasoning_effort": "xhigh",
    },
    override_generation_config={
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": -1,
        "repetition_penalty": 1.0,
    },
    download_dir="/opt/pear-hf",
    host="127.0.0.1",
    port=9000,
)
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
backend = None
gate = asyncio.Semaphore(1)


@app.api_route("/{path:path}", methods=["GET", "POST"])
async def proxy(path: str, request: Request):
    supplied = request.headers.get("authorization", "")
    expected = "Bearer " + os.environ["PEAR_DIAGNOSTIC_KEY"]
    if not hmac.compare_digest(supplied, expected):
        return Response(status_code=401)
    if (request.method, path) not in {
        ("GET", "v1/models"),
        ("POST", "v1/chat/completions"),
        ("GET", "health"),
    }:
        return Response(status_code=404)
    body = bytearray()
    async for part in request.stream():
        body.extend(part)
        if len(body) > 32 * 1024 * 1024:
            return Response(status_code=413)
    if request.method == "POST":
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict):
                return Response(status_code=400)
            if (
                type(payload.get("n")) is not int
                or not 1 <= payload["n"] <= 2
                or type(payload.get("max_tokens")) is not int
                or not 1 <= payload["max_tokens"] <= 8192
                or payload.get("stream", False) is not False
                or payload.get("model") != "pear-bf16-65176e4"
            ):
                return Response(status_code=400)
        except (ValueError, TypeError):
            return Response(status_code=400)
    async with gate:
        try:
            async with httpx.AsyncClient(timeout=650) as client:
                reply = await client.request(
                    request.method,
                    "http://127.0.0.1:9000/" + path,
                    content=bytes(body),
                    headers={"content-type": "application/json"},
                )
                return Response(reply.content, reply.status_code, media_type="application/json")
        except httpx.HTTPError:
            return Response(status_code=503)


if __name__ == "__main__":
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", MODEL]
    for key, value in SETTINGS.items():
        command.extend(
            [
                "--" + key.replace("_", "-"),
                json.dumps(value) if isinstance(value, dict) else str(value),
            ]
        )
    weights = json.loads(Path("/opt/pear-weights.json").read_text())
    manifest = dict(
        model_id=MODEL,
        revision=REVISION,
        max_model_len=65536,
        max_images_per_prompt=64,
        precision="BF16",
        settings=SETTINGS,
        vllm_version=weights["packages"]["vllm"],
        transformers_version=weights["packages"]["transformers"],
        weight_manifest=weights,
        command=command,
        api_authentication="ephemeral_bearer",
    )
    Path("/tmp/pear-server-manifest.json").write_text(json.dumps(manifest, indent=2))
    with open("/tmp/pear-vllm.log", "w") as logfile:
        backend = subprocess.Popen(command, stdout=logfile, stderr=subprocess.STDOUT)

        def stop_if_backend_exits():
            code = backend.wait()
            print(json.dumps({"backend_exited": True, "exit_code": code}), flush=True)
            print(Path("/tmp/pear-vllm.log").read_text()[-12000:], flush=True)
            os._exit(code or 1)

        threading.Thread(target=stop_if_backend_exits, daemon=True).start()
        try:
            uvicorn.run(app, host="0.0.0.0", port=8000, access_log=False)
        finally:
            backend.terminate()
            try:
                backend.wait(timeout=10)
            except subprocess.TimeoutExpired:
                backend.kill()
