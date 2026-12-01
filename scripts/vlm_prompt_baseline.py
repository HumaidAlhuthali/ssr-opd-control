#!/usr/bin/env python3
"""Frozen general-VLM robot baseline: no PEAR labels, action repair, or training.

The model receives the actual robot observations and generic upstream controller
contract. Its own generated macro commands drive the unchanged PEAR controller.
Invalid or truncated answers count as policy failures; they never become zeros.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

MODELS = {
    "HuggingFaceTB/SmolVLM-256M-Instruct": "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct": "4cde9d208e19519c36917aa170fffc7e381aa0ad",
}
PROVENANCE = dict(
    experiment="frozen_general_vlm_prompted_robot_baseline",
    teacher_queries=0, optimizer_updates=0, pear_labels_used=0,
    robot_pretrained_weights=False, qualified_for_handoff=False,
    evaluation_split="TRAIN_diagnostic", action_repair=False,
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def require_time(deadline):
    if not math.isfinite(deadline) or time.time() >= deadline:
        raise TimeoutError("Absolute prompted baseline deadline reached")


def validate_plan(plan):
    if plan.get("mode") not in ("generation_smoke", "closed_loop"):
        raise ValueError("Unknown baseline mode")
    expected_wall = 180 if plan["mode"] == "generation_smoke" else 900
    if plan.get("wall_seconds") != expected_wall:
        raise ValueError("Unreviewed wall bound")
    if any(plan.get(k) is not True for k in (
        "execution_authorized", "model_loading_authorized", "native_execution_authorized",
    )):
        raise ValueError("Missing explicit execution authorization")
    if plan.get("training_authorized") is not False:
        raise ValueError("Prompted baseline cannot train")
    if MODELS.get(plan.get("model_id")) != plan.get("revision"):
        raise ValueError("Unreviewed general VLM")
    if plan.get("evaluation") != dict(suite="libero_object", task_id=1, trial_ids=[0, 1, 3]):
        raise ValueError("Unreviewed task/start selection")
    if plan.get("generation") != dict(
        do_sample=False, num_beams=1, max_new_tokens=768, use_cache=True,
    ):
        raise ValueError("Unreviewed deterministic decoding")
    if plan.get("context_mode") != "one_transition":
        raise ValueError("Exactly one confirmed transition is required")
    if plan.get("max_macros_per_episode") != 60:
        raise ValueError("Unreviewed macro bound")


def verify_inputs(plan):
    validate_plan(plan)
    if sha(__file__) != plan["runner_sha256"]:
        raise ValueError("Baseline runner changed")
    if not plan.get("source_hashes") or not plan.get("model_files"):
        raise ValueError("Exact model/source identities required")
    for path, expected in plan["source_hashes"].items():
        if sha(path) != expected:
            raise ValueError(f"Frozen source changed: {path}")
    root = Path(plan["model_dir"])
    for name, row in plan["model_files"].items():
        if Path(name).name != name:
            raise ValueError("Unsafe model asset name")
        path = root / name
        if path.stat().st_size != row["size"] or sha(path) != row["sha256"]:
            raise ValueError(f"Frozen model asset changed: {name}")
    if "model.safetensors" not in plan["model_files"]:
        raise ValueError("Model weights missing")
    return dict(model_files=plan["model_files"], source_hashes=plan["source_hashes"],
                runner_sha256=sha(__file__))


def build_messages(context, system_template, environment_prompt):
    """Same generic PEAR contract, without PEAR answers or privileged simulator state."""
    from ssr_opd.teacher_control_contract import (
        add_control_observations,
        control_contract_suffix,
    )
    from ssr_opd.transition_history import transition_messages

    system = system_template.replace("{environment}", "## ENVIRONMENT\n\n"
                                     + environment_prompt.strip() + "\n\n")
    system = system.replace("{instruction}", context["instruction"])
    suffix = ("\n\nThe current camera frames follow. End your response with one json block "
              "containing the next action."
              + control_contract_suffix(True, action_contract="upstream"))
    messages = transition_messages(context, system, suffix, allow_unbounded_actions=True)
    add_control_observations(messages, context, enabled=True, action_contract="upstream",
                             context_mode="one_transition")
    return messages


def processor_messages(messages):
    """Translate only the image transport; preserve prompt text and frame order."""
    from PIL import Image

    result, images = [], []
    for message in messages:
        if isinstance(message["content"], str):
            result.append(dict(role=message["role"], content=message["content"]))
            continue
        content = []
        for part in message["content"]:
            if part["type"] == "text":
                content.append(dict(type="text", text=part["text"]))
            elif part["type"] == "image_url":
                prefix = "data:image/png;base64,"
                url = part["image_url"]["url"]
                if not url.startswith(prefix):
                    raise ValueError("Only original inline PNG observations are allowed")
                image = Image.open(io.BytesIO(base64.b64decode(url[len(prefix):], validate=True)))
                images.append(image.convert("RGB"))
                content.append(dict(type="image"))
            else:
                raise ValueError("Unknown message part")
        result.append(dict(role=message["role"], content=content))
    if len(images) not in (2, 4):
        raise ValueError("Expected current cameras and optional preceding cameras")
    return result, images


def parse_generated_action(text, *, finished):
    from ssr_opd.pear import decode_macro_action

    if not finished:
        raise ValueError("Generation reached its token bound without EOS")
    blocks = list(re.finditer(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL))
    if len(blocks) != 1 or text[blocks[0].end():].strip():
        raise ValueError("Expected one terminal fenced JSON action")

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Duplicate action key")
            obj[key] = value
        return obj

    json.loads(blocks[0][1], object_pairs_hook=unique)
    return decode_macro_action(blocks[0][0])


def model_digest(model):
    import torch

    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def generate(model, processor, messages, settings, deadline):
    import torch

    require_time(deadline)
    converted, images = processor_messages(messages)
    prompt = processor.apply_chat_template(converted, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=prompt, images=images, return_tensors="pt").to(model.device)
    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    prompt_tokens = int(inputs["input_ids"].shape[1])
    limit = int(model.config.text_config.max_position_embeddings)
    if prompt_tokens + settings["max_new_tokens"] > limit:
        raise ValueError("Full prompt and reserved completion exceed model context")
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, **settings)
    tokens = output[0, prompt_tokens:].detach().cpu().tolist()
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    finished = bool(tokens and tokens[-1] in eos)
    text = processor.tokenizer.decode(tokens, skip_special_tokens=True)
    return dict(text=text, generated_token_ids=tokens, prompt_tokens=prompt_tokens,
                completion_tokens=len(tokens), finished=finished,
                finish_reason="stop" if finished else "length",
                inference_seconds=time.perf_counter() - started,
                image_count=len(images),
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()), prompt


def run_worker(plan, output, deadline, *, message_builder=None, action_parser=None):
    require_time(deadline)
    frozen = verify_inputs(plan)
    sys.path.insert(0, plan["source_root"])
    import ssr_opd.pear

    expected_module = Path(plan["source_root"]) / "ssr_opd/pear.py"
    if Path(ssr_opd.pear.__file__).absolute() != expected_module.absolute():
        raise ValueError("Imported robot adapter is not the pinned current snapshot")
    save(output / "input-proof.json", frozen)
    occupied = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True, timeout=10,
    ).strip()
    if occupied:
        raise RuntimeError("GPU is already occupied")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from ssr_opd.pear import PearLibero

    torch.manual_seed(7)
    np.random.seed(7)
    processor = AutoProcessor.from_pretrained(plan["model_dir"], local_files_only=True,
                                              trust_remote_code=False)
    processor.image_processor.size = {"longest_edge": 512}
    processor.image_processor.do_image_splitting = False
    model = AutoModelForImageTextToText.from_pretrained(
        plan["model_dir"], local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.float16, attn_implementation="sdpa",
    ).to("cuda").eval()
    model.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    before_hash = model_digest(model)
    save(output / "runtime.json", {
        **PROVENANCE, "model_id": plan["model_id"], "revision": plan["revision"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "model_tensor_sha256_before": before_hash, "torch": torch.__version__,
        "transformers": transformers.__version__, "device": torch.cuda.get_device_name(0),
        "dtype": str(model.dtype), "generation": plan["generation"],
        "image_longest_edge": 512, "image_splitting": False, "context_mode": "one_transition",
    })
    pear_root = Path(plan["pear_root"])
    system = (pear_root / "pear/envs/system_prompt.md").read_text()
    environment_prompt = (pear_root / "pear/envs/libero/environment_prompt.md").read_text()
    results = []
    generations = []
    trials = [0] if plan["mode"] == "generation_smoke" else [0, 1, 3]
    for trial in trials:
        require_time(deadline)
        directory = output / f"trial-{trial:03d}"
        directory.mkdir()
        env = PearLibero(
            str(pear_root), plan["native_python"], suite="libero_object", task_id=1,
            timeout=max(1, deadline - time.time()), backend="persistent",
            record_dir=str(directory / "videos"), teacher_context_mode="one_transition",
            action_contract="upstream",
        )
        original_rpc = env._rpc
        rpc_count = 0

        def audited_rpc(request):
            nonlocal rpc_count
            require_time(deadline)
            env.timeout = max(1, deadline - time.time())
            rpc_dir = directory / "rpc" / f"{rpc_count:03d}"
            save(rpc_dir / "request.json", request)
            reply = original_rpc(request)
            save(rpc_dir / "reply.json", reply)
            rpc_count += 1
            return reply

        env._rpc = audited_rpc
        macro_count, invalid, success, termination = 0, 0, False, None
        try:
            observation = env.reset(trial)
            if observation.context["native_steps"] != 0:
                raise ValueError("Reset contains native actions")
            if observation.context["native_step_limit"] != 280:
                raise ValueError("Unexpected native horizon")
            while termination is None:
                require_time(deadline)
                turn = directory / f"turn-{macro_count:03d}"
                save(turn / "before.json", observation.context)
                messages = (message_builder or build_messages)(
                    observation.context, system, environment_prompt,
                )
                save(turn / "messages.json", messages)
                response, prompt = generate(
                    model, processor, messages, plan["generation"], deadline,
                )
                save(turn / "generation.json", response)
                (turn / "rendered-prompt.txt").write_text(prompt)
                generations.append(response)
                try:
                    action = (action_parser or parse_generated_action)(
                        response["text"], finished=response["finished"],
                    )
                except ValueError as error:
                    invalid += 1
                    termination = "invalid_or_truncated_action"
                    save(turn / "policy-error.json", dict(error=str(error), action_executed=False))
                    break
                save(turn / "requested-macro.json", action)
                if plan["mode"] == "generation_smoke":
                    termination = "generation_smoke_no_action_execution"
                    break
                previous_native = observation.context["native_steps"]
                observation, done, success = env.step_macro_with_actor(action, actor="student")
                macro_count += 1
                save(turn / "after.json", observation.context)
                prior = observation.context["previous_transition"]
                if prior["executed_action"] != action or prior["actor"] != "student":
                    raise ValueError("Executed command differs from requested student action")
                if not previous_native < observation.context["native_steps"] <= 280:
                    raise ValueError("Native action count did not advance within horizon")
                if success:
                    termination = "success"
                elif observation.context["native_steps"] == 280:
                    termination = "native_horizon"
                elif done:
                    raise ValueError("Unexpected environment end before full horizon")
                elif macro_count >= plan["max_macros_per_episode"]:
                    termination = "macro_generation_bound"
                save(output / "progress.json", dict(
                    **PROVENANCE, trial=trial, macros=macro_count,
                    native_steps=observation.context["native_steps"], completed_episodes=results,
                ))
            result = dict(trial_id=trial, split="TRAIN", success=bool(success),
                          native_steps=observation.context["native_steps"], macros=macro_count,
                          invalid_generations=invalid, termination_reason=termination,
                          complete=True, generation_smoke=plan["mode"] == "generation_smoke")
            results.append(result)
            save(directory / "summary.json", result)
            save(output / "progress.json", dict(**PROVENANCE, completed_episodes=results))
        finally:
            env.close()
    after_hash = model_digest(model)
    if after_hash != before_hash or verify_inputs(plan) != frozen:
        raise ValueError("Frozen model/source changed during baseline")
    save(output / "summary.json", {
        **PROVENANCE, "model_id": plan["model_id"], "revision": plan["revision"],
        "mode": plan["mode"], "complete": True, "episodes": results,
        "successes": sum(row["success"] for row in results),
        "generation_attempts": len(generations),
        "invalid_generations": sum(row["invalid_generations"] for row in results),
        "model_tensor_sha256_before": before_hash, "model_tensor_sha256_after": after_hash,
        "median_generation_seconds": float(np.median(
            [x["inference_seconds"] for x in generations],
        )),
        "completion_tokens": sum(x["completion_tokens"] for x in generations),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    })


def cleanup_group(process):
    for signum in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
    process.wait(timeout=3)


def main(*, message_builder=None, action_parser=None, entrypoint=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    validate_plan(plan)
    output = args.output.absolute()
    if args.worker:
        execution = json.loads((output / "execution.json").read_text())
        if execution["plan_sha256"] != sha(args.plan):
            raise ValueError("Plan changed after launch")
        if execution["deadline_epoch"] != execution["started_epoch"] + plan["wall_seconds"]:
            raise ValueError("Absolute deadline changed")
        with (output / "worker-claimed.json").open("x") as f:
            json.dump(dict(pid=os.getpid(), started_epoch=time.time()), f)
        try:
            run_worker(plan, output, execution["deadline_epoch"] - 20,
                       message_builder=message_builder, action_parser=action_parser)
        except BaseException as error:
            save(output / "error.json", dict(**PROVENANCE, error=type(error).__name__,
                                             message=str(error), complete=False))
            raise
        return
    output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    deadline = start + plan["wall_seconds"]
    save(output / "execution.json", dict(**PROVENANCE, started_epoch=start,
                                         deadline_epoch=deadline, plan_sha256=sha(args.plan)))
    save(output / "plan.json", plan)

    def stop(signum, frame):
        raise InterruptedError(f"Supervisor received signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    process, error = None, None
    try:
        with (output / "worker.log").open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, entrypoint or __file__, "--plan", str(args.plan.absolute()),
                 "--output", str(output), "--worker"],
                stdout=log, stderr=log, start_new_session=True,
            )
            code = process.wait(timeout=max(0, deadline - time.time()))
            if code:
                raise RuntimeError(f"Prompted baseline worker exited with {code}")
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        if process is not None:
            cleanup_group(process)
        save(output / "closed.json", dict(
            **PROVENANCE, closed_epoch=time.time(), deadline_epoch=deadline,
            worker_pid=process.pid if process else None,
            worker_exit=process.returncode if process else None, error=error,
        ))


if __name__ == "__main__":
    main()
