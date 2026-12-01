"""One archived-observation teacher query changing reasoning_effort.

Preserves the exact original prompt, two checksum-verified camera images, model,
and sampling fields. An explicit --max-tokens may additionally increase the
generation budget to at most 6000. No healthcheck, simulator, actions, or retry.
"""

from __future__ import annotations

import argparse
import base64
import copy
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx

from ssr_opd.config import Config
from ssr_opd.pear import decode_action

SPEC = importlib.util.spec_from_file_location(
    "_reasoning_probe_memory", Path(__file__).with_name("probe_teacher_memory.py"),
)
memory = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = memory
SPEC.loader.exec_module(memory)
control = memory.control


def restore_request(root, path, hashes):
    """Invert the diagnostic's image audit without rebuilding its text/settings."""
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Request must remain inside the archived diagnostic")
    original = memory.read_json(path, hashes)
    payload = copy.deepcopy(original)
    image_count = 0
    for message in payload["messages"]:
        if not isinstance(message["content"], list):
            continue
        for part in message["content"]:
            if part.get("type") != "image_url":
                continue
            descriptor = part["image_url"]
            if not isinstance(descriptor, dict) or set(descriptor) != {"path", "sha256"}:
                raise ValueError("Expected a checksum-addressed archived image")
            sha = descriptor["sha256"]
            if not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{64}", sha) is None:
                raise ValueError("Invalid archived image checksum")
            relative = f"images/{sha}.png"
            image = root / relative
            if descriptor["path"] != relative or image.is_symlink() or (
                not image.resolve().is_relative_to(root)
            ):
                raise ValueError("Image path must match its in-archive content address")
            raw = image.read_bytes()
            if control.digest(image) != sha:
                raise ValueError("Archived image checksum mismatch")
            hashes[str(image)] = sha
            part["image_url"] = {"url": "data:image/png;base64," + base64.b64encode(raw).decode()}
            image_count += 1
    if image_count != 2:
        raise ValueError("Exactly two archived camera images are required")
    if type(payload.get("n")) is not int or payload["n"] != 2:
        raise ValueError("Reasoning probe requires original n=2 unchanged")
    return original, payload


def response_comparison(body, *, allow_archived_truncation=False):
    choices = body["choices"]
    if len(choices) != 2 or any(
        choice.get("finish_reason") != "stop"
        and not (allow_archived_truncation and choice.get("finish_reason") == "length")
        for choice in choices
    ):
        raise ValueError("Comparison samples must both finish normally")
    # An archived failed generation is valid evidence for a budget/effort probe,
    # but never an action target. New responses still require two complete actions.
    actions = [decode_action(choice["message"]["content"])
               if choice.get("finish_reason") == "stop" else None for choice in choices]
    return dict(
        actions=[action.tolist() if action is not None else None for action in actions],
        gripper_modes=[memory.modes(action[None, :])[0] if action is not None else None
                       for action in actions],
        all_samples_complete=all(action is not None for action in actions),
        # Full responses are retained separately, including all other server fields.
        samples=[dict(
            index=choice.get("index", index), content=choice["message"]["content"],
            finish_reason=choice.get("finish_reason"),
            reasoning=choice["message"].get("reasoning"),
            reasoning_content=choice["message"].get("reasoning_content"),
        ) for index, choice in enumerate(choices)],
    )


def prepare(config, root, turn, output, effort, hashes, max_tokens=None):
    if effort not in ("medium", "high", "xhigh"):
        raise ValueError("reasoning_effort must be medium, high, or xhigh")
    if type(turn) is not int or not 0 <= turn <= 219:
        raise ValueError("Choose an archived turn in [0, 219]")
    directory = root / "trial-0" / f"turn-{turn:03d}"
    original, payload = restore_request(root, directory / "request.json", hashes)
    if payload["model"] != config.teacher_model:
        raise ValueError("Configured served model differs from original request")
    original_payload = copy.deepcopy(payload)
    if max_tokens is not None:
        original_budget = payload.get("max_tokens")
        if (
            type(max_tokens) is not int or type(original_budget) is not int
            or not 0 < original_budget < max_tokens <= 6000
        ):
            raise ValueError("Explicit max_tokens must increase the original budget, at most 6000")
        payload["max_tokens"] = max_tokens
    kwargs = payload.setdefault("chat_template_kwargs", {})
    if not isinstance(kwargs, dict):
        raise ValueError("Archived chat_template_kwargs must be a JSON object")
    kwargs["reasoning_effort"] = effort
    comparison = copy.deepcopy(payload)
    if "chat_template_kwargs" in original_payload:
        comparison["chat_template_kwargs"] = original_payload["chat_template_kwargs"]
    else:
        del comparison["chat_template_kwargs"]
    if max_tokens is not None:
        comparison["max_tokens"] = original_payload["max_tokens"]
    if comparison != original_payload:
        raise ValueError("Reasoning probe changed another request field")
    response_path = directory / "response.txt"
    if response_path.is_symlink() or not response_path.resolve().is_relative_to(root):
        raise ValueError("Response must remain inside the archived diagnostic")
    body = memory.read_json(response_path, hashes)
    original_comparison = response_comparison(body, allow_archived_truncation=True)
    if control.audit_request(original_payload, output) != original:
        raise ValueError("Archived request did not reconstruct exactly")
    (output / "original-response.txt").write_bytes(response_path.read_bytes())
    control.write_json(output / "original-request.json", original)
    control.write_json(output / "request.json", control.audit_request(payload, output))
    return payload, original_comparison


def run(config, archive, turn, output, reasoning_effort, *, max_tokens=None, transport=None):
    root, output = Path(archive).resolve(), Path(output).resolve()
    if output == root or output.is_relative_to(root):
        raise ValueError("Probe output must be outside the original archive")
    if output.exists():
        raise FileExistsError("Use a new reasoning-probe output directory")
    output.mkdir(parents=True)
    hashes, error = {}, None
    summary = dict(
        kind="same_observation_reasoning_effort_probe", trial_id=0, turn=turn,
        reasoning_effort=reasoning_effort, teacher_requests=0, executed_actions=0,
        max_tokens_override=max_tokens,
        changed_fields=["chat_template_kwargs.reasoning_effort"]
        + (["max_tokens"] if max_tokens is not None else []),
        simulator_steps=0, training_updates=0, long_run_authorized=False,
        archive_unchanged=None,
        archive_unchanged_scope="consumed original request, response, and two camera images",
        limitation="One stochastic paired reasoning probe does not establish task success",
    )
    try:
        payload, original = prepare(
            config, root, turn, output, reasoning_effort, hashes, max_tokens,
        )
        control.write_json(output / "manifest.json", dict(
            schema_version=1, archive=str(root), archive_files_sha256=hashes,
            source_hashes={name: dict(path=str(path.resolve()), sha256=control.digest(path))
                           for name, path in {
                               "reasoning_probe": Path(__file__),
                               "memory_probe": Path(memory.__file__),
                               "teacher_control": Path(control.__file__),
                               "pear_codec": Path(sys.modules[decode_action.__module__].__file__),
                           }.items()},
            changed_fields=summary["changed_fields"], max_tokens_override=max_tokens,
            reasoning_effort=reasoning_effort, original_request_verified=True,
            original_image_checksums_verified=True,
            request_parameters={key: value for key, value in payload.items() if key != "messages"},
        ))
        summary["original"] = original
        control.write_json(output / "comparison.json", dict(original=original))
        headers = {}
        if os.environ.get("PEAR_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["PEAR_API_KEY"]
        with httpx.Client(
            base_url=config.teacher_url.rstrip("/") + "/", headers=headers,
            timeout=config.teacher_timeout_seconds, transport=transport,
        ) as client:
            summary["teacher_requests"] = 1
            _, body = control.request_actions(SimpleNamespace(client=client), payload, output)
        summary["reasoning_probe"] = response_comparison(body)
        control.write_json(output / "comparison.json", dict(
            original=original, reasoning_probe=summary["reasoning_probe"],
        ))
        if not all(control.digest(path) == sha for path, sha in hashes.items()):
            raise ValueError("Archived evidence changed during the reasoning probe")
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        if hashes:
            summary["archive_unchanged"] = all(
                Path(path).is_file() and control.digest(path) == sha
                for path, sha in hashes.items()
            )
        summary["error"] = error
        control.write_json(output / "summary.json", summary)
    if summary["archive_unchanged"] is not True:
        raise ValueError("Archived evidence changed during the reasoning probe")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--turn", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reasoning-effort", choices=("medium", "high", "xhigh"), required=True)
    parser.add_argument("--max-tokens", type=int,
                        help="Explicitly increase archived generation budget, maximum 6000")
    args = parser.parse_args()
    summary = run(Config.load(args.config), args.archive, args.turn, args.output,
                  args.reasoning_effort, max_tokens=args.max_tokens)
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ("original", "reasoning_probe")}))


if __name__ == "__main__":
    main()
