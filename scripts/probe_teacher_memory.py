"""One same-observation teacher query with verified history or current command.

Sampling fields exactly match the archived current-protocol request. This never
constructs a simulator, executes an action, changes weights, or retries a query.
"""

from __future__ import annotations

import argparse
import base64
import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from ssr_opd.config import Config
from ssr_opd.pear import PearTeacher, decode_action, encode_action
from ssr_opd.types import Observation

SPEC = importlib.util.spec_from_file_location(
    "_memory_probe_control", Path(__file__).with_name("diagnose_teacher_control.py")
)
control = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = control
SPEC.loader.exec_module(control)


def read_json(path, hashes):
    hashes[str(path)] = control.digest(path)
    return json.loads(path.read_text())


def observation(root, path, hashes):
    context = read_json(path, hashes)
    images = []
    for descriptor in context["images"]:
        sha = descriptor["sha256"]
        relative = f"images/{sha}.png"
        if descriptor["path"] != relative or len(sha) != 64:
            raise ValueError("Image path does not match its content address")
        image = root / relative
        if image.is_symlink() or not image.resolve().is_relative_to(root):
            raise ValueError("Image must remain inside the archived diagnostic")
        if control.digest(image) != sha:
            raise ValueError("Archived image checksum mismatch")
        hashes[str(image)] = sha
        images.append(base64.b64encode(image.read_bytes()).decode("ascii"))
    if len(images) != 2:
        raise ValueError("Exactly the two original current camera images are required")
    context["images"] = images
    # The teacher uses context only; no student encoder or fabricated state is used.
    return Observation(np.empty(0, dtype=np.float32), context)


def prepare(teacher, config, root, turn, output, context_mode="history"):
    if context_mode not in ("history", "command"):
        raise ValueError("context_mode must be history or command")
    if type(turn) is not int or not 4 <= turn <= 219:
        raise ValueError("Choose an archived turn in [4, 219] with four preceding executed turns")
    parameters = control.Settings(variant="current").request_parameters(config)
    if parameters != dict(n=2, temperature=0.7, max_tokens=4096):
        raise ValueError("Memory probe requires unchanged n=2, temperature=0.7, max_tokens=4096")
    hashes = {}
    trial = root / "trial-0"
    current_dir = trial / f"turn-{turn:03d}"
    current = observation(root, current_dir / "observation-before.json", hashes)
    if context_mode == "command":
        command = current.context.get("gripper_command")
        if type(command) not in (int, float) or not np.isfinite(command) or not -1 <= command <= 1:
            raise ValueError("Command probe requires finite gripper_command in [-1, 1]")
    original = read_json(current_dir / "request.json", hashes)
    baseline = control.make_payload(teacher, current, control.Settings(), parameters,
                                    control.ExecutionHistory())
    if control.audit_request(baseline, output) != original:
        raise ValueError("Current request differs from archived prompts, images, or settings")
    ledger = read_json(trial / "executed-history.json", hashes)
    if not isinstance(ledger, list) or len(ledger) < turn:
        raise ValueError("Archive lacks the required actual execution ledger")
    history = control.ExecutionHistory()
    previous = None
    for index in range(turn - 4, turn):
        directory = trial / f"turn-{index:03d}"
        before = observation(root, directory / "observation-before.json", hashes)
        after = observation(root, directory / "observation-after.json", hashes)
        action = read_json(directory / "action.json", hashes)
        record = ledger[index]
        if (
            action.get("action_executed") is not True
            or action.get("execution_status") != "confirmed"
            or record.get("actor") != "teacher"
            or record.get("done") is not False or record.get("success") is not False
            or not before.context["native_steps"] < after.context["native_steps"]
            or before.context["native_step_limit"] != after.context["native_step_limit"]
            or after.context["native_steps"] > after.context["native_step_limit"]
        ):
            raise ValueError("History contains an unconfirmed or inconsistent executed turn")
        executed = encode_action(np.asarray(action["requested_normalized"], dtype=np.float32))
        if executed != action["executed_macro"]:
            raise ValueError("Archived executed action differs from the shared clipping codec")
        if previous is not None and previous.context != before.context:
            raise ValueError("Archived execution history is discontinuous")
        history.record(before, executed, after, actor="teacher", done=False, success=False)
        if history.records[-1] != record:
            raise ValueError("Executed ledger differs from archived observations/actions")
        previous = after
    if previous.context != current.context:
        raise ValueError("History does not lead to the exact probed observation")
    payload = control.make_payload(
        teacher, current, control.Settings(variant="text-history", history_turns=4),
        parameters, history,
    )
    if context_mode == "command":
        # Start from the verified original request, not the history-conditioned
        # payload: no actors, prior actions, outcomes or terminal labels enter.
        payload = copy.deepcopy(baseline)
        payload["messages"][-1]["content"][0]["text"] += (
            "\n\nCurrent native gripper actuator command: " + json.dumps(command)
            + ". Control semantics: -1 closes, +1 opens; a zero-width gripper "
            "action holds the current actuator command."
        )
    # Both variants change only the first user text part, never sampling or images.
    comparison = copy.deepcopy(payload)
    comparison["messages"][-1]["content"][0] = baseline["messages"][-1]["content"][0]
    if comparison != baseline:
        raise ValueError("Context probe unexpectedly changed fields other than first user text")
    response_path = current_dir / "response.txt"
    hashes[str(response_path)] = control.digest(response_path)
    body = json.loads(response_path.read_text())
    choices = body["choices"]
    if len(choices) != 2 or any(choice.get("finish_reason") != "stop" for choice in choices):
        raise ValueError("Original comparison samples are incomplete or truncated")
    actions = np.stack([decode_action(choice["message"]["content"]) for choice in choices])
    (output / "original-response.txt").write_text(response_path.read_text())
    control.write_json(output / "original-request.json", original)
    control.write_json(output / "executed-history.json", history.records)
    control.write_json(output / "observation.json", control.audit_observation(current, output))
    control.write_json(output / "request.json", control.audit_request(payload, output))
    return payload, actions, hashes


def modes(actions):
    return ["close" if row[-1] < 0 else "open" if row[-1] > 0 else "hold" for row in actions]


def run(config, archive, turn, output, context_mode="history"):
    root, output = Path(archive).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new memory-probe output directory")
    output.mkdir(parents=True)
    teacher, error = None, None
    summary = dict(kind="same_observation_execution_memory_probe", trial_id=0, turn=turn,
                   context_mode=context_mode,
                   history_turns=list(range(turn - 4, turn)) if context_mode == "history" else [],
                   teacher_requests=0,
                   executed_actions=0, training_updates=0, long_run_authorized=False,
                   comparison=("new memory-conditioned samples" if context_mode == "history"
                               else "new current-command-conditioned samples")
                   + " vs archived current-protocol samples",
                   limitation="One stochastic paired context probe does not establish task success")
    try:
        teacher = PearTeacher(
            config.teacher_url, config.teacher_model, config.pear_root,
            samples=config.teacher_samples, temperature=config.teacher_temperature,
            timeout=config.teacher_timeout_seconds, max_tokens=config.teacher_max_tokens,
        )
        payload, original, hashes = prepare(teacher, config, root, turn, output, context_mode)
        sources = control.source_hashes(config)
        sources["memory_probe"] = dict(path=str(Path(__file__).resolve()),
                                       sha256=control.digest(__file__))
        control.write_json(output / "manifest.json", dict(
            schema_version=1, context_mode=context_mode,
            archive=str(root), archive_files_sha256=hashes,
            source_hashes=sources, teacher_model=config.teacher_model,
            request_parameters={key: value for key, value in payload.items()
                                if key not in ("model", "messages")},
            exact_current_request_verified=True, original_image_checksums_verified=True,
        ))
        summary.update(original_actions=original.tolist(), original_gripper_modes=modes(original))
        summary["teacher_requests"] = 1
        actions, _ = control.request_actions(teacher, payload, output)
        prefix = "memory" if context_mode == "history" else "command"
        summary.update({prefix + "_actions": actions.tolist(),
                        prefix + "_gripper_modes": modes(actions)})
        summary["archive_unchanged"] = all(
            control.digest(path) == sha for path, sha in hashes.items())
        if not summary["archive_unchanged"]:
            raise ValueError("Archived evidence changed during the memory probe")
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        if teacher is not None:
            teacher.close()
        summary["error"] = error
        control.write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--turn", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--context-mode", choices=("history", "command"), default="history")
    args = parser.parse_args()
    print(json.dumps(run(Config.load(args.config), args.archive, args.turn, args.output,
                         args.context_mode)))


if __name__ == "__main__":
    main()
