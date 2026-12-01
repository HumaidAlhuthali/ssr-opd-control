"""Immutable raw robot observations and their exact distributional teacher labels.

Only an allowlisted robotics context and provenance metadata are written; this
module never reads environment variables, credentials, or a complete run config.
Original PNG bytes and numerical arrays are addressed by SHA-256. UID manifests
are published atomically without overwrite, so conflicting labels cannot silently
replace an observation. Repeated identical saves are idempotent.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from .execution_history import HISTORY_KEY, validate_execution_history
from .transition_history import EPISODE_KEY, OBSERVATION_KEY, PRIOR_KEY, validate_transition_context
from .types import Observation, TeacherTarget

SCHEMA_VERSION = 1
TRANSITION_SCHEMA_VERSION = 2
HTTP_SCHEMA_VERSION = 3
HTTP_EVIDENCE_KIND = "pear-http-label-v1"
CAMERA_ORDER = ("agentview", "wrist")
CONTEXT_FIELDS = {
    "instruction", "state", "native_steps", "native_step_limit", "motion_outcome",
    "gripper_command", "student_encoding_ms",
    HISTORY_KEY, PRIOR_KEY, EPISODE_KEY, OBSERVATION_KEY,
}
STRING_METADATA = {
    "episode_id", "suite", "encoder_model", "encoder_revision", "teacher_model",
    "teacher_revision", "teacher_request_id", "collected_utc", "feature_schema",
    "motion_outcome", "teacher_context_mode", "teacher_context_sha256",
    "robot_action_contract",
}
INTEGER_METADATA = {"iteration", "trial_id", "step", "task_id", "native_steps_after"}
METADATA_FIELDS = STRING_METADATA | INTEGER_METADATA | {
    "behavior", "policy_version", "teacher_temperature", "teacher_samples",
    "encoder_spatial_side", "executed_action", "action_selection", "success_after",
    "teacher_history_turns",
}
ARM_FIELDS = {"x", "y", "z", "roll", "pitch", "yaw"}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (text + "\n").encode()


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate_context(context, *, allow_unbounded_actions=False):
    if not isinstance(context, dict) or set(context) - CONTEXT_FIELDS:
        raise ValueError("Archive context contains unsupported fields")
    if not isinstance(context.get("instruction"), str) or not context["instruction"]:
        raise ValueError("Archive requires the task instruction")
    state = context.get("state")
    if (
        not isinstance(state, dict) or set(state) != {"arm", "gripper"}
        or not isinstance(state["arm"], dict) or set(state["arm"]) != ARM_FIELDS
        or not isinstance(state["gripper"], dict) or set(state["gripper"]) != {"width"}
        or any(not _number(v) for part in state.values() for v in part.values())
    ):
        raise ValueError("Archive requires finite PEAR arm and gripper state")
    for field in ("native_steps", "native_step_limit"):
        value = context.get(field)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"Invalid context {field}")
    for field in ("gripper_command", "student_encoding_ms"):
        value = context.get(field)
        if value is not None and not _number(value):
            raise ValueError(f"Invalid context {field}")
    if context.get("motion_outcome") is not None and not isinstance(context["motion_outcome"], str):
        raise ValueError("Invalid context motion_outcome")
    if HISTORY_KEY in context:
        validate_execution_history(
            context[HISTORY_KEY], allow_unbounded_actions=allow_unbounded_actions,
        )


def _validate_metadata(metadata):
    if not isinstance(metadata, dict) or set(metadata) - METADATA_FIELDS:
        raise ValueError("Archive metadata contains unsupported fields")
    if metadata.get("behavior") not in ("student", "teacher"):
        raise ValueError("Archive requires behavior='student' or 'teacher'")
    if metadata.get("robot_action_contract", "bounded") not in ("bounded", "upstream"):
        raise ValueError("Invalid robot action contract")
    version = metadata.get("policy_version")
    if type(version) is not int or version < 0:
        raise ValueError("Archive requires a nonnegative integer policy_version")
    for field in STRING_METADATA:
        if field in metadata and not isinstance(metadata[field], str):
            raise ValueError(f"Metadata {field} must be a string")
    for field in INTEGER_METADATA | {"teacher_samples", "encoder_spatial_side"}:
        if field in metadata:
            value = metadata[field]
            minimum = 1 if field == "teacher_samples" else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid metadata {field}")
    if "teacher_temperature" in metadata and (
        not _number(metadata["teacher_temperature"]) or metadata["teacher_temperature"] <= 0
    ):
        raise ValueError("Invalid metadata teacher_temperature")
    if "teacher_history_turns" in metadata:
        from .execution_history import validate_history_turns

        validate_history_turns(metadata["teacher_history_turns"])
    if "teacher_context_mode" in metadata and metadata["teacher_context_mode"] not in (
        "legacy", "one_transition",
    ):
        raise ValueError("Unsupported teacher context mode")
    if "teacher_context_sha256" in metadata and re.fullmatch(
        r"[0-9a-f]{64}", metadata["teacher_context_sha256"],
    ) is None:
        raise ValueError("Teacher context contract must have a SHA256 digest")
    if "executed_action" in metadata:
        action = metadata["executed_action"]
        if not isinstance(action, list) or len(action) != 7 or any(not _number(v) for v in action):
            raise ValueError("executed_action must contain seven finite normalized macro values")
    if "action_selection" in metadata and metadata["action_selection"] not in (
        "sample", "deterministic",
    ):
        raise ValueError("action_selection must be sample or deterministic")
    if "success_after" in metadata and type(metadata["success_after"]) is not bool:
        raise ValueError("success_after must be boolean")


def _record_path(root, uid):
    if not isinstance(uid, str) or not uid or len(uid) > 512:
        raise ValueError("Archive UID must be a nonempty string of at most 512 characters")
    return root / "observations" / (_sha(uid.encode()) + ".json")


def _blob(raw, suffix, **details):
    sha = _sha(raw)
    return dict(path=f"blobs/{sha}.{suffix}", sha256=sha, **details), raw


def _image_blob(encoded):
    if not isinstance(encoded, str):
        raise ValueError("Camera images must be PNG base64 strings")
    try:
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "PNG":
                raise ValueError("Camera image is not PNG")
            width, height = image.size
            image.verify()
    except Exception as exc:
        raise ValueError("Invalid PNG camera image") from exc
    return _blob(raw, "png", width=width, height=height)


def _array_blob(value, *, ndim):
    array = np.asarray(value)
    if (
        array.ndim != ndim or not array.size or array.dtype.kind not in "fiu"
        or not np.isfinite(array).all()
    ):
        raise ValueError("Archive arrays must be finite, nonempty numeric arrays of the right rank")
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return _blob(buffer.getvalue(), "npy", shape=list(array.shape), dtype=array.dtype.str)


def _publish(path, raw):
    """Atomic create-if-absent; a racing writer must have identical bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".archive-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != raw:
                raise FileExistsError("Archive content exists with different bytes") from None
    finally:
        temporary.unlink(missing_ok=True)


def _canonical_message_json(messages):
    """JSON object key order changes when an observation manifest is serialized.

    Preserve all prompt wording and roles, normalizing only embedded measured
    JSON objects. The original request bytes remain independently hashed.
    """
    result = deepcopy(messages)
    for message in result:
        if message["role"] == "user":
            part = message["content"][0]
            value, end = json.JSONDecoder().raw_decode(part["text"])
            part["text"] = json.dumps(value, sort_keys=True) + part["text"][end:]
        elif message["role"] == "assistant":
            text = message["content"]
            if not text.startswith("```json\n") or not text.endswith("\n```"):
                raise ValueError("Teacher history assistant must contain only executed action JSON")
            message["content"] = "```json\n" + json.dumps(
                json.loads(text[8:-4]), sort_keys=True,
            ) + "\n```"
    return result


def _verify_teacher_evidence(evidence, uid, observation, target, metadata):
    """Pure request/response verification; never contact a server or load weights."""
    from .pear import PEAR_ACTION_PARSING_VERSION, decode_action, extract_choice_action_text
    from .teacher_protocol import protocol_sha256
    from .transition_history import transition_messages, user_message

    if evidence.get("kind") != HTTP_EVIDENCE_KIND or evidence.get("uid") != uid:
        raise ValueError("Teacher HTTP evidence UID/kind mismatch")
    if evidence.get("observation_sha256") != _sha(_json_bytes(observation.context)):
        raise ValueError("Teacher request is not bound to the immutable pre-observation")
    request, protocol = evidence["request"], evidence["protocol"]
    action_contract = metadata.get("robot_action_contract", "bounded")
    if protocol.get("action_contract", "bounded") != action_contract:
        raise ValueError("Teacher HTTP robot action contract mismatch")
    n = request.get("n")
    if type(n) is not int or not 2 <= n <= 8 or target.values.shape != (n, 7):
        raise ValueError("Teacher HTTP label requires all K distributional samples")
    if request.get("model") != protocol.get("model"):
        raise ValueError("Teacher HTTP request model differs from its protocol")
    if evidence["parameters"] != {k: v for k, v in request.items()
                                  if k not in ("model", "messages")}:
        raise ValueError("Teacher HTTP sampling parameters mismatch")
    if (metadata.get("teacher_model") != request["model"]
            or metadata.get("teacher_samples") != n
            or metadata.get("teacher_temperature") != request.get("temperature")):
        raise ValueError("Teacher HTTP model/sample metadata mismatch")
    templates = evidence["prompts"]
    if protocol.get("prompt_sha256") != {
        name: _sha(templates[name].encode()) for name in ("system", "environment")
    }:
        raise ValueError("Teacher HTTP prompt template hash mismatch")
    context = observation.context
    system = templates["system"].replace(
        "{environment}", f"## ENVIRONMENT\n\n{templates['environment']}\n\n",
    ).replace("{instruction}", context["instruction"])
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages or messages[0] != {
        "role": "system", "content": system,
    }:
        raise ValueError("Teacher HTTP system prompt/instruction mismatch")
    # Current protocol is exactly reconstructible from immutable measured context.
    # Historical diagnostic variants retain their bytes but cannot qualify.
    current = evidence["diagnostic_settings"].get("variant") == "current"
    if current:
        from .teacher_control_contract import (
            CONTROL_MANIFEST_FIELDS,
            add_control_observations,
            control_contract_manifest,
            control_contract_suffix,
        )

        enabled = "control_contract" in protocol
        if {key: protocol[key] for key in CONTROL_MANIFEST_FIELDS if key in protocol} != (
            control_contract_manifest(enabled, action_contract=action_contract)
        ):
            raise ValueError("Teacher HTTP control contract binding differs from the prompt")
        if enabled and action_contract == "upstream" and (
            protocol.get("schema_version") != 2
            or protocol.get("kind") != "pear-teacher-request-contract-v2"
        ):
            raise ValueError("Upstream control observations require the versioned v2 protocol")
        suffix = ("\n\nThe current camera frames follow. End your response with one json block "
                  "containing the next action."
                  + control_contract_suffix(enabled, action_contract=action_contract))
        context_mode = protocol.get("context_mode", "legacy")
        if context_mode == "one_transition":
            expected = transition_messages(
                context, system, suffix, allow_unbounded_actions=action_contract == "upstream",
            )
        else:
            expected = [messages[0], user_message(context, suffix)]
        add_control_observations(expected, context, enabled=enabled,
                                 action_contract=action_contract, context_mode=context_mode)
        if _canonical_message_json(messages) != _canonical_message_json(expected):
            raise ValueError(
                "Teacher HTTP request images/state/history differ from pre-observation",
            )
        parameter_names = set(evidence["parameters"]) - {"n"}
        if (protocol.get("label_samples") != n
                or {name: protocol.get(name) for name in parameter_names}
                != {name: request[name] for name in parameter_names}):
            raise ValueError("Teacher HTTP effective parameters differ from configured protocol")
    else:
        # At minimum bind current cameras/proprioception even for unqualified probes.
        content = messages[-1]["content"]
        state, _ = json.JSONDecoder().raw_decode(content[0]["text"])
        images = [part["image_url"]["url"] for part in content if part["type"] == "image_url"]
        if state != context["state"] or images != [
            "data:image/png;base64," + image for image in context["images"]
        ]:
            raise ValueError("Teacher HTTP current observation mismatch")
    http = evidence["http"]
    status = http.get("status_code")
    if type(status) is not int or not 200 <= status < 300:
        raise ValueError("Teacher HTTP response was not successful")
    body = json.loads(evidence["response"])
    if body.get("model") != request["model"]:
        raise ValueError("Teacher HTTP response model differs from the requested model")
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != n:
        raise ValueError("Teacher HTTP response sample count mismatch")
    if (any(type(choice.get("index")) is not int for choice in choices)
            or [choice.get("index") for choice in choices] != list(range(n))
            or any(choice.get("finish_reason") != "stop" for choice in choices)):
        raise ValueError("Teacher HTTP choices must be complete, unique and normally finished")
    parsed = [extract_choice_action_text(choice) for choice in choices]
    parsing = dict(version=PEAR_ACTION_PARSING_VERSION,
                   choice_sources=[source for _, source in parsed])
    if "action_parsing" in evidence:
        if evidence["action_parsing"] != parsing:
            raise ValueError("Teacher HTTP action parsing provenance mismatch")
    elif any(source != "content" for _, source in parsed):
        raise ValueError("Reasoning fallback requires explicit action parsing provenance")
    decoded = np.stack([decode_action(text) for text, _ in parsed])
    if target.kind != "samples" or not np.array_equal(decoded, target.values):
        raise ValueError("Teacher HTTP decoded target differs from archived samples")
    if (metadata.get("teacher_request_id") != body.get("id")
            or not isinstance(body.get("id"), str) or not body["id"]):
        raise ValueError("Teacher HTTP response request ID mismatch")
    return dict(kind=HTTP_EVIDENCE_KIND, protocol_sha256=protocol_sha256(protocol),
                current_protocol=current, response_model=body["model"], samples=n)


def make_teacher_evidence(uid, observation, payload, response, http, protocol, prompts, settings):
    """Capture immutable request-local values, including the exact full response bytes."""
    from .pear import PEAR_ACTION_PARSING_VERSION, extract_choice_action_text

    parsed = [extract_choice_action_text(choice) for choice in json.loads(response)["choices"]]
    return deepcopy(dict(
        kind=HTTP_EVIDENCE_KIND, uid=uid,
        observation_sha256=_sha(_json_bytes(observation.context)),
        request=payload, response=response, http=http, protocol=protocol,
        parameters={k: v for k, v in payload.items() if k not in ("model", "messages")},
        prompts=prompts, diagnostic_settings=settings,
        action_parsing=dict(version=PEAR_ACTION_PARSING_VERSION,
                            choice_sources=[source for _, source in parsed]),
    ))


def save_labeled_observation(path, uid, observation, target, metadata, *, teacher_evidence=None):
    """Save a raw two-camera observation and label; return absolute artifact paths.

    Required metadata: ``behavior`` and ``policy_version``. ``executed_action``,
    when known, is the actual executed seven-dimensional normalized macro action
    (not an unselected teacher sample); before/after native counts are separate.
    Do not later overwrite the same UID to add execution metadata: supply the
    complete record once the step outcome is known or archive that outcome apart.
    """
    root = Path(path).resolve()
    record_path = _record_path(root, uid)
    context = deepcopy(observation.context)
    images = context.pop("images", None)
    if not isinstance(images, (list, tuple)) or len(images) != 2:
        raise ValueError("Archive requires agentview and wrist PNG images")
    _validate_metadata(metadata)
    unbounded = metadata.get("robot_action_contract", "bounded") == "upstream"
    _validate_context(context, allow_unbounded_actions=unbounded)
    transition = bool({PRIOR_KEY, EPISODE_KEY, OBSERVATION_KEY} & context.keys())
    if transition:
        validate_transition_context(
            {**context, "images": images}, allow_unbounded_actions=unbounded,
        )
        if (metadata.get("teacher_context_mode") != "one_transition"
                or "teacher_context_sha256" not in metadata):
            raise ValueError("Transition archive requires its exact teacher context contract")
    elif metadata.get("teacher_context_mode") == "one_transition":
        raise ValueError(
            "One-transition label cannot archive an observation without its prior context"
        )
    image_blobs = [_image_blob(image) for image in images]
    previous_blobs = []
    if transition and context[PRIOR_KEY] is not None:
        before = context[PRIOR_KEY]["before"]
        previous_blobs = [_image_blob(image) for image in before["images"]]
        before["images"] = [item[0] for item in previous_blobs]
    features = _array_blob(observation.features, ndim=1)
    # TeacherTarget defines the canonical dtype; do not silently round a mutated target.
    checked = TeacherTarget(target.kind, target.values)
    if target.values.dtype != checked.values.dtype or not np.array_equal(
        target.values, checked.values,
    ):
        raise ValueError("Teacher target differs from its canonical exact representation")
    values = _array_blob(target.values, ndim=checked.values.ndim)
    payload = dict(
        schema_version=TRANSITION_SCHEMA_VERSION if transition else SCHEMA_VERSION,
        uid=uid, camera_order=list(CAMERA_ORDER),
        context=context, metadata=metadata, images=[item[0] for item in image_blobs],
        features=features[0], target=dict(kind=target.kind, values=values[0]),
    )
    evidence_blobs = []
    if teacher_evidence is not None:
        _verify_teacher_evidence(teacher_evidence, uid, observation, target, metadata)
        evidence = deepcopy(teacher_evidence)
        for name in ("request", "response", "http"):
            raw = evidence[name] if name == "response" else _json_bytes(evidence[name])
            if not isinstance(raw, bytes):
                raise ValueError("Full teacher response must preserve its original bytes")
            descriptor, raw = _blob(raw, "txt" if name == "response" else "json")
            evidence[name] = descriptor
            evidence_blobs.append((descriptor, raw))
        payload.update(schema_version=HTTP_SCHEMA_VERSION, teacher_evidence=evidence)
    record_sha = _sha(_json_bytes(payload))
    record = _json_bytes(dict(**payload, record_sha256=record_sha))
    # Fail before creating additional blobs for an already conflicting UID.
    if record_path.exists() and (record_path.is_symlink() or record_path.read_bytes() != record):
        raise FileExistsError("Archive UID already exists with different content")
    for descriptor, raw in [*image_blobs, *previous_blobs, features, values, *evidence_blobs]:
        _publish(root / descriptor["path"], raw)
    _publish(record_path, record)
    return dict(
        record=record_path, record_sha256=record_sha,
        images=[root / item[0]["path"] for item in image_blobs],
        features=root / features[0]["path"], target=root / values[0]["path"],
    )


def _read_blob(root, descriptor, suffix):
    sha = descriptor.get("sha256")
    if not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{64}", sha) is None:
        raise ValueError("Invalid archive blob hash")
    expected = f"blobs/{sha}.{suffix}"
    if descriptor.get("path") != expected:
        raise ValueError("Archive blob path does not match its content address")
    path = root / expected
    if path.is_symlink():
        raise ValueError("Archive blob cannot be a symlink")
    raw = path.read_bytes()
    if _sha(raw) != sha:
        raise ValueError("Archive blob hash mismatch")
    return raw


def _read_array(root, descriptor):
    array = np.load(io.BytesIO(_read_blob(root, descriptor, "npy")), allow_pickle=False)
    if list(array.shape) != descriptor["shape"] or array.dtype.str != descriptor["dtype"]:
        raise ValueError("Archive array shape or dtype differs from its manifest")
    return array


def load_labeled_observation(path, uid, *, require_teacher_evidence=False):
    """Verify all checksums; return ``(Observation, TeacherTarget, metadata)``.

    Reconstructed observation images contain the original lossless PNG bytes in
    the adapter's base64 representation, allowing a different encoder to run on
    the same state. No pickle data or executable objects are loaded.
    """
    root = Path(path).resolve()
    record_path = _record_path(root, uid)
    if record_path.is_symlink():
        raise ValueError("Archive record cannot be a symlink")
    record = json.loads(record_path.read_text())
    record_sha = record.pop("record_sha256")
    if _sha(_json_bytes(record)) != record_sha:
        raise ValueError("Archive record checksum mismatch")
    if (
        record["schema_version"] not in (
            SCHEMA_VERSION, TRANSITION_SCHEMA_VERSION, HTTP_SCHEMA_VERSION,
        )
        or record["uid"] != uid
        or record["camera_order"] != list(CAMERA_ORDER) or len(record["images"]) != 2
    ):
        raise ValueError("Archive schema, UID, or camera order mismatch")
    context, metadata = record["context"], record["metadata"]
    _validate_metadata(metadata)
    unbounded = metadata.get("robot_action_contract", "bounded") == "upstream"
    _validate_context(context, allow_unbounded_actions=unbounded)
    encoded_images = []
    for descriptor in record["images"]:
        encoded = base64.b64encode(_read_blob(root, descriptor, "png")).decode("ascii")
        verified, _ = _image_blob(encoded)
        if verified != descriptor:
            raise ValueError("Archive PNG metadata differs from its manifest")
        encoded_images.append(encoded)
    context["images"] = encoded_images
    transition = record["schema_version"] == TRANSITION_SCHEMA_VERSION or (
        record["schema_version"] == HTTP_SCHEMA_VERSION and PRIOR_KEY in context
    )
    if transition:
        if (metadata.get("teacher_context_mode") != "one_transition"
                or "teacher_context_sha256" not in metadata or PRIOR_KEY not in context):
            raise ValueError("Transition archive lacks its context protocol binding")
        if context[PRIOR_KEY] is not None:
            before = context[PRIOR_KEY]["before"]
            restored = []
            for descriptor in before["images"]:
                encoded = base64.b64encode(_read_blob(root, descriptor, "png")).decode("ascii")
                verified, _ = _image_blob(encoded)
                if verified != descriptor:
                    raise ValueError("Prior PNG metadata differs from its immutable blob")
                restored.append(encoded)
            before["images"] = restored
        validate_transition_context(context, allow_unbounded_actions=unbounded)
    elif ({PRIOR_KEY, EPISODE_KEY, OBSERVATION_KEY} & context.keys()
          or metadata.get("teacher_context_mode") == "one_transition"):
        raise ValueError("Legacy archive cannot claim a one-transition observation")
    features = _read_array(root, record["features"])
    _array_blob(features, ndim=1)  # Validate finiteness/rank as at save time.
    values = _read_array(root, record["target"]["values"])
    target = TeacherTarget(record["target"]["kind"], values)
    if values.dtype != target.values.dtype or not np.array_equal(values, target.values):
        raise ValueError("Archive teacher values are not exactly representable")
    observation = Observation(features, context)
    if record["schema_version"] == HTTP_SCHEMA_VERSION:
        evidence = deepcopy(record["teacher_evidence"])
        for name in ("request", "response", "http"):
            raw = _read_blob(root, evidence[name], "txt" if name == "response" else "json")
            evidence[name] = raw if name == "response" else json.loads(raw)
        _verify_teacher_evidence(evidence, uid, observation, target, metadata)
    elif require_teacher_evidence:
        raise ValueError("Legacy raw archive lacks verified PEAR HTTP label provenance")
    return observation, target, metadata
