"""Read-only import of a completed TRAIN episode from the real PEAR reference.

Each record is ONE executed teacher action, suitable for a demonstration NLL
warm start. It is not a K-sample distributional OPD label. Full-history teacher
supervision is projected onto causal one-transition student observations; that
information asymmetry and the legacy archive's provenance limits remain explicit.
No teacher, simulator, encoder, optimizer, or network client is instantiated here.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .execution_history import HISTORY_KEY, validate_execution_history
from .pear import ARM, SCALE, decode_macro_action, encode_action
from .teacher_prompt_budget import BF16_ASSET_SHA256, BF16_REVISION
from .teacher_protocol import sampling_parameters
from .transition_history import (
    EPISODE_KEY,
    OBSERVATION_KEY,
    PRIOR_KEY,
    RAW_FIELDS,
    confirmed_transition,
    observation_binding,
    raw_observation,
    user_message,
    validate_transition_context,
)
from .types import Observation

MODEL_ID = "mit-han-lab/Qwen3.8-27B-PEAR"
MODEL_ALIAS = "pear-bf16-65176e4"
INSTRUCTION = "pick up the cream cheese and place it in the basket"
SAMPLING = dict(
    temperature=1.0,
    top_p=0.95,
    top_k=-1,
    repetition_penalty=1.0,
    reasoning_effort="xhigh",
    enable_thinking=True,
    preserve_thinking=True,
)
REMINDER = (
    "\n\nThe current camera frames follow. End your response with one json block "
    "containing the next action."
)
KIND = "legacy-pear-single-action-demonstrations-v1"


@dataclass(frozen=True)
class PearDemonstration:
    observation: Observation
    action: np.ndarray
    raw_action: dict
    uid: str
    native_step: int
    provenance: dict


@dataclass(frozen=True)
class DemonstrationDataset:
    records: tuple[PearDemonstration, ...]
    provenance: dict


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _implementation_hashes():
    package = Path(__file__).parent
    return {
        name: _sha((package / name).read_bytes())
        for name in (
            "pear_demonstrations.py",
            "pear.py",
            "execution_history.py",
            "transition_history.py",
            "teacher_prompt_budget.py",
            "teacher_protocol.py",
            "types.py",
        )
    }


class _Archive:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.hashes = {}

    def path(self, relative):
        relative = Path(relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Demonstration artifact escapes its source archive")
        path = self.root / relative
        if any(p.is_symlink() for p in (path, *path.parents) if p != self.root.parent):
            raise ValueError("Demonstration artifact must not be a symlink")
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Demonstration artifact escapes its source archive")
        return path

    def read(self, relative, expected=None):
        raw = self.path(relative).read_bytes()
        digest = _sha(raw)
        key = str(Path(relative))
        if expected is not None and (not _is_sha(expected) or digest != expected):
            raise ValueError(f"Demonstration artifact checksum mismatch: {key}")
        if key in self.hashes and self.hashes[key] != digest:
            raise ValueError(f"Demonstration artifact changed while loading: {key}")
        self.hashes[key] = digest
        return raw

    def json(self, relative):
        def invalid(value):
            raise ValueError(f"Nonfinite JSON constant in demonstration: {value}")

        return json.loads(self.read(relative), parse_constant=invalid)

    def image(self, descriptor):
        if (
            not isinstance(descriptor, dict)
            or set(descriptor) != {"path", "sha256"}
            or not _is_sha(descriptor["sha256"])
            or descriptor["path"] != f"images/{descriptor['sha256']}.png"
        ):
            raise ValueError("Demonstration requires hash-addressed original PNGs")
        raw = self.read(descriptor["path"], descriptor["sha256"])
        with Image.open(io.BytesIO(raw)) as image:
            if (
                image.format != "PNG"
                or image.size != (512, 512)
                or image.mode != "RGB"
                or getattr(image, "n_frames", 1) != 1
            ):
                raise ValueError("Demonstration cameras must be original 512x512 RGB PNGs")
            image.verify()
        return base64.b64encode(raw).decode("ascii")

    def observation(self, relative):
        value = self.json(relative)
        allowed = RAW_FIELDS | {PRIOR_KEY, HISTORY_KEY, "motion_outcome"}
        if not isinstance(value, dict) or set(value) != allowed:
            raise ValueError("Demonstration observation contains unsupported or absent fields")
        value["images"] = [self.image(d) for d in value["images"]]
        if value[PRIOR_KEY] is not None:
            value[PRIOR_KEY]["before"]["images"] = [
                self.image(d) for d in value[PRIOR_KEY]["before"]["images"]
            ]
        validate_transition_context(value, allow_unbounded_actions=True)
        validate_execution_history(value[HISTORY_KEY], allow_unbounded_actions=True)
        if value["instruction"] != INSTRUCTION or value["native_step_limit"] != 280:
            raise ValueError("Demonstration observation is not the declared native task")
        return value

    def request(self, relative):
        value = self.json(relative)
        for message in value["messages"]:
            if isinstance(message["content"], list):
                for block in message["content"]:
                    if block.get("type") == "image_url":
                        block["image_url"] = {
                            "url": "data:image/png;base64," + self.image(block["image_url"])
                        }
        return value

    def verify_unchanged(self):
        for relative, digest in list(self.hashes.items()):
            self.read(relative, digest)


def _validate_header(archive):
    summary, setup = archive.json("summary.json"), archive.json("setup.json")
    binding = summary.get("binding")
    if (
        summary.get("kind") != "bounded-actual-pear-reference-v1"
        or summary.get("teacher_only") is not True
        or summary.get("training_updates") != 0
        or not isinstance(binding, dict)
        or setup.get("binding") != binding
        or binding.get("model_id") != MODEL_ID
        or binding.get("revision") != BF16_REVISION
        or binding.get("sampling") != SAMPLING
        or binding.get("action_contract") != "upstream"
        or binding.get("suite") != "libero_object"
        or binding.get("task_id") != 1
        or binding.get("trials") != [0, 1, 2]
    ):
        raise ValueError("Demonstration source is not the pinned BF16 full-history reference")
    sources = binding.get("source_hashes")
    if (
        not isinstance(sources, dict)
        or not sources
        or not all(_is_sha(value) for value in sources.values())
        or not _is_sha(binding.get("review_sha256"))
    ):
        raise ValueError("Demonstration source declarations are absent")
    server = setup["server"]
    server_bytes = json.dumps(server, indent=2, allow_nan=False).encode()
    if (
        binding.get("server_manifest_sha256")
        not in (_sha(server_bytes), _sha(server_bytes + b"\n"))
        or server.get("model_id") != MODEL_ID
        or server.get("revision") != BF16_REVISION
        or server.get("precision") != "BF16"
        or server.get("settings", {}).get("dtype") != "bfloat16"
    ):
        raise ValueError("Embedded BF16 serving manifest fails its recorded checksum/identity")
    protocol, model = (
        archive.json("full_history-protocol.json"),
        archive.json("full_history-model.json"),
    )
    if (
        protocol.get("context_mode") != "full_history"
        or protocol.get("history_schema") != "pear-complete-confirmed-conversation-v1"
        or protocol.get("model") != MODEL_ALIAS
        or protocol.get("action_samples") != 1
        or protocol.get("action_contract") != "upstream"
        or model.get("id") != MODEL_ALIAS
        or model.get("root") != MODEL_ID
        or model.get("max_model_len") != 65536
    ):
        raise ValueError("Demonstration teacher model/protocol metadata differs")
    parameters = sampling_parameters(max_tokens=8192, **SAMPLING)
    if any(protocol.get(key) != value for key, value in parameters.items()):
        raise ValueError("Demonstration teacher sampling metadata differs")
    counter = protocol.get("prompt_budget", {})
    if (
        counter.get("model_id") != MODEL_ID
        or counter.get("revision") != BF16_REVISION
        or counter.get("assets_sha256") != BF16_ASSET_SHA256
        or counter.get("max_model_len") != 65536
        or counter.get("image_limit") != 64
        or counter.get("counter_source_sha256") != sources.get("teacher_prompt_budget.py")
    ):
        raise ValueError("Demonstration token-counter metadata differs")
    artifacts = summary.get("artifacts")
    if artifacts is not None:
        if not isinstance(artifacts, dict) or not artifacts:
            raise ValueError("Invalid final reference artifact binding")
        for relative, digest in artifacts.items():
            archive.read(relative, digest)
    return summary, setup, protocol, parameters


def _verify_request(request, budget, protocol, parameters, before, committed, system):
    expected = dict(model=MODEL_ALIAS, n=1, **parameters)
    if {key: value for key, value in request.items() if key != "messages"} != expected:
        raise ValueError(
            "Demonstration request differs from full-history xhigh single-action sampling"
        )
    messages = request.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 2 + len(committed)
        or messages[0] != system
        or messages[1:] != [*committed, user_message(before, REMINDER)]
    ):
        raise ValueError(
            "Demonstration request does not match its actual past and current observation"
        )
    images = [
        block["image_url"]["url"].split(",", 1)[1]
        for message in messages
        if isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "image_url"
    ]
    prompt_tokens = budget.get("prompt_tokens")
    if (
        budget.get("request_sha256") != _sha(_canonical(request))
        or budget.get("images_sha256") != [_sha(base64.b64decode(x)) for x in images]
        or budget.get("image_count") != len(images)
        or budget.get("image_grid_thw") != [[1, 32, 32]] * len(images)
        or budget.get("counter_manifest") != protocol["prompt_budget"]
        or budget.get("assets_sha256") != BF16_ASSET_SHA256
        or budget.get("counter_source_sha256") != protocol["prompt_budget"]["counter_source_sha256"]
        or budget.get("transformers_version") != "5.10.4"
        or budget.get("generation_requests") != 0
        or budget.get("loaded_model_weights") is not False
        or budget.get("device") != "cpu"
        or type(prompt_tokens) is not int
        or prompt_tokens < 1
        or budget.get("max_tokens") != 8192
        or budget.get("total_token_budget") != prompt_tokens + 8192
        or budget.get("remaining_context_margin") != 65536 - prompt_tokens - 8192
        or prompt_tokens + 8192 > 65536
    ):
        raise ValueError("Demonstration request/image/token provenance mismatch")


def _normalized_action(raw):
    physical = np.asarray(
        [raw["arm"][name] for name in ARM] + [raw["gripper"]["width"]], dtype=np.float64
    )
    action = (physical / SCALE).astype(np.float32)
    action[6] = np.sign(physical[6])
    encoded = encode_action(action, clip=False)
    if not np.allclose(
        [encoded["arm"][name] for name in ARM], physical[:6], rtol=2e-7, atol=1e-6
    ) or np.sign(encoded["gripper"]["width"]) != np.sign(physical[6]):
        raise ValueError("Demonstration action loses upstream arm or gripper semantics")
    action.setflags(write=False)
    return action


def load_pear_demonstrations(reference_root, *, expected_manifest=None):
    """Load only successful full-history TRAIN start 0, preserving all raw files.

    ``expected_manifest`` may be a previously saved ``dataset.provenance``.
    Its artifact map must match every consumed file exactly, making a subsequent
    import portable across machines without weakening the archive's provenance.
    The first import cannot invent a missing original end-of-run integrity map.
    """
    implementation_hashes = _implementation_hashes()
    archive = _Archive(reference_root)
    summary, setup, protocol, parameters = _validate_header(archive)
    relative = "full_history/trial-0"
    result = archive.json(f"{relative}/result.json")
    episodes = summary.get("episodes", {}).get("full_history", [])
    if (
        not episodes
        or episodes[0] != result
        or result.get("trial_id") != 0
        or result.get("context_mode") != "full_history"
        or any(result.get(key) is not True for key in ("success", "completed"))
        or any(
            result.get(key) is not False for key in ("aborted", "truncated", "execution_uncertain")
        )
        or result.get("training_updates") != 0
        or result.get("termination_reason") != "native_success"
        or result.get("native_step_limit") != 280
    ):
        raise ValueError(
            "Only completed successful teacher-controlled TRAIN start 0 can be imported"
        )
    count = result.get("executed_actions")
    if (
        type(count) is not int
        or not 1 <= count <= 24
        or result.get("teacher_requests") != count
        or sorted(p.name for p in archive.path(relative).glob("turn-*"))
        != [f"turn-{index:03d}" for index in range(count)]
    ):
        raise ValueError("Demonstration action/turn count mismatch")
    records, committed, previous_after = [], [], None
    total_tokens, system, episode = 0, None, None
    for index in range(count):
        turn = f"{relative}/turn-{index:03d}"
        before, after = [
            archive.observation(f"{turn}/observation-{side}.json") for side in ("before", "after")
        ]
        if index == 0:
            episode = before[EPISODE_KEY]
        if (
            before[EPISODE_KEY] != episode
            or before[OBSERVATION_KEY] != index
            or after[EPISODE_KEY] != episode
            or after[OBSERVATION_KEY] != index + 1
            or (index == 0 and before["native_steps"] != 0)
            or (previous_after is not None and before != previous_after)
        ):
            raise ValueError("Demonstration observations are not a continuous causal episode")
        request, budget = (
            archive.request(f"{turn}/request.json"),
            archive.json(f"{turn}/token-budget.json"),
        )
        if system is None:
            system = request["messages"][0]
            if (
                set(system) != {"role", "content"}
                or system["role"] != "system"
                or not isinstance(
                    system["content"],
                    str,
                )
            ):
                raise ValueError("Demonstration lacks its teacher system prompt")
        _verify_request(request, budget, protocol, parameters, before, committed, system)
        body = archive.json(f"{turn}/response.txt")
        metadata = archive.json(f"{turn}/response-metadata.json")
        choices, usage = body.get("choices"), body.get("usage", {})
        if (
            type(metadata.get("status_code")) is not int
            or not 200 <= metadata["status_code"] < 300
            or body.get("model") != MODEL_ALIAS
            or not isinstance(body.get("id"), str)
            or not isinstance(choices, list)
            or len(choices) != 1
            or choices[0].get("index") != 0
            or choices[0].get("finish_reason") != "stop"
            or choices[0].get("message", {}).get("role") != "assistant"
            or usage.get("prompt_tokens") != budget["prompt_tokens"]
            or type(usage.get("completion_tokens")) is not int
            or not 0 < usage["completion_tokens"] <= 8192
            or usage.get("total_tokens") != usage["prompt_tokens"] + usage["completion_tokens"]
        ):
            raise ValueError(
                "Demonstration HTTP completion/usage is not valid single-action evidence"
            )
        message = choices[0]["message"]
        raw = decode_macro_action(message["content"])
        action_record = archive.json(f"{turn}/action.json")
        if (
            action_record.get("requested_macro") != raw
            or action_record.get("executed_macro") != raw
            or action_record.get("action_executed") is not True
            or action_record.get("execution_status") != "confirmed"
            or action_record.get("action_contract") != "upstream"
            or after[PRIOR_KEY]
            != confirmed_transition(
                before,
                raw,
                after,
                "teacher",
                allow_unbounded_actions=True,
            )
        ):
            raise ValueError("Demonstration executed macro differs from the exact PEAR answer")
        history = after[HISTORY_KEY]
        expected_turn = dict(
            actor="teacher",
            state_before=before["state"],
            executed_action=raw,
            state_after=after["state"],
            native_steps_before=before["native_steps"],
            native_steps_after=after["native_steps"],
            motion_outcome=after["motion_outcome"],
            done=index == count - 1,
            success=index == count - 1,
        )
        full_turns = [*before[HISTORY_KEY]["turns"], expected_turn]
        dropped = max(0, len(full_turns) - 8)
        if history != dict(
            omitted_earlier_turns=before[HISTORY_KEY]["omitted_earlier_turns"] + dropped,
            turns=full_turns[dropped:],
        ) or (index == 0 and before[HISTORY_KEY] != dict(omitted_earlier_turns=0, turns=[])):
            raise ValueError("Demonstration native completion ledger differs from its action chain")
        context = raw_observation(before)
        # Rebuild only the immediate, already executed transition. No full ledger,
        # reasoning text, target action, after-state, or success flag enters inputs.
        context[PRIOR_KEY] = (
            None
            if index == 0
            else confirmed_transition(
                records[-1].observation.context,
                records[-1].raw_action,
                context,
                "teacher",
                allow_unbounded_actions=True,
            )
        )
        if context[PRIOR_KEY] != before[PRIOR_KEY]:
            raise ValueError(
                "Demonstration causal student context differs from the archived transition"
            )
        validate_transition_context(context, allow_unbounded_actions=True)
        uid = f"pear-demo-{episode}-train-0-turn-{index:03d}"
        record_provenance = dict(
            source_turn=turn,
            trial_id=0,
            split="train",
            behavior="teacher",
            teacher_context_mode="full_history",
            teacher_reasoning_effort="xhigh",
            student_context_mode="one_transition",
            teacher_samples_at_state=1,
            supervision_kind="single_action_demonstration_not_distributional_opd",
            request_sha256=budget["request_sha256"],
            response_sha256=archive.hashes[f"{turn}/response.txt"],
            response_id=body["id"],
            observation_binding=observation_binding(context),
            native_steps_after=after["native_steps"],
            gripper_target="exact sign; raw executed width retained separately",
        )
        records.append(
            PearDemonstration(
                Observation(np.empty(0, dtype=np.float32), context),
                _normalized_action(raw),
                deepcopy(raw),
                uid,
                before["native_steps"],
                record_provenance,
            )
        )
        reasoning = message.get("reasoning")
        if reasoning is None:
            reasoning = message.get("reasoning_content") or ""
        if not isinstance(reasoning, str):
            raise ValueError("Demonstration assistant reasoning must be text")
        committed.extend(
            [
                request["messages"][-1],
                dict(
                    role="assistant",
                    content=message["content"],
                    reasoning=reasoning,
                ),
            ]
        )
        previous_after = after
        total_tokens += usage["completion_tokens"]
    if (
        result.get("completion_tokens") != total_tokens
        or total_tokens > 32768
        or result.get("native_steps") != previous_after["native_steps"]
    ):
        raise ValueError("Demonstration episode token/native totals differ from its turns")
    video = "full_history/videos/trial-0.mp4"
    if archive.path(video).is_file():
        archive.read(video)
    archive.verify_unchanged()
    if _implementation_hashes() != implementation_hashes:
        raise ValueError("Demonstration import implementation changed while loading")
    final_artifacts = summary.get("artifacts", {})
    provenance = dict(
        kind=KIND,
        selected_episode=relative,
        selected_trial_ids=[0],
        split="train",
        records=len(records),
        teacher_actions=len(records),
        native_steps=result["native_steps"],
        source_model_id=MODEL_ID,
        source_revision=BF16_REVISION,
        source_precision="BF16",
        source_context_mode="full_history",
        source_reasoning_effort="xhigh",
        student_context_mode="one_transition",
        supervision_kind="single_action_demonstration",
        teacher_samples_per_observation=1,
        is_distributional_opd=False,
        teacher_qualified=False,
        qualification_evidence=False,
        long_run_authorized=False,
        raw_http_schema3=False,
        exact_response_to_executed_action_verified=True,
        archived_request_sha256_verified=True,
        original_png_sha256_verified=True,
        original_final_artifact_map_present="artifacts" in summary,
        original_final_artifact_map_covers_import=(
            set(archive.hashes) - {"summary.json"} <= set(final_artifacts)
        ),
        source_run_finalized=(
            summary.get("source_unchanged") is True
            and set(archive.hashes) - {"summary.json"} <= set(final_artifacts)
        ),
        original_source_files_revalidated=False,
        original_review_file_revalidated=False,
        import_implementation_sha256=implementation_hashes,
        source_binding=deepcopy(setup["binding"]),
        artifact_sha256=dict(sorted(archive.hashes.items())),
        excluded_episodes=[
            p.name
            for p in sorted(archive.path("full_history").glob("trial-*"))
            if p.name != "trial-0"
        ],
        limitations=[
            "One selected successful TRAIN episode; no general teacher competence estimate.",
            "Full-history xhigh teacher demonstrations do not qualify one-transition medium OPD.",
            "One returned action per state; do not duplicate it into fake K-sample supervision.",
            "Legacy responses are parsed HTTP archives, not schema-3 OPD evidence.",
            "New import hashes cannot supply a missing original final run-integrity binding.",
            "Original source/review hashes are declarations; source files were not revalidated.",
            "Student sees less history than the teacher; demonstrations do not eliminate that gap.",
        ],
    )
    provenance["dataset_sha256"] = _sha(_canonical(provenance))
    if expected_manifest is not None and expected_manifest != provenance:
        raise ValueError("Demonstration archive differs from the expected frozen import manifest")
    return DemonstrationDataset(tuple(records), provenance)
