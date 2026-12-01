"""Frozen pretrained image+language encoder with a trainable distributional action head.

The encoder consumes both robot cameras, proprioception and the task instruction.
Only the action head is updated by OPD; frozen embeddings can safely live in replay.
"""

import base64
import io
import json
import time
from numbers import Real

import numpy as np
import torch
from PIL import Image

from .pear import ARM, SCALE
from .types import Observation

SMOLVLM_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
SMOLVLM_REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"


def vlm_feature_schema(spatial_side=0, state_encoding="legacy", history_mode="none"):
    _validate_encoding_options(spatial_side, state_encoding, history_mode)
    if history_mode == "one_transition":
        return (
            "smolvlm-one-transition-last-token-spatial-rgb-continuous-proprio-v5"
            if spatial_side else "smolvlm-one-transition-last-token-continuous-proprio-v5"
        )
    if state_encoding == "continuous":
        return (
            "smolvlm-last-token-spatial-rgb-continuous-proprio-v4" if spatial_side
            else "smolvlm-last-token-continuous-proprio-v4"
        )
    return (
        "smolvlm-last-token-spatial-rgb-proprio-v2" if spatial_side
        else "smolvlm-last-token-proprio-v1"
    )


def _validate_encoding_options(
    spatial_side, state_encoding, history_mode="none", action_contract="bounded",
):
    if type(spatial_side) is not int or not 0 <= spatial_side <= 64:
        raise ValueError("spatial_side must be an integer between 0 and 64")
    if state_encoding not in ("legacy", "continuous"):
        raise ValueError("state_encoding must be legacy or continuous")
    if history_mode not in ("none", "one_transition"):
        raise ValueError("history_mode must be none or one_transition")
    if history_mode == "one_transition" and state_encoding != "continuous":
        raise ValueError("One-transition vision history requires continuous state encoding")
    if action_contract not in ("bounded", "upstream"):
        raise ValueError("action_contract must be bounded or upstream")


def encoder_preprocessing_manifest(
    model_id, revision, semantic_dim, spatial_side=0, state_encoding="legacy",
    history_mode="none", action_contract="bounded",
):
    """Pure preprocessing contract for checkpoint/export validation; loads no model."""
    _validate_encoding_options(spatial_side, state_encoding, history_mode, action_contract)
    if type(semantic_dim) is not int or semantic_dim < 1:
        raise ValueError("semantic_dim must be a positive integer")
    continuous = state_encoding == "continuous"
    proprio_dim = 11 if continuous else 7
    result = dict(
        model_id=model_id, revision=revision, semantic_dim=semantic_dim,
        feature_dim=semantic_dim + 6 * spatial_side**2 + proprio_dim,
        pooling="last_nonpadding_token", camera_order=["agentview", "wrist"],
        image_longest_edge=512, image_splitting=False, image_color_mode="RGB",
        feature_schema=vlm_feature_schema(spatial_side, state_encoding),
        feature_order=["vlm_last_nonpadding_token"]
        + (["agentview_rgb", "wrist_rgb"] if spatial_side else [])
        + (["proprio_xyz_sin_rpy_cos_rpy_gripper_width_command"] if continuous
           else ["proprio_arm_xyz_rpy_gripper_width"]),
        state_encoding=state_encoding, state_in_vlm_prompt=not continuous,
        proprio_dim=proprio_dim,
        proprio_fields=(
            ["x/20", "y/20", "z/20", "sin(roll)", "sin(pitch)", "sin(yaw)",
             "cos(roll)", "cos(pitch)", "cos(yaw)", "width/8", "gripper_command"]
            if continuous else
            ["x/20", "y/20", "z/20", "roll/pi", "pitch/pi", "yaw/pi", "width/8"]
        ),
        spatial_side=spatial_side,
        spatial_rgb=dict(
            enabled=bool(spatial_side), flatten_order="camera,height,width,RGB",
            normalization="uint8 / 255", resize="PIL bicubic",
            source="same rotated camera images supplied to the VLM",
        ),
        prompt_template=dict(
            camera_text=["Robot agentview camera:", "Robot wrist camera:"],
            content_order=["agentview_label", "agentview_image", "wrist_label", "wrist_image",
                           "task_and_optional_state"],
            task_prefix="Task: ",
            numeric_state_prefix=None if continuous else
            "\nRobot state (centimeters and radians): ",
            numeric_state_serialization=None if continuous else "json.dumps default options",
            motion_suffix="\nChoose the next robot motion to complete the task.",
            add_generation_prompt=True,
        ),
    )
    if continuous:
        result["gripper_command"] = dict(
            source="observation.context.gripper_command",
            required=True, range=[-1, 1],
            semantics="previous native actuator command: -1 close, +1 open; HOLD preserves it",
        )
    if history_mode == "one_transition":
        from .transition_history import TRANSITION_SCHEMA

        observation_dim = result["feature_dim"]
        result.update(
            observation_feature_dim=observation_dim,
            observation_feature_schema=result["feature_schema"],
            observation_feature_order=result["feature_order"],
            feature_dim=2 * observation_dim + 8,
            feature_schema=vlm_feature_schema(spatial_side, state_encoding, history_mode),
            feature_order=["previous_observation", "current_observation",
                           "previous_executed_action", "history_valid"],
            history_mode=history_mode,
            history=dict(
                schema=TRANSITION_SCHEMA,
                source="validated observation.context.previous_transition",
                frame_order=["previous", "current"],
                reset="previous equals current; previous action is zero; history_valid is zero",
                confirmed="previous raw observation and executed action; history_valid is one",
                action_fields=["x/20", "y/20", "z/20", "roll/pi", "pitch/pi", "yaw/pi",
                               "gripper_width/8"],
                action_dim=7,
                action_semantics=(
                    "confirmed raw upstream macro command; no future action"
                    if action_contract == "upstream"
                    else "confirmed clipped macro command; no future action"
                ),
                excluded=["actor", "outcome", "success", "teacher_reasoning", "object_state"],
            ),
        )
    if action_contract != "bounded":
        result["action_contract"] = action_contract
    return result


class FrozenVLMEncoder:
    def __init__(
        self, model_id=SMOLVLM_MODEL, revision=SMOLVLM_REVISION, device="cpu", cache_dir=None,
        spatial_side=0, state_encoding="legacy", history_mode="none", action_contract="bounded",
    ):
        _validate_encoding_options(spatial_side, state_encoding, history_mode, action_contract)
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.spatial_side = spatial_side
        self.state_encoding = state_encoding
        self.history_mode = history_mode
        self.action_contract = action_contract
        self.proprio_dim = 11 if state_encoding == "continuous" else 7
        self.device = torch.device(device)
        dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        self.processor = AutoProcessor.from_pretrained(
            model_id, revision=revision, cache_dir=cache_dir
        )
        # One patch per camera bounds encoder work without dropping either view.
        self.processor.image_processor.size = {"longest_edge": 512}
        self.processor.image_processor.do_image_splitting = False
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                model_id,
                revision=revision,
                cache_dir=cache_dir,
                torch_dtype=dtype,
                attn_implementation="sdpa",
            )
            .to(self.device)
            .eval()
        )
        self.model.requires_grad_(False)
        self.manifest = encoder_preprocessing_manifest(
            model_id, revision, self.model.config.text_config.hidden_size,
            spatial_side, state_encoding, history_mode, action_contract,
        )
        self.manifest.update(
            frozen=True, parameters=sum(p.numel() for p in self.model.parameters()),
        )
        self.feature_dim = self.manifest["feature_dim"]

    @torch.inference_mode()
    def encode(self, observation):
        if self.history_mode == "none":
            return self._encode_current(observation.context)
        from .transition_history import validate_transition_context

        # Validate before either model call. The encoder keeps no previous-frame
        # cache, so delayed labels and interleaved episodes cannot change history.
        prior = validate_transition_context(
            observation.context, allow_unbounded_actions=self.action_contract == "upstream",
        )
        current = self._encode_current(observation.context)
        if prior is None:
            previous, action, valid = current.copy(), np.zeros(7, dtype=np.float32), 0.
        else:
            previous = self._encode_current(prior["before"])
            command = prior["executed_action"]
            action = np.asarray(
                [command["arm"][name] for name in ARM] + [command["gripper"]["width"]],
                dtype=np.float32,
            ) / SCALE
            valid = 1.
        features = np.concatenate((previous, current, action, [valid])).astype(np.float32)
        if not np.isfinite(features).all():
            raise ValueError("Vision history features must be finite in float32")
        return features

    def _encode_current(self, context):
        if self.state_encoding == "continuous":
            command = context.get("gripper_command")
            if (
                isinstance(command, bool) or not isinstance(command, Real)
                or not np.isfinite(command) or not -1 <= command <= 1
            ):
                raise ValueError("Continuous state requires finite gripper_command in [-1, 1]")
        image_data = context.get("images")
        if not isinstance(image_data, (list, tuple)) or len(image_data) != 2:
            raise ValueError("Expected exactly two images: agentview and wrist cameras")
        images = [
            Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
            for data in image_data
        ]
        state = context["state"]
        task_text = "Task: " + context["instruction"]
        if self.state_encoding == "legacy":
            # Preserve old checkpoint tokenization and embeddings exactly.
            task_text += "\nRobot state (centimeters and radians): " + json.dumps(state)
        task_text += "\nChoose the next robot motion to complete the task."
        prompt = self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Robot agentview camera:"},
                        {"type": "image"},
                        {"type": "text", "text": "Robot wrist camera:"},
                        {"type": "image"},
                        {"type": "text", "text": task_text},
                    ],
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = self.processor(text=prompt, images=images, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
        output = self.model.model(**inputs, use_cache=False, return_dict=True)
        last = int(inputs["attention_mask"][0].nonzero()[-1])
        embedding = output.last_hidden_state[0, last].float().cpu().numpy()
        values = np.array([state["arm"][x] for x in ARM] + [state["gripper"]["width"]])
        if not np.isfinite(values).all():
            raise ValueError("Robot state must be finite")
        if self.state_encoding == "continuous":
            proprio = np.concatenate((
                values[:3] / SCALE[:3], np.sin(values[3:6]), np.cos(values[3:6]),
                values[6:] / SCALE[6:], [command],
            ))
        else:
            proprio = values / SCALE
        parts = [embedding]
        if self.spatial_side:
            # Preserve spatial camera information without privileged scene state.
            # Semantic, camera, and proprioceptive blocks retain an explicit order.
            parts.extend(
                np.asarray(image.resize(
                    (self.spatial_side, self.spatial_side), resample=Image.Resampling.BICUBIC,
                ), dtype=np.float32).reshape(-1) / 255
                for image in images
            )
        parts.append(proprio)
        features = np.concatenate(parts).astype(np.float32)
        if not np.isfinite(features).all():
            raise ValueError("Vision observation features must be finite in float32")
        return features


class VLMObservationEnvironment:
    """Keep teacher images intact while encoding the student's replay observations."""

    def __init__(self, env, encoder):
        self.env, self.encoder = env, encoder
        self.feature_dim = encoder.feature_dim
        self.action_dim, self.action_kind = env.action_dim, env.action_kind
        self.encode_enabled = True

    def _encode(self, observation, terminal=False):
        start = time.perf_counter()
        features = (
            self.encoder.encode(observation)
            if self.encode_enabled and not terminal
            else np.zeros(self.feature_dim, dtype=np.float32)
        )
        # CPU transfer in encode synchronizes the accelerator before the timer stops.
        context = dict(observation.context)
        context["student_encoding_ms"] = (time.perf_counter() - start) * 1000
        return Observation(features, context)

    def reset(self, seed):
        return self._encode(self.env.reset(seed))

    def step(self, action):
        observation, done, success = self.env.step(action)
        return self._encode(observation, terminal=done), done, success

    def step_with_actor(self, action, *, actor):
        from .execution_history import execute_action

        observation, done, success = execute_action(self.env, action, actor)
        return self._encode(observation, terminal=done), done, success

    def close(self):
        self.env.close()
