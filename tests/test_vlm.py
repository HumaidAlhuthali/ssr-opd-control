from copy import deepcopy

import numpy as np
import pytest

from ssr_opd.config import Config
from ssr_opd.types import Observation
from ssr_opd.vlm import VLMObservationEnvironment


@pytest.fixture
def stub_vlm(monkeypatch):
    """Exercise feature encoding without downloading a model in unit tests."""
    from types import SimpleNamespace

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    class Batch(dict):
        def to(self, device):
            return Batch({name: value.to(device) for name, value in self.items()})

    class Processor:
        image_processor = SimpleNamespace()

        def apply_chat_template(self, messages, **kwargs):
            self.messages = deepcopy(messages)
            return "robot prompt"

        def __call__(self, *, text, images, return_tensors):
            assert len(images) == 2
            return Batch(
                pixel_values=torch.zeros(1, 2, 3, 2, 2),
                attention_mask=torch.tensor([[1, 1, 0]]),
            )

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=3))

        @property
        def dtype(self):
            return self.weight.dtype

        @property
        def model(self):
            return self

        def forward(self, **kwargs):
            return SimpleNamespace(last_hidden_state=torch.tensor(
                [[[9., 8., 7.], [1., 2., 3.], [90., 90., 90.]]], device=self.weight.device,
            ))

    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a, **kw: Processor())
    monkeypatch.setattr(AutoModelForImageTextToText, "from_pretrained", lambda *a, **kw: Model())


def camera_observation():
    from PIL import Image

    from ssr_opd.pear import ARM, image_to_base64

    camera1 = np.array([[[255, 0, 0], [0, 255, 0]],
                        [[0, 0, 255], [255, 255, 255]]], dtype=np.uint8)
    camera2 = np.full((2, 2, 3), [0, 128, 255], dtype=np.uint8)
    return Observation(np.zeros(1), dict(
        images=[image_to_base64(Image.fromarray(p)) for p in (camera1, camera2)],
        state=dict(arm=dict(zip(ARM, (20, 40, 60, np.pi, 0, -np.pi), strict=True)),
                   gripper=dict(width=4)), instruction="lift the bowl",
        gripper_command=1.,
    ))


def test_spatial_bypass_preserves_legacy_semantics_and_proprioception(stub_vlm):
    from ssr_opd.vlm import FrozenVLMEncoder

    observation = camera_observation()
    legacy, spatial = FrozenVLMEncoder(), FrozenVLMEncoder(spatial_side=2)
    old_features, new_features = legacy.encode(observation), spatial.encode(observation)
    expected_proprio = np.array([1, 2, 3, 1, 0, -1, .5], dtype=np.float32)
    np.testing.assert_allclose(old_features, np.r_[np.array([1, 2, 3]), expected_proprio])
    np.testing.assert_array_equal(new_features[:3], old_features[:3])
    np.testing.assert_array_equal(new_features[-7:], old_features[-7:])
    expected_pixels = np.array([
        1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1,
        *([0, 128 / 255, 1] * 4),
    ], dtype=np.float32)
    np.testing.assert_array_equal(new_features[3:-7], expected_pixels)
    assert old_features.dtype == new_features.dtype == np.float32
    assert legacy.feature_dim == len(old_features) == 10
    assert spatial.feature_dim == len(new_features) == 34
    assert spatial.manifest["feature_schema"] != legacy.manifest["feature_schema"]
    assert spatial.manifest["spatial_rgb"]["flatten_order"] == "camera,height,width,RGB"
    assert spatial.manifest["feature_order"] == [
        "vlm_last_nonpadding_token", "agentview_rgb", "wrist_rgb",
        "proprio_arm_xyz_rpy_gripper_width",
    ]


@pytest.mark.parametrize("images", [None, [], ["one camera"]])
def test_encoder_rejects_missing_camera_inputs(stub_vlm, images):
    from ssr_opd.vlm import FrozenVLMEncoder

    context = camera_observation().context
    context["images"] = images
    with pytest.raises(ValueError, match="Expected exactly two images"):
        FrozenVLMEncoder(spatial_side=16).encode(Observation(np.zeros(1), context))


@pytest.mark.parametrize("side", [-1, True, 1.5, 65])
def test_spatial_side_is_bounded_before_model_loading(side):
    from ssr_opd.vlm import FrozenVLMEncoder

    with pytest.raises(ValueError, match="spatial_side"):
        FrozenVLMEncoder(spatial_side=side)


def test_continuous_state_excludes_numbers_from_prompt_and_has_circular_angles(stub_vlm):
    from ssr_opd.vlm import FrozenVLMEncoder

    encoder = FrozenVLMEncoder(spatial_side=2, state_encoding="continuous")
    observation = camera_observation()
    observation.context["state"]["arm"]["roll"] = -3.14
    first = encoder.encode(observation)
    first_prompt = deepcopy(encoder.processor.messages)
    observation.context["state"]["arm"]["roll"] = 3.14
    second = encoder.encode(observation)
    assert encoder.processor.messages == first_prompt
    assert "Robot state" not in first_prompt[0]["content"][-1]["text"]
    np.testing.assert_array_equal(first[:-11], second[:-11])
    assert np.linalg.norm(first[-11:] - second[-11:]) == pytest.approx(0.0031853058)
    assert encoder.feature_dim == len(first) == 3 + 24 + 11
    assert encoder.manifest["state_in_vlm_prompt"] is False
    assert encoder.manifest["feature_schema"].endswith("continuous-proprio-v4")
    assert encoder.manifest["proprio_fields"][3:6] == ["sin(roll)", "sin(pitch)", "sin(yaw)"]
    assert encoder.manifest["proprio_fields"][6:9] == ["cos(roll)", "cos(pitch)", "cos(yaw)"]
    np.testing.assert_allclose(first[-11:][:3], [1, 2, 3])
    np.testing.assert_array_equal(first[-2:], [.5, 1])
    for field in ("roll", "pitch", "yaw"):
        observation.context["state"]["arm"][field] += 2 * np.pi
    equivalent = encoder.encode(observation)
    np.testing.assert_allclose(equivalent, second, rtol=0, atol=1e-7)


def test_continuous_state_distinguishes_native_gripper_command_at_same_width(stub_vlm):
    from ssr_opd.vlm import FrozenVLMEncoder

    encoder = FrozenVLMEncoder(spatial_side=2, state_encoding="continuous")
    observation = camera_observation()
    opened = encoder.encode(observation)
    first_prompt = deepcopy(encoder.processor.messages)
    observation.context["gripper_command"] = -1.
    closed = encoder.encode(observation)
    np.testing.assert_array_equal(opened[:-1], closed[:-1])
    assert (opened[-1], closed[-1]) == (1., -1.)
    assert encoder.processor.messages == first_prompt
    assert encoder.manifest["proprio_fields"][-2:] == ["width/8", "gripper_command"]


@pytest.mark.parametrize("command", [None, True, "1", np.nan, np.inf, -1.01, 1.01])
def test_continuous_state_rejects_missing_invalid_gripper_command(stub_vlm, command):
    from ssr_opd.vlm import FrozenVLMEncoder

    observation = camera_observation()
    if command is None:
        del observation.context["gripper_command"]
    else:
        observation.context["gripper_command"] = command
    encoder = FrozenVLMEncoder(state_encoding="continuous")
    with pytest.raises(ValueError, match="gripper_command"):
        encoder.encode(observation)
    assert not hasattr(encoder.processor, "messages")  # fail before model processing


def test_pure_preprocessing_manifest_matches_loaded_encoder_without_model_metadata(stub_vlm):
    from ssr_opd.vlm import FrozenVLMEncoder, encoder_preprocessing_manifest

    encoder = FrozenVLMEncoder(spatial_side=16, state_encoding="continuous")
    pure = encoder_preprocessing_manifest(
        encoder.manifest["model_id"], encoder.manifest["revision"], 3,
        spatial_side=16, state_encoding="continuous",
    )
    assert pure == {key: value for key, value in encoder.manifest.items()
                    if key not in ("parameters", "frozen")}
    real = encoder_preprocessing_manifest("model", "revision", 576, 16, "continuous")
    assert real["feature_dim"] == 2123 and real["proprio_dim"] == 11
    assert real["image_splitting"] is False
    assert real["image_color_mode"] == "RGB"


def test_legacy_state_prompt_and_feature_output_are_preserved(stub_vlm):
    import json

    from ssr_opd.vlm import FrozenVLMEncoder

    observation = camera_observation()
    del observation.context["gripper_command"]  # legacy observations remain accepted
    encoder = FrozenVLMEncoder()
    implicit = encoder.encode(observation)
    expected_text = (
        "Task: " + observation.context["instruction"]
        + "\nRobot state (centimeters and radians): " + json.dumps(observation.context["state"])
        + "\nChoose the next robot motion to complete the task."
    )
    assert encoder.processor.messages[0]["content"][-1]["text"] == expected_text
    explicit = FrozenVLMEncoder(state_encoding="legacy").encode(observation)
    np.testing.assert_array_equal(implicit, explicit)
    assert encoder.manifest["state_in_vlm_prompt"] is True
    assert encoder.manifest["proprio_dim"] == 7


def test_continuous_state_config_is_explicit_and_invalid_modes_fail_before_loading():
    from ssr_opd.vlm import FrozenVLMEncoder

    assert Config().vlm_state_encoding == "legacy"
    with pytest.raises(ValueError, match="VLM student"):
        Config(vlm_state_encoding="continuous")
    with pytest.raises(ValueError, match="vlm_state_encoding"):
        Config(vlm_state_encoding="invalid")
    with pytest.raises(ValueError, match="state_encoding"):
        FrozenVLMEncoder(state_encoding="invalid")


def history_observations():
    from ssr_opd.transition_history import confirmed_transition

    before = camera_observation()
    before.context.update(robot_episode_id="episode-a", robot_observation_id=0,
                          native_steps=0, native_step_limit=220, previous_transition=None)
    after = deepcopy(before)
    after.context.update(robot_observation_id=1, native_steps=12, gripper_command=-1.)
    after.context["state"]["arm"]["x"] += 2
    after.context["images"] = list(reversed(after.context["images"]))
    command = dict(arm=dict(zip(
        ("x", "y", "z", "roll", "pitch", "yaw"), (2., -1., 0., 0., 0., .1), strict=True,
    )), gripper=dict(width=-8.))
    after.context["previous_transition"] = confirmed_transition(
        before.context, command, after.context, "student",
    )
    return before, after


def test_history_encoder_uses_exact_confirmed_frames_action_and_explicit_reset(stub_vlm):
    from ssr_opd.vlm import FrozenVLMEncoder, encoder_preprocessing_manifest

    before, after = history_observations()
    single = FrozenVLMEncoder(spatial_side=2, state_encoding="continuous")
    encoder = FrozenVLMEncoder(spatial_side=2, state_encoding="continuous",
                               history_mode="one_transition")
    initial, moved = encoder.encode(before), encoder.encode(after)
    width = single.feature_dim
    assert encoder.feature_dim == 2 * width + 8
    np.testing.assert_array_equal(initial[:width], single.encode(before))
    np.testing.assert_array_equal(initial[width:2 * width], single.encode(before))
    np.testing.assert_array_equal(initial[-8:], np.zeros(8))
    np.testing.assert_array_equal(moved[:width], single.encode(before))
    np.testing.assert_array_equal(moved[width:2 * width], single.encode(after))
    np.testing.assert_allclose(moved[-8:], [.1, -.05, 0, 0, 0, .1 / np.pi, -1, 1])
    manifest = encoder_preprocessing_manifest("model", "rev", 576, 16, "continuous",
                                               "one_transition")
    assert manifest["feature_dim"] == 4254
    assert manifest["observation_feature_dim"] == 2123
    assert manifest["semantic_dim"] == 576
    assert manifest["feature_schema"].endswith("-v5")
    assert encoder.manifest["history"]["action_fields"][-1] == "gripper_width/8"


def test_history_encoding_is_stateless_and_ignores_actor_and_privileged_extras(stub_vlm):
    from ssr_opd.vlm import FrozenVLMEncoder

    before, after = history_observations()
    encoder = FrozenVLMEncoder(spatial_side=2, state_encoding="continuous",
                               history_mode="one_transition")
    expected = encoder.encode(after)
    another = deepcopy(before)
    another.context["robot_episode_id"] = "episode-b"
    encoder.encode(another)
    np.testing.assert_array_equal(encoder.encode(after), expected)
    changed = deepcopy(after)
    changed.context["previous_transition"]["actor"] = "teacher"
    changed.context.update(success=True, object_positions=[999], teacher_reasoning="hidden",
                           future_action=[999])
    np.testing.assert_array_equal(encoder.encode(changed), expected)
    # Source transitions copy the before-state: later source mutations cannot leak.
    before.context["state"]["arm"]["x"] = 999
    np.testing.assert_array_equal(encoder.encode(after), expected)


@pytest.mark.parametrize("corruption", ["episode", "future", "current", "missing", "reset"])
def test_history_rejects_stale_unconfirmed_or_future_context_before_model(stub_vlm, corruption):
    from ssr_opd.vlm import FrozenVLMEncoder

    before, after = history_observations()
    if corruption == "episode":
        after.context["previous_transition"]["before"]["robot_episode_id"] = "other"
    elif corruption == "future":
        after.context["previous_transition"]["before"]["robot_observation_id"] = 2
    elif corruption == "current":
        after.context["state"]["arm"]["x"] += 1
    elif corruption == "missing":
        del after.context["previous_transition"]
    else:
        after.context = {
            **before.context, "previous_transition": after.context["previous_transition"],
        }
    encoder = FrozenVLMEncoder(spatial_side=2, state_encoding="continuous",
                               history_mode="one_transition")
    with pytest.raises(ValueError):
        encoder.encode(after)
    assert not hasattr(encoder.processor, "messages")


def test_history_options_fail_before_loading_and_default_manifest_is_unchanged(stub_vlm):
    from ssr_opd.vlm import FrozenVLMEncoder, encoder_preprocessing_manifest

    with pytest.raises(ValueError, match="history_mode"):
        FrozenVLMEncoder(history_mode="all")
    with pytest.raises(ValueError, match="continuous"):
        FrozenVLMEncoder(history_mode="one_transition")
    for encoding in ("legacy", "continuous"):
        implicit = encoder_preprocessing_manifest("m", "r", 576, 16, encoding)
        explicit = encoder_preprocessing_manifest("m", "r", 576, 16, encoding, "none")
        assert implicit == explicit and "history_mode" not in implicit


def test_proposed_history_manifest_and_existing_head_have_declared_size():
    from ssr_opd.policy import Student
    from ssr_opd.vlm import encoder_preprocessing_manifest

    manifest = encoder_preprocessing_manifest("m", "r", 576, 16, "continuous", "one_transition")
    student = Student(manifest["feature_dim"], 7, "samples", hidden=128, components=4,
                      gripper_mode="categorical", feature_normalization="standardize")
    assert manifest["feature_dim"] == 4254
    assert sum(parameter.numel() for parameter in student.parameters()) == 569408


def test_raw_confirmed_history_requires_explicit_upstream_encoder_contract(stub_vlm):
    from ssr_opd.transition_history import confirmed_transition
    from ssr_opd.vlm import FrozenVLMEncoder

    before, after = history_observations()
    command = deepcopy(after.context["previous_transition"]["executed_action"])
    command["arm"]["z"] = -24.5
    command["gripper"]["width"] = -10
    after.context["previous_transition"] = confirmed_transition(
        before.context, command, after.context, "teacher", allow_unbounded_actions=True,
    )
    bounded = FrozenVLMEncoder(state_encoding="continuous", history_mode="one_transition")
    with pytest.raises(ValueError, match="clipped robot macro"):
        bounded.encode(after)
    assert not hasattr(bounded.processor, "messages")
    upstream = FrozenVLMEncoder(state_encoding="continuous", history_mode="one_transition",
                                action_contract="upstream")
    features = upstream.encode(after)
    assert features[-6] == pytest.approx(-24.5 / 20)
    assert features[-2] == pytest.approx(-10 / 8)
    assert upstream.manifest["action_contract"] == "upstream"
    assert "raw upstream" in upstream.manifest["history"]["action_semantics"]


def test_robot_camera_context_survives_feature_encoding_and_terminal_skips_encoder():
    class Env:
        action_dim, action_kind = 7, "samples"
        closed = False

        def reset(self, seed):
            return Observation(
                np.zeros(3), {"images": ["camera1", "camera2"], "instruction": "lift"}
            )

        def step(self, action):
            return self.reset(0), True, True

        def close(self):
            self.closed = True

    class Encoder:
        feature_dim, calls = 5, 0

        def encode(self, observation):
            self.calls += 1
            assert observation.context["instruction"] == "lift"
            return np.arange(5, dtype=np.float32)

    raw, encoder = Env(), Encoder()
    wrapped = VLMObservationEnvironment(raw, encoder)
    obs = wrapped.reset(0)
    np.testing.assert_array_equal(obs.features, np.arange(5))
    assert obs.context["images"] == ["camera1", "camera2"]
    assert obs.context["student_encoding_ms"] >= 0
    _, done, success = wrapped.step(np.zeros(7))
    assert done and success and encoder.calls == 1
    wrapped.encode_enabled = False
    wrapped.reset(0)
    assert encoder.calls == 1
    wrapped.close()
    assert raw.closed


def test_vlm_cannot_be_mislabeled_as_a_toy_observation_encoder():
    with pytest.raises(ValueError, match="real robot camera"):
        Config(student_encoder="smolvlm", environment="pick_place")


def test_robot_recording_rejects_toy_checkpoint_before_opening_simulator(tmp_path):
    import torch

    from ssr_opd.robot_rollout import record_robot_rollout

    checkpoint = tmp_path / "toy.pt"
    output = tmp_path / "video"
    torch.save({"config": Config(environment="pick_place").to_dict()}, checkpoint)
    with pytest.raises(ValueError, match="requires a PEAR/LIBERO checkpoint"):
        record_robot_rollout(checkpoint, output)
    assert not output.exists()
