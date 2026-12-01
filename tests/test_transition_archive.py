"""Synthetic prior-transition archives; never robot performance evidence."""

import base64
import copy
import io
import json

import numpy as np
import pytest
from PIL import Image

from ssr_opd.observation_archive import load_labeled_observation, save_labeled_observation
from ssr_opd.pear import encode_action
from ssr_opd.transition_history import (
    EPISODE_KEY,
    OBSERVATION_KEY,
    PRIOR_KEY,
    confirmed_transition,
)
from ssr_opd.types import Observation, TeacherTarget


def image(color):
    stream = io.BytesIO()
    Image.new("RGB", (512, 512), color).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode()


def transition():
    before = dict(
        instruction="move the robot", images=[image("red"), image("blue")],
        state=dict(arm=dict(x=1., y=2., z=3., roll=0., pitch=0., yaw=0.),
                   gripper=dict(width=8.)),
        native_steps=0, native_step_limit=220, gripper_command=1.,
        **{EPISODE_KEY: "episode-a", OBSERVATION_KEY: 0, PRIOR_KEY: None},
    )
    after = copy.deepcopy(before)
    after["images"] = [image("green"), image("yellow")]
    after["native_steps"], after[OBSERVATION_KEY] = 5, 1
    after["state"]["arm"]["x"] = 2.
    after[PRIOR_KEY] = confirmed_transition(
        before, encode_action(np.array([.05, 0, 0, 0, 0, 0, 0])), after, "student",
    )
    return Observation(np.arange(7, dtype=np.float32), after)


def metadata():
    return dict(behavior="student", policy_version=0, teacher_samples=2,
                teacher_context_mode="one_transition", teacher_context_sha256="a" * 64)


def target():
    return TeacherTarget("samples", np.zeros((2, 7), dtype=np.float32))


def test_transition_archive_roundtrip_keeps_prior_blobs_flat_and_exact(tmp_path):
    observation = transition()
    unchanged = copy.deepcopy(observation.context)
    saved = save_labeled_observation(tmp_path, "episode:1", observation, target(), metadata())
    restored, labels, info = load_labeled_observation(tmp_path, "episode:1")
    assert observation.context == unchanged  # Publishing descriptors cannot mutate caller history.
    assert restored.context == unchanged
    assert info == metadata()
    assert np.array_equal(labels.values, target().values)
    record = json.loads(saved["record"].read_text())
    assert record["schema_version"] == 2
    prior_images = record["context"][PRIOR_KEY]["before"]["images"]
    assert len(prior_images) == 2
    assert all(set(ref) == {"path", "sha256", "width", "height"} for ref in prior_images)
    assert len(list((tmp_path / "blobs").glob("*.png"))) == 4
    assert PRIOR_KEY not in record["context"][PRIOR_KEY]["before"]


def test_reset_transition_archive_has_no_fabricated_prior_images(tmp_path):
    observation = transition()
    context = copy.deepcopy(observation.context[PRIOR_KEY]["before"])
    context[PRIOR_KEY] = None
    observation.context = context
    saved = save_labeled_observation(tmp_path, "reset", observation, target(), metadata())
    restored, _, _ = load_labeled_observation(tmp_path, "reset")
    assert restored.context == context
    assert json.loads(saved["record"].read_text())["schema_version"] == 2
    assert len(list((tmp_path / "blobs").glob("*.png"))) == 2


def test_corrupt_prior_png_cannot_be_used_as_verified_replay(tmp_path):
    saved = save_labeled_observation(tmp_path, "row", transition(), target(), metadata())
    record = json.loads(saved["record"].read_text())
    path = tmp_path / record["context"][PRIOR_KEY]["before"]["images"][0]["path"]
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_labeled_observation(tmp_path, "row")


@pytest.mark.parametrize("field", ["teacher_context_mode", "teacher_context_sha256"])
def test_prior_context_without_teacher_protocol_is_rejected_before_publish(tmp_path, field):
    provenance = metadata()
    del provenance[field]
    with pytest.raises(ValueError, match="context contract"):
        save_labeled_observation(tmp_path, "row", transition(), target(), provenance)
    assert not list(tmp_path.rglob("*.json"))


def test_binding_rejects_prior_from_another_current_observation(tmp_path):
    observation = transition()
    observation.context["images"][0] = image("white")
    with pytest.raises(ValueError, match="exact current observation"):
        save_labeled_observation(tmp_path, "row", observation, target(), metadata())
