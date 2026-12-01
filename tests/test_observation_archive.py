import base64
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from ssr_opd.observation_archive import load_labeled_observation, save_labeled_observation
from ssr_opd.types import Observation, TeacherTarget


def fixture():
    images = []
    for color in ("red", "blue"):
        buffer = io.BytesIO()
        Image.new("RGB", (12, 10), color).save(buffer, format="PNG")
        images.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
    observation = Observation(np.array([1.25, -0.0, 4.125], dtype=np.float64), dict(
        instruction="put the black bowl on the plate", images=images,
        state={
            "arm": dict(x=10.1, y=-12.4, z=3.0, roll=0.0, pitch=0.0, yaw=0.0),
            "gripper": dict(width=8.0),
        },
        native_steps=12, native_step_limit=220, motion_outcome="reached", gripper_command=1.0,
    ))
    target = TeacherTarget("samples", np.array([
        [0.2, -0.3, 0.1, 0, 0, 0, 0], [0.1, -0.2, 0, 0, 0, 0, -1],
    ], dtype=np.float32))
    metadata = dict(
        behavior="student", policy_version=2, iteration=3, episode_id="episode-2", trial_id=0,
        feature_schema="spatial-v1", encoder_spatial_side=4,
        executed_action=[0.1, 0.2, 0, 0, 0, 0, 0], action_selection="sample",
        native_steps_after=18, success_after=False, motion_outcome="reached",
    )
    return observation, target, metadata


def test_roundtrip_preserves_lossless_images_features_targets_and_provenance(tmp_path):
    observation, target, metadata = fixture()
    paths = save_labeled_observation(tmp_path, "7:3:2:1", observation, target, metadata)
    restored, label, info = load_labeled_observation(tmp_path, "7:3:2:1")
    assert restored.context == observation.context
    assert restored.features.dtype == observation.features.dtype
    assert restored.features.tobytes() == observation.features.tobytes()
    assert label.kind == target.kind and label.values.dtype == target.values.dtype
    assert label.values.tobytes() == target.values.tobytes()
    assert info == metadata
    manifest = paths["record"].read_text()
    for original, path in zip(observation.context["images"], paths["images"], strict=True):
        assert path.read_bytes() == base64.b64decode(original)
        assert original not in manifest
    assert json.loads(manifest)["camera_order"] == ["agentview", "wrist"]


def test_identical_save_is_idempotent_and_shared_images_are_deduplicated(tmp_path):
    observation, target, metadata = fixture()
    first = save_labeled_observation(tmp_path, "first", observation, target, metadata)
    modified_at = first["record"].stat().st_mtime_ns
    again = save_labeled_observation(tmp_path, "first", observation, target, metadata)
    assert first == again and first["record"].stat().st_mtime_ns == modified_at
    second = save_labeled_observation(tmp_path, "second", observation, target, metadata)
    assert first["images"] == second["images"]
    assert len(list((tmp_path / "blobs").glob("*.png"))) == 2


def test_legacy_encoder_without_spatial_bypass_can_be_archived(tmp_path):
    observation, target, metadata = fixture()
    metadata.update(encoder_spatial_side=0, feature_schema="smolvlm-last-token-v1")
    save_labeled_observation(tmp_path, "legacy", observation, target, metadata)
    _, _, restored = load_labeled_observation(tmp_path, "legacy")
    assert restored["encoder_spatial_side"] == 0


@pytest.mark.parametrize("field", ["target", "features", "metadata", "context"])
def test_conflicting_uid_cannot_replace_any_existing_content(tmp_path, field):
    observation, target, metadata = fixture()
    paths = save_labeled_observation(tmp_path, "same", observation, target, metadata)
    original_files = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    if field == "target":
        target.values[0, 0] += 1
    elif field == "features":
        observation.features[0] += 1
    elif field == "metadata":
        metadata["policy_version"] += 1
    else:
        observation.context["instruction"] = "different task"
    with pytest.raises(FileExistsError, match="UID"):
        save_labeled_observation(tmp_path, "same", observation, target, metadata)
    assert original_files == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert paths["record"].exists()


@pytest.mark.parametrize("artifact", ["image", "features", "target", "record"])
def test_loading_detects_corruption_in_every_archived_artifact(tmp_path, artifact):
    observation, target, metadata = fixture()
    paths = save_labeled_observation(tmp_path, "corrupt", observation, target, metadata)
    path = paths["images"][0] if artifact == "image" else paths[artifact]
    if artifact == "record":
        record = json.loads(path.read_text())
        record["metadata"]["policy_version"] += 1
        path.write_text(json.dumps(record))
    else:
        path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="hash|checksum"):
        load_labeled_observation(tmp_path, "corrupt")


def test_uid_cannot_escape_the_archive(tmp_path):
    observation, target, metadata = fixture()
    uid = "../../outside:robot/observation"
    paths = save_labeled_observation(tmp_path, uid, observation, target, metadata)
    assert paths["record"].parent == tmp_path / "observations"
    _, _, restored = load_labeled_observation(tmp_path, uid)
    assert restored == metadata


@pytest.mark.parametrize("invalid", ["credential", "context_secret", "nan", "image", "object"])
def test_invalid_or_unknown_fields_fail_before_creating_archive(tmp_path, invalid, monkeypatch):
    observation, target, metadata = fixture()
    monkeypatch.setenv("PEAR_API_KEY", "must-not-be-archived")
    if invalid == "credential":
        metadata["api_key"] = "must-not-be-archived"
    elif invalid == "context_secret":
        observation.context["authorization"] = "must-not-be-archived"
    elif invalid == "nan":
        observation.features[0] = np.nan
    elif invalid == "image":
        observation.context["images"][0] = base64.b64encode(b"not PNG").decode()
    else:
        observation.features = np.array([{"not": "numeric"}], dtype=object)
    output = tmp_path / "not-created"
    with pytest.raises(ValueError):
        save_labeled_observation(output, "invalid", observation, target, metadata)
    assert not output.exists()


def test_simultaneous_identical_saves_publish_one_valid_record(tmp_path):
    observation, target, metadata = fixture()

    def save(_):
        return save_labeled_observation(tmp_path, "concurrent", observation, target, metadata)

    with ThreadPoolExecutor(max_workers=3) as workers:
        results = list(workers.map(save, range(3)))
    assert all(result == results[0] for result in results)
    restored, label, _ = load_labeled_observation(tmp_path, "concurrent")
    np.testing.assert_array_equal(restored.features, observation.features)
    np.testing.assert_array_equal(label.values, target.values)
    assert not list(tmp_path.rglob(".archive-*"))
