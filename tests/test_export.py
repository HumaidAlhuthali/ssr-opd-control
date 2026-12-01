import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from ssr_opd import export as exporter
from ssr_opd.export import export_checkpoint, external_encoder_metadata
from ssr_opd.policy import Student
from ssr_opd.simple_libero import FEATURE_FIELDS, FEATURE_SCHEMA, TASKS
from ssr_opd.vlm import (
    SMOLVLM_MODEL,
    SMOLVLM_REVISION,
    FrozenVLMEncoder,
    encoder_preprocessing_manifest,
)


def test_continuous_export_includes_action_selection_and_variable_batch(tmp_path):
    student = Student(6, 2, "samples", hidden=16)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        dict(model_spec=student.spec, model=student.state_dict(), config={"environment": "reach"}),
        checkpoint,
    )
    metadata = export_checkpoint(str(checkpoint), str(tmp_path / "export"))
    model = torch.export.load(tmp_path / "export/student.pt2").module()
    for size in (1, 4):
        assert model(torch.zeros(size, 6)).shape == (size, 2)
    assert metadata["handoff_included"] is False


@pytest.mark.parametrize("state_encoding,spatial_side", [
    ("legacy", 0), ("legacy", 16), ("continuous", 0), ("continuous", 16),
])
def test_vlm_export_preserves_complete_preprocessing_contract_without_loading_encoder(
    tmp_path, monkeypatch, state_encoding, spatial_side,
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Export must not construct or download the VLM encoder")

    monkeypatch.setattr(FrozenVLMEncoder, "__init__", forbidden)
    proprio_dim = 11 if state_encoding == "continuous" else 7
    feature_dim = 576 + 6 * spatial_side**2 + proprio_dim
    student = Student(feature_dim, 7, "samples", hidden=8, components=2,
                      gripper_mode="categorical", feature_normalization="standardize")
    student.fit_input_normalizer(torch.randn(4, feature_dim))
    config = dict(environment="pear_libero", student_encoder="smolvlm",
                  vlm_model=SMOLVLM_MODEL, vlm_revision=SMOLVLM_REVISION,
                  vlm_spatial_side=spatial_side)
    # Older checkpoints have no state-encoding field; their exact legacy contract remains explicit.
    if state_encoding == "continuous":
        config["vlm_state_encoding"] = state_encoding
    checkpoint = tmp_path / "checkpoint.pt"
    state = dict(model_spec=student.spec, model=student.state_dict(), config=config,
                 input_calibration={"kind": "unit-test-calibration", "calibration_observations": 4})
    if state_encoding == "continuous":
        state["encoder_manifest"] = dict(encoder_preprocessing_manifest(
            SMOLVLM_MODEL, SMOLVLM_REVISION, 576, spatial_side, state_encoding,
        ), frozen=True)
    torch.save(state, checkpoint)
    metadata = export_checkpoint(str(checkpoint), str(tmp_path / "export"))
    assert json.loads((tmp_path / "export/metadata.json").read_text()) == metadata
    assert metadata["input_normalization"]["calibration"] == state["input_calibration"]
    contract = metadata["external_encoder"]
    assert contract["state_encoding"] == state_encoding
    assert contract["spatial_side"] == spatial_side
    assert contract["feature_dim"] == feature_dim
    assert contract["semantic_dim"] == 576
    assert contract["proprio_dim"] == proprio_dim
    assert contract["proprio_fields"][9 if state_encoding == "continuous" else 6] == "width/8"
    assert contract["camera_order"] == ["agentview", "wrist"]
    assert contract["spatial_rgb"]["flatten_order"] == "camera,height,width,RGB"
    assert contract["spatial_rgb"]["enabled"] == bool(spatial_side)
    assert contract["state_in_vlm_prompt"] == (state_encoding == "legacy")
    assert (contract["prompt_template"]["numeric_state_prefix"] is not None) == (
        state_encoding == "legacy"
    )
    assert contract == dict(encoder_preprocessing_manifest(
        SMOLVLM_MODEL, SMOLVLM_REVISION, 576, spatial_side, state_encoding,
    ), frozen=True)
    if state_encoding == "continuous":
        assert contract["feature_schema"].endswith("continuous-proprio-v4")
        assert contract["proprio_fields"][3:9] == [
            "sin(roll)", "sin(pitch)", "sin(yaw)", "cos(roll)", "cos(pitch)", "cos(yaw)",
        ]
        assert contract["proprio_fields"][-1] == "gripper_command"
        assert contract["gripper_command"]["required"] is True
        assert contract["gripper_command"]["range"] == [-1, 1]
    else:
        assert contract["feature_schema"].endswith("proprio-v2" if spatial_side else "proprio-v1")
        assert contract["proprio_fields"][3:6] == ["roll/pi", "pitch/pi", "yaw/pi"]
    exported = torch.export.load(tmp_path / "export/student.pt2").module()
    inputs = torch.randn(3, feature_dim)
    torch.testing.assert_close(exported(inputs), student.deterministic_action_tensor(inputs))


def test_export_rejects_a_saved_manifest_with_a_different_feature_schema():
    state = dict(
        config=dict(student_encoder="smolvlm", vlm_model=SMOLVLM_MODEL,
                    vlm_revision=SMOLVLM_REVISION, vlm_state_encoding="continuous",
                    vlm_spatial_side=16),
        model_spec=dict(feature_dim=2123),
        encoder_manifest=dict(feature_schema="smolvlm-last-token-spatial-rgb-proprio-v2",
                              semantic_dim=576, feature_dim=2123),
    )
    with pytest.raises(ValueError, match="feature_schema"):
        external_encoder_metadata(state)
    state["encoder_manifest"] = dict(
        feature_schema="smolvlm-last-token-spatial-rgb-continuous-proprio-v4", parameters=123,
        semantic_dim=576, feature_dim=2123,
    )
    assert external_encoder_metadata(state)["parameters"] == 123


def test_export_does_not_infer_a_new_schema_from_an_unidentified_continuous_checkpoint():
    state = dict(
        config=dict(student_encoder="smolvlm", vlm_model=SMOLVLM_MODEL,
                    vlm_revision=SMOLVLM_REVISION, vlm_state_encoding="continuous",
                    vlm_spatial_side=16),
        model_spec=dict(feature_dim=2122),
    )
    with pytest.raises(ValueError, match="requires its saved encoder manifest"):
        external_encoder_metadata(state)
    state["encoder_manifest"] = encoder_preprocessing_manifest(
        SMOLVLM_MODEL, SMOLVLM_REVISION, 576, 16, "continuous",
    )
    with pytest.raises(ValueError, match="input dimension"):
        external_encoder_metadata(state)


@pytest.fixture
def controlled_checkpoint(tmp_path):
    # These are recorded student-visited inputs from the qualified v4 run, not
    # synthetic Gaussian vectors. The fixture includes its original checkpoint SHA.
    replay_fixture = json.loads((Path(__file__).parent / "fixtures/simple_libero_replay_v4.json")
                                .read_text())
    assert replay_fixture["feature_schema"] == FEATURE_SCHEMA
    features = torch.tensor(replay_fixture["features"], dtype=torch.float32)
    std = [.01, .01, .01, .002, .002, .002]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        student = Student(len(FEATURE_FIELDS), 7, "samples", hidden=8, components=1,
                          gripper_mode="categorical", feature_normalization="standardize",
                          covariance_mode="fixed", fixed_action_std=std,
                          separate_gripper_body=True)
    scale = torch.tensor([.1 if "_minus_" in name or name.startswith("sin_") else 1.
                          for name in FEATURE_FIELDS])
    student.input_normalizer.configure_fixed(torch.zeros(len(FEATURE_FIELDS)), scale,
                                             feature_schema=FEATURE_SCHEMA)
    state = dict(
        kind="controlled_privileged_state_libero_opd", model_spec=student.spec,
        model=student.state_dict(), input_calibration=student.input_normalizer.calibration_metadata,
        config=dict(tasks=["cream_cheese"], hidden=8, action_std=std, separate_gripper_body=True,
                    feature_schema=FEATURE_SCHEMA,
                    task_contracts={"cream_cheese": copy.deepcopy(TASKS["cream_cheese"])}),
        replay=[features],
    )
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(state, checkpoint)
    sources = {name: hashlib.sha256((exporter.PROJECT_ROOT / name).read_bytes()).hexdigest()
               for name in exporter.CONTROLLED_SOURCES}
    (tmp_path / "source_hashes.json").write_text(json.dumps(sources))
    return checkpoint, state, student, features


def test_controlled_export_roundtrip_matches_actual_replay_with_separate_gripper(
    controlled_checkpoint, tmp_path, monkeypatch,
):
    checkpoint, state, student, features = controlled_checkpoint

    def forbidden(*args, **kwargs):
        pytest.fail("State-only export must not construct a vision encoder")

    monkeypatch.setattr(FrozenVLMEncoder, "__init__", forbidden)
    output = tmp_path / "export"
    metadata = export_checkpoint(str(checkpoint), str(output))
    restored = torch.export.load(output / "student.pt2").module()
    for size in (1, 3):
        actual = restored(features[:size])
        expected = student.deterministic_action_tensor(features[:size])
        torch.testing.assert_close(actual, expected)
        assert torch.equal(actual[:, -1], expected[:, -1])
    # If preprocessing were accidentally omitted, these real state inputs
    # would produce different arm commands with the same fixed network weights.
    unnormalized = Student(**student.spec)
    unnormalized.load_state_dict(student.state_dict())
    unnormalized.input_normalizer.scale.fill_(1)
    assert not torch.allclose(restored(features)[:, :6],
                              unnormalized.deterministic_action_tensor(features)[:, :6])
    assert metadata["environment"] == "native_libero"
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert metadata["source_checkpoint_sha256"] == checkpoint_sha
    artifact_sha = hashlib.sha256((output / "student.pt2").read_bytes()).hexdigest()
    assert metadata["artifact_sha256"] == artifact_sha
    assert metadata["artifact_scope"] == "student_policy" and metadata["handoff_included"] is False
    assert metadata["external_encoder"] is None
    assert metadata["task_contracts"] == state["config"]["task_contracts"]
    assert metadata["native_task_scores"] == {"cream_cheese": True}
    assert metadata["observation_contract"]["feature_fields"] == list(FEATURE_FIELDS)
    assert metadata["observation_contract"]["feature_schema"] == FEATURE_SCHEMA
    assert metadata["observation_contract"]["feature_construction_included"] is False
    assert metadata["model_architecture"]["separate_gripper_body"] is True
    assert metadata["parameter_count"] == sum(p.numel() for p in student.parameters())
    assert metadata["checkpoint_model_spec"] == state["model_spec"]
    assert metadata["input_normalization"]["included_in_artifact"] is True
    assert metadata["input_normalization"]["calibration"] == state["input_calibration"]
    assert metadata["parity_verification"]["kind"] == "stored_student_replay"
    assert metadata["parity_verification"]["batch_sizes"] == [1, 3]
    assert metadata["parity_verification"]["loaded_artifact_verified"] is True
    assert metadata["parity_verification"]["exact_gripper_match"] is True
    assert json.loads((output / "metadata.json").read_text()) == metadata


def test_controlled_legacy_shared_body_spec_exports_without_inventing_a_branch(
    controlled_checkpoint, tmp_path,
):
    checkpoint, state, student, features = controlled_checkpoint
    spec = dict(student.spec)
    spec.pop("separate_gripper_body")
    legacy = Student(**spec)
    legacy.input_normalizer.load_state_dict(student.input_normalizer.state_dict())
    state.update(model_spec=legacy.spec, model=legacy.state_dict())
    state["config"].pop("separate_gripper_body")
    torch.save(state, checkpoint)
    output = tmp_path / "legacy-controlled-export"
    metadata = export_checkpoint(str(checkpoint), str(output))
    assert metadata["model_architecture"]["separate_gripper_body"] is False
    assert "separate_gripper_body" not in metadata["checkpoint_model_spec"]
    restored = torch.export.load(output / "student.pt2").module()
    torch.testing.assert_close(restored(features), legacy.deterministic_action_tensor(features))


@pytest.mark.parametrize("change", ["schema", "task", "encoder", "branch", "calibration",
                                    "physical_buffer", "replay", "source"])
def test_controlled_export_rejects_incompatible_provenance_before_artifact(
    controlled_checkpoint, tmp_path, change,
):
    checkpoint, state, _, _ = controlled_checkpoint
    if change == "schema":
        state["config"]["feature_schema"] = "old-feature-schema"
    elif change == "task":
        state["config"]["task_contracts"]["cream_cheese"]["native_task"] = False
    elif change == "encoder":
        state["config"]["student_encoder"] = "smolvlm"
    elif change == "branch":
        state["config"]["separate_gripper_body"] = False
    elif change == "calibration":
        state["input_calibration"]["mean"][0] = 1.
    elif change == "physical_buffer":
        state["model"]["input_normalizer.scale"][0] = .001
    elif change == "replay":
        state["replay"][0] = state["replay"][0][:2]
    else:
        manifest = tmp_path / "source_hashes.json"
        sources = json.loads(manifest.read_text())
        sources["src/ssr_opd/simple_libero.py"] = "0" * 64
        manifest.write_text(json.dumps(sources))
    torch.save(state, checkpoint)
    output = tmp_path / "rejected-export"
    with pytest.raises(ValueError):
        export_checkpoint(str(checkpoint), str(output))
    assert not (output / "student.pt2").exists()
