"""Coverage uses measured state and teacher labels, never task-solving oracle targets."""

import base64
import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ssr_opd.observation_archive import save_labeled_observation
from ssr_opd.types import Observation, TeacherTarget
from ssr_opd.vlm import SMOLVLM_MODEL, SMOLVLM_REVISION

SPEC = importlib.util.spec_from_file_location(
    "replay_coverage", Path(__file__).parents[1] / "scripts/report_replay_coverage.py"
)
coverage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(coverage)


def row(uid, width, commands, trial=0, episode="episode-0", step=0):
    actions = np.zeros((len(commands), 7))
    for i, (gripper, dz_cm) in enumerate(commands):
        actions[i, -1] = gripper
        actions[i, 2] = dz_cm / 20
    return coverage._row(
        uid, width, actions, trial=trial, episode=episode, step=step, behavior="student"
    )


def test_counts_separate_label_modes_width_bins_and_requested_vertical_motion():
    rows = [
        row("a", 0.4, [(-1, 0), (0, -6)]),
        row("b", 8, [(0, -5), (1, 2)], trial=1, episode="episode-1"),
        row("c", 3, [(-1e-9, -10)], trial=1, episode="episode-1", step=1),
    ]
    report = coverage.coverage_report(rows, {}, [0, 1, 2])
    total = report["total"]
    assert total["observations"] == 3
    assert total["teacher_samples"] == 5
    assert total["modes"] == dict(close=2, hold=2, open=1)
    assert total["width_bins"]["closed"]["modes"]["close"] == 1
    assert total["width_bins"]["intermediate"]["modes"]["close"] == 1
    assert total["width_bins"]["open"]["modes"]["close"] == 0
    assert total["requested_downward_more_than_threshold"] == 2  # exactly -5 is excluded
    assert total["requested_z_delta_cm_by_teacher_mode"]["hold"]["down"] == 2
    assert report["trials"]["missing"] == [2]
    assert report["per_trial"]["1"]["episodes"] == 1
    assert report["per_episode"]["episode-1"]["recorded_steps"] == [0, 1]
    codes = {reason["code"] for reason in report["readiness"]["reasons"]}
    assert "no_close_labels_from_open_gripper" in codes
    assert "all_close_labels_already_closed" not in codes
    assert report["readiness"]["long_run_authorized"] is False


def test_already_closed_close_labels_do_not_count_as_open_to_close_evidence():
    report = coverage.coverage_report(
        [
            row("a", 0.1, [(-1, 0)]),
            row("b", 0.4, [(-1, 0), (-1, 0)]),
            row("c", 7.9, [(0, -6)]),
        ],
        {},
        [0],
    )
    total = report["total"]
    assert total["modes"]["close"] == 3
    assert total["measured_width_cm_by_teacher_mode"]["close"]["max"] == 0.4
    assert {item["code"] for item in report["readiness"]["reasons"]} >= {
        "no_close_labels_from_open_gripper",
        "all_close_labels_already_closed",
    }


def test_width_boundary_and_mode_signs_are_exact_and_bins_are_not_a_success_gate():
    report = coverage.coverage_report(
        [
            row("closed", 1, [(1e-12, 0)]),
            row("open", 6, [(-1e-12, -6), (-0.0, 0)]),
        ],
        {},
        [0],
    )
    assert report["total"]["width_bins"]["closed"]["modes"]["open"] == 1
    assert report["total"]["width_bins"]["open"]["modes"] == dict(close=1, hold=1, open=0)
    assert report["readiness"]["status"] == "coverage_observed_not_validated"
    assert report["readiness"]["long_run_authorized"] is False


def test_missing_provenance_and_empty_replay_are_explicit():
    report = coverage.coverage_report(
        [
            row("unknown", 8, [(0, 0)], trial=None, episode=None, step=None),
        ],
        {},
        None,
    )
    assert report["trials"]["unknown_observations"] == 1
    assert "incomplete_coverage_provenance" in {
        item["code"] for item in report["readiness"]["reasons"]
    }
    empty = coverage.coverage_report([], {}, [0])
    assert empty["total"]["teacher_samples"] == 0
    assert empty["total"]["measured_width_cm_by_teacher_mode"]["close"] is None
    assert "empty_replay" in {item["code"] for item in empty["readiness"]["reasons"]}


def test_duplicate_uids_and_nonfinite_data_cannot_inflate_coverage():
    sample = row("same", 8, [(-1, 0)])
    with pytest.raises(ValueError, match="Duplicate"):
        coverage.coverage_report([sample, sample], {}, [0])
    with pytest.raises(ValueError, match="width"):
        row("bad", float("nan"), [(0, 0)])
    with pytest.raises(ValueError, match="finite distributional"):
        row("bad", 8, [(0, float("inf"))])


def legacy_checkpoint():
    features = torch.zeros(583)
    features[-1] = 0.5  # normalized width, so measured width is 4 cm
    return dict(
        config=dict(
            environment="pear_libero",
            student_encoder="smolvlm",
            vlm_model=SMOLVLM_MODEL,
            vlm_revision=SMOLVLM_REVISION,
            train_trials=[3, 7],
            seed=7,
            suite="libero_spatial",
            task_id=0,
        ),
        model_spec=dict(feature_dim=583, action_dim=7, kind="samples", image_side=0),
        replay=[
            dict(
                uid="7:2:4:0",
                iteration=2,
                kind="samples",
                behavior="student",
                features=features,
                values=torch.zeros(2, 7),
            )
        ],
    )


def test_legacy_proprioception_and_trial_cycle_are_explicitly_recovered(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save(legacy_checkpoint(), path)
    rows, source, trials = coverage.load_legacy_checkpoint(path)
    assert rows[0]["width_cm"] == 4
    assert rows[0]["trial"] == 7
    assert rows[0]["episode"] == "7:2:4"
    assert trials == [3, 7]
    assert source["assumptions"] and source["limitations"]
    assert source["validated_declared_schema"]["feature_dim"] == 583


@pytest.mark.parametrize("change", ["encoder", "revision", "dimension", "spatial", "uid", "values"])
def test_unknown_legacy_schema_or_misaligned_records_fail_instead_of_guessing(tmp_path, change):
    checkpoint = legacy_checkpoint()
    if change == "encoder":
        checkpoint["config"]["student_encoder"] = "cnn"
    elif change == "revision":
        checkpoint["config"]["vlm_revision"] = "different"
    elif change == "dimension":
        checkpoint["model_spec"]["feature_dim"] = 2119
    elif change == "spatial":
        checkpoint["config"]["vlm_spatial_side"] = 16
    elif change == "uid":
        checkpoint["replay"][0]["uid"] = "8:2:4:0"
    else:
        checkpoint["replay"][0]["features"] = torch.zeros(2119)
    path = tmp_path / "invalid.pt"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError):
        coverage.load_legacy_checkpoint(path)


def test_raw_archive_prefers_measured_state_and_verifies_artifacts(tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (3, 3), "red").save(buffer, format="PNG")
    image = base64.b64encode(buffer.getvalue()).decode()
    observation = Observation(
        np.zeros(3),
        dict(
            images=[image, image],
            instruction="pick up bowl",
            state=dict(arm=dict(x=0, y=0, z=0, roll=0, pitch=0, yaw=0), gripper=dict(width=7.8)),
        ),
    )
    target = TeacherTarget(
        "samples",
        np.array(
            [
                [0, 0, -0.3, 0, 0, 0, -1],
                [0, 0, -0.2, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        ),
    )
    paths = save_labeled_observation(
        tmp_path,
        "raw-uid",
        observation,
        target,
        dict(
            behavior="student",
            policy_version=1,
            trial_id=2,
            episode_id="raw-episode",
            step=0,
        ),
    )
    rows, provenance = coverage.load_archive(tmp_path)
    assert rows[0]["width_cm"] == 7.8  # not the zero-valued feature tail
    assert provenance["camera_and_label_checksums_verified"] is True
    assert rows[0]["trial"] == 2
    paths["target"].write_bytes(paths["target"].read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="hash mismatch"):
        coverage.load_archive(tmp_path)
