"""Synthetic archive-only fixtures: no model, optimizer, teacher, or simulator runs."""

import base64
import io
import json

import numpy as np
import pytest
import torch
from PIL import Image
from test_conditioning_diagnostic import diagnostic
from test_replay_coverage import coverage

from ssr_opd import diagnostic_continuation as continuation
from ssr_opd.observation_archive import save_labeled_observation
from ssr_opd.types import Observation, TeacherTarget


def bind_legacy_read_only_fixture(root):
    """Reproduce a historical v1 binding, never label it as new HTTP-qualified data."""
    files = (
        "checkpoint.pt", "config.json", "initialization.json", "encoder-manifest.json",
        "teacher-model.json", "collection-segments.json", "trace.json", "manifest.json",
        "summary.json",
    )
    (root / "continuation-integrity.json").write_text(json.dumps(dict(
        schema_version=1, ready_for_explicit_continuation=True,
        files={name: continuation.sha256(root / name) for name in files},
    )))


@pytest.fixture
def bounded(tmp_path):
    root = tmp_path / "bounded"
    root.mkdir()
    run_id = "a" * 32
    episode, step, trial = run_id + "-episode-99", 2, 7
    uid = f"{episode}:{step}"
    config = dict(train_trials=[3, 7], seed=7, suite="libero_spatial", task_id=0)
    image = io.BytesIO()
    Image.new("RGB", (3, 3), "red").save(image, format="PNG")
    encoded = base64.b64encode(image.getvalue()).decode()
    features = np.zeros(2123, dtype=np.float32)
    features[-1] = -1  # Native command, emphatically not measured gripper width.
    obs = Observation(features, dict(
        images=[encoded, encoded], instruction="fixture task",
        state=dict(arm=dict(x=1., y=2., z=3., roll=0., pitch=0., yaw=0.),
                   gripper=dict(width=7.8)),
    ))
    values = np.zeros((2, 7), dtype=np.float32)
    values[0, -1] = -1
    target = TeacherTarget("samples", values)
    metadata = dict(
        behavior="student", policy_version=0, iteration=0, episode_id=episode,
        trial_id=trial, step=step, executed_action=[0.] * 7, feature_schema="fixture-v4",
    )
    archived = save_labeled_observation(root / "archive", uid, obs, target, metadata)
    counts = dict(teacher_queries=1, labels=1, student_executed_actions=1,
                  teacher_executed_actions=0, optimizer_updates=1)
    encoder = dict(feature_schema="fixture-v4")
    row = dict(uid=uid, features=torch.from_numpy(features), values=torch.from_numpy(values),
               kind="samples", **{key: metadata[key] for key in (
                   "behavior", "policy_version", "iteration", "episode_id", "trial_id", "step",
               )})
    state = dict(
        continuation_version=1, run_id=run_id, lineage=[], config=config,
        segment_counters=counts, cumulative_counters=counts, updates=1, total_labels=1,
        encoder_manifest=encoder, model_spec=dict(feature_dim=2123), input_calibration={},
        model={"input_normalizer.mean": torch.zeros(2123),
               "input_normalizer.scale": torch.ones(2123),
               "input_normalizer.fitted": torch.tensor(True)},
        teacher_diagnostic_settings={}, teacher_request_parameters={"n": 2},
        source_sha256={"fixture": "0" * 64}, replay=[row], replay_origins={uid: run_id},
    )
    trace = dict(
        uid=uid, execution_status="confirmed", teacher_query_started=True, label_validated=True,
        teacher_executed=False, actor="student", policy_version=0, batch=0, trial_id=trial,
        episode_id=episode, episode_step=step, executed_normalized=[0.] * 7,
        archive_record=str(archived["record"].relative_to(root)),
        record_sha256=archived["record_sha256"],
    )
    documents = {
        "config.json": config, "initialization.json": {}, "encoder-manifest.json": encoder,
        "teacher-model.json": {"id": "synthetic-teacher-fixture"},
        "collection-segments.json": [], "trace.json": [trace],
        "manifest.json": dict(
            run_id=run_id, lineage=[], config=config, settings={},
            teacher_request_parameters={"n": 2},
            source_hashes={"fixture": {"sha256": "0" * 64}}, anneal_covariance=False,
            budget={"labels": 1}, planned_updates=1,
        ),
        "summary.json": dict(
            error=None, cleanup_errors=[], source_unchanged=True, execution_uncertain=False,
            label_budget_completed=True, optimizer_budget_completed=True,
            run_id=run_id, lineage=[], segment_counters=counts, cumulative_counters=counts,
            **counts,
        ),
    }
    for name, data in documents.items():
        (root / name).write_text(json.dumps(data))
    torch.save(state, root / "checkpoint.pt")
    bind_legacy_read_only_fixture(root)
    return root, archived, uid


def test_bounded_reports_use_verified_raw_width_and_recorded_trial_without_model_work(
    bounded, monkeypatch,
):
    root, _, uid = bounded
    monkeypatch.setattr(continuation, "Student", lambda *a, **k: pytest.fail("No model"))
    monkeypatch.setattr(continuation, "DistillationTrainer",
                        lambda *a, **k: pytest.fail("No trainer"))
    rows, source, trials = coverage.load_checkpoint(root / "checkpoint.pt")
    assert rows[0]["uid"] == uid
    assert rows[0]["width_cm"] == 7.8 and rows[0]["trial"] == 7 and rows[0]["step"] == 2
    assert source["camera_and_label_checksums_verified"] is True and trials == [3, 7]
    assert source["replay_identity_checked_against_raw_metadata"] is True
    checkpoint = diagnostic.load_source_checkpoint(root / "checkpoint.pt")
    assert checkpoint["replay"][0]["trial_id"] == 7
    assert checkpoint["_source_provenance"]["http_response_derivation_verified"] is False
    with pytest.raises(ValueError, match="Legacy continuation lacks verified PEAR HTTP"):
        diagnostic.load_source_checkpoint(root / "checkpoint.pt", require_provenance=True)


@pytest.mark.parametrize("loader", [coverage.load_checkpoint, diagnostic.load_source_checkpoint])
def test_corrupted_raw_image_blocks_both_reports_before_analysis(bounded, loader):
    root, archived, _ = bounded
    archived["images"][0].write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="blob hash"):
        loader(root / "checkpoint.pt")


@pytest.mark.parametrize("loader", [coverage.load_checkpoint, diagnostic.load_source_checkpoint])
def test_explicit_checkpoint_identity_must_match_original_raw_metadata(bounded, loader):
    root, _, _ = bounded
    state = torch.load(root / "checkpoint.pt", weights_only=True)
    state["replay"][0]["trial_id"] = 3
    torch.save(state, root / "checkpoint.pt")
    bind_legacy_read_only_fixture(root)  # Exercise the deeper raw-record comparison.
    with pytest.raises(ValueError, match="Replay metadata mismatch: trial_id"):
        loader(root / "checkpoint.pt")
