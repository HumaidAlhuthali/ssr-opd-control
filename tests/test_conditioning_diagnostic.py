"""Diagnostic configuration checks; synthetic fixtures are not robot evidence."""

import copy
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest
import torch

from ssr_opd import robotics_preflight as gate
from ssr_opd.config import Config
from ssr_opd.policy import Student
from ssr_opd.teacher_protocol import configured_parameters
from ssr_opd.types import Observation
from ssr_opd.vlm import encoder_preprocessing_manifest

SPEC = importlib.util.spec_from_file_location(
    "conditioning_diagnostic",
    Path(__file__).parents[1] / "scripts/diagnose_student_conditioning.py",
)
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


def config(**overrides):
    return Config(
        environment="pear_libero", pear_root="unused", simulator_python="unused",
        student_encoder="smolvlm", hidden=8, components=2,
        handoff={"min_validation_episodes": 10}, **overrides,
    )


def source_spec():
    # A legacy continuous model's scale floor must not override the corrected head.
    return Student(4, 7, "samples", hidden=8, components=2).spec


@pytest.mark.parametrize("covariance", ["learned", "fixed"])
def test_bound_candidate_uses_actual_initialization_and_covariance(covariance):
    scales = [0.25] * 3 + [0.001] * 3
    settings = config(
        student_mean_initialization="zero", student_initial_action_std=scales,
        student_covariance_mode=covariance,
        student_fixed_action_std=scales if covariance == "fixed" else None,
    )
    features = torch.randn(12, 4)
    model = diagnostic.make_student(source_spec(), "categorical", True, features, 7,
                                    config=settings)
    assert model.spec["mean_initialization"] == "zero"
    assert model.spec["initial_action_std"] == scales
    assert model.spec["covariance_mode"] == covariance
    assert model.min_action_std == 0.001
    distribution = model.distribution(features)
    torch.testing.assert_close(distribution.arm_loc, torch.zeros_like(distribution.arm_loc))
    torch.testing.assert_close(distribution.arm_scale,
                               torch.tensor(scales).expand_as(distribution.arm_scale))
    assert model.input_normalizer.fitted.item()


def test_bound_candidate_refuses_an_incompatible_comparison():
    with pytest.raises(ValueError, match="configured standardized hybrid"):
        diagnostic.make_student(source_spec(), "continuous", False, torch.randn(5, 4), 7,
                                config=config())


def test_bound_comparison_cli_fails_before_training_or_writing_evidence(tmp_path, monkeypatch):
    configuration = tmp_path / "config.json"
    configuration.write_text(json.dumps(config().to_dict()))
    checkpoint = tmp_path / "source.pt"
    torch.save({}, checkpoint)
    output = tmp_path / "evidence"
    monkeypatch.setattr(sys, "argv", [
        "diagnose_student_conditioning.py", "--checkpoint", str(checkpoint),
        "--config", str(configuration), "--output", str(output), "--candidate", "all",
    ])
    with pytest.raises(ValueError, match="Bound evidence requires"):
        diagnostic.main()
    assert not output.exists()


def candidate_payload(scales):
    settings = config(
        student_covariance_mode="fixed", student_fixed_action_std=[0.25] * 6,
        vlm_state_encoding="continuous", max_steps=220,
        teacher_reasoning_effort="medium", teacher_top_p=0.95, teacher_top_k=20,
        teacher_repetition_penalty=1.0, teacher_enable_thinking=True,
        teacher_preserve_thinking=True,
    )
    model = diagnostic.make_student({**source_spec(), "feature_dim": 587}, "categorical", True,
                                    torch.randn(6, 587), 7, config=settings)
    model.input_normalizer.calibration_metadata["training_trial_ids"] = [0, 1, 2]
    encoder = gate.encoder_preprocessing_manifest(
        settings.vlm_model, settings.vlm_revision, 576, 0, "continuous",
    )
    state = model.state_dict()
    state["fixed_action_std"] = torch.tensor(scales)
    # This isolated covariance fixture still supplies the mandatory source binding;
    # full preflight tests separately verify actual implementation-file hashes.
    sources = {"synthetic-covariance-unit-fixture": "0" * 64}
    stream = io.BytesIO()
    torch.save(dict(config=settings.to_dict(), model_spec=model.spec, model=state,
                    encoder_manifest=encoder, source_sha256=sources,
                    input_calibration=model.input_normalizer.calibration_metadata), stream)
    return stream.getvalue(), {"config_sha256": gate.canonical_config_sha256(settings),
                              "source_sha256": sources}


@pytest.mark.parametrize("scales", [
    [-0.1] * 6, [0.0] * 6, [0.0001] * 6, [3.0] * 6,
    [float("nan")] * 6, [float("inf")] * 6, [0.1] * 5,
])
def test_preflight_rejects_corrupt_current_fixed_covariance(scales):
    payload, manifest = candidate_payload(scales)
    with pytest.raises(ValueError, match="fixed_action_std|nonfinite"):
        gate._checkpoint(payload, manifest)


def test_preflight_accepts_valid_annealed_scales_distinct_from_initial_scales():
    payload, manifest = candidate_payload([0.025] * 3 + [0.001] * 3)
    gate._checkpoint(payload, manifest)


def test_metadata_grouped_split_keeps_whole_uuid_episodes_and_actual_trial_ids():
    examples = []
    for number in range(6):
        episode = f"{number:032x}-episode-19"
        for step in (0, 1):
            examples.append(dict(uid=f"{episode}:{step}", episode_id=episode,
                                 trial_id=7 if number % 2 else 3, step=step))
    settings = dict(train_trials=[3, 7], seed=7)
    train, holdout, groups = diagnostic.group_split(examples, .2, 17, config=settings)
    assert not {groups[i] for i in train} & {groups[i] for i in holdout}
    assert len(holdout) == 4 and len(train) == 8
    identities = diagnostic.replay_identities(examples, settings)
    assert [identity["trial_id"] for identity in identities] == [
        example["trial_id"] for example in examples
    ]


def test_grouped_split_rejects_old_ambiguous_diagnostic_uids_before_training():
    examples = [dict(uid=f"diagnostic-episode-{i}:0", iteration=0) for i in range(1, 7)]
    with pytest.raises(ValueError, match="Ambiguous replay UID"):
        diagnostic.group_split(examples, .2, 17, config=dict(train_trials=[3, 7], seed=7))


@pytest.mark.parametrize("field,value", [
    ("teacher_model", "unrelated-teacher"),
    ("teacher_samples", 2),
    ("teacher_temperature", 0.9),
    ("teacher_max_tokens", 5000),
    ("teacher_reasoning_effort", "medium"),
    ("teacher_top_p", 0.95),
    ("teacher_top_k", 20),
    ("teacher_repetition_penalty", 1.0),
    ("teacher_enable_thinking", True),
    ("teacher_preserve_thinking", True),
    ("teacher_history_turns", 1),
    ("teacher_control_contract", True),
])
def test_current_only_replay_cannot_acquire_a_different_teacher_distribution(field, value):
    original = config()
    changed = Config(**{**original.to_dict(), field: value})
    with pytest.raises(ValueError, match="teacher (protocol|sampling)"):
        diagnostic.validate_replay_configuration(changed, {"config": original.to_dict()})


def test_unchanged_legacy_protocol_remains_inspectable_without_inventing_defaults():
    original = config()
    # Same distribution, relocated endpoint; the URL is not a sampling setting.
    relocated = Config(**{**original.to_dict(), "teacher_url": "http://localhost:18000/v1"})
    diagnostic.validate_replay_configuration(relocated, {"config": original.to_dict()})


def test_actual_diagnostic_request_override_cannot_hide_behind_matching_config():
    original = config()
    checkpoint = dict(
        config=original.to_dict(),
        teacher_request_parameters=dict(n=original.teacher_samples,
                                        **configured_parameters(original)),
    )
    diagnostic.validate_replay_configuration(original, checkpoint)
    checkpoint["teacher_request_parameters"]["max_tokens"] += 1
    with pytest.raises(ValueError, match="actual diagnostic teacher request"):
        diagnostic.validate_replay_configuration(original, checkpoint)


@pytest.mark.parametrize("variant", ["text-history", "current-history"])
def test_history_probe_prompt_cannot_be_qualified_as_current_only(variant):
    original = config()
    with pytest.raises(ValueError, match="Non-current diagnostic prompts"):
        diagnostic.validate_replay_configuration(original, dict(
            config=original.to_dict(), teacher_diagnostic_settings=dict(variant=variant),
        ))


def test_legacy_checkpoint_is_readable_but_cannot_produce_bound_qualification(tmp_path):
    checkpoint = tmp_path / "source.pt"
    torch.save(dict(config=config().to_dict(), raw_replay_chain_verified=True), checkpoint)
    assert diagnostic.load_source_checkpoint(checkpoint)["config"]["teacher_model"]
    with pytest.raises(ValueError, match="verified bounded raw replay chain"):
        diagnostic.load_source_checkpoint(checkpoint, require_provenance=True)


def test_continuation_marker_cannot_bypass_actual_chain_verification(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(dict(continuation_version=1, config=config().to_dict()), checkpoint)
    with pytest.raises(FileNotFoundError, match="continuation-integrity"):
        diagnostic.load_source_checkpoint(checkpoint, require_provenance=True)


def test_unproven_source_rejected_before_training_and_qualification_files(tmp_path, monkeypatch):
    configuration = tmp_path / "config.json"
    configuration.write_text(json.dumps(config().to_dict()))
    checkpoint = tmp_path / "source.pt"
    torch.save(dict(config=config().to_dict()), checkpoint)
    output = tmp_path / "qualification"
    monkeypatch.setattr(diagnostic, "train", lambda *a, **k: pytest.fail("training was called"))
    monkeypatch.setattr(sys, "argv", [
        "diagnose_student_conditioning.py", "--checkpoint", str(checkpoint),
        "--config", str(configuration), "--output", str(output),
        "--candidate", "hybrid-standardized",
    ])
    with pytest.raises(ValueError, match="verified bounded raw replay chain"):
        diagnostic.main()
    assert not output.exists()


def test_legacy_baselines_report_is_explicitly_unqualified(tmp_path, monkeypatch):
    settings = config()
    checkpoint = tmp_path / "source.pt"
    rows = [dict(uid=f"episode-{episode}:0", episode_id=f"episode-{episode}",
                 trial_id=episode, step=0, features=torch.zeros(4),
                 values=torch.zeros(2, 7)) for episode in range(6)]
    torch.save(dict(config=settings.to_dict(), replay=rows, model_spec={"feature_dim": 4},
                    updates=0, total_labels=len(rows)), checkpoint)
    output = tmp_path / "inspection"
    monkeypatch.setattr(diagnostic, "saved_data_baselines", lambda *a, **k: {})
    monkeypatch.setattr(diagnostic, "tiny_conditional_mean_probe", lambda *a, **k: {})
    monkeypatch.setattr(diagnostic, "train", lambda *a, **k: pytest.fail("training was called"))
    monkeypatch.setattr(sys, "argv", [
        "diagnose_student_conditioning.py", "--checkpoint", str(checkpoint),
        "--output", str(output), "--baselines-only",
    ])
    diagnostic.main()
    report = json.loads((output / "report.json").read_text())
    assert report["inspection_only"] is True
    assert report["qualification_evidence_requested"] is False
    assert report["raw_replay_chain_verified"] is False
    assert report["http_response_derivation_verified"] is False
    assert not (output / "conditioning.json").exists()


def test_proprio_control_uses_fit_only_camera_means_for_both_history_frames():
    manifest = encoder_preprocessing_manifest("test", "test", 2, 0, "continuous",
                                              "one_transition")
    x = torch.arange(6 * manifest["feature_dim"], dtype=torch.float32).reshape(6, -1)
    original = x.clone()
    masked, means = diagnostic.proprio_only_inputs(x, [0, 1], manifest)
    image_ids = [0, 1, 13, 14]
    state_ids = [i for i in range(x.shape[1]) if i not in image_ids]
    torch.testing.assert_close(masked[:, image_ids], x[[0, 1]][:, image_ids].mean(0).expand(6, -1))
    torch.testing.assert_close(masked[:, state_ids], x[:, state_ids], rtol=0, atol=0)
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    assert means.numel() == 4
    changed = x.clone()
    changed[2:, image_ids] += 100000
    _, other_means = diagnostic.proprio_only_inputs(changed, [0, 1], manifest)
    torch.testing.assert_close(means, other_means, rtol=0, atol=0)


def test_camera_only_report_has_matched_uid_scores_and_fixed_task_masks():
    manifest = encoder_preprocessing_manifest("test", "test", 2, 0, "continuous",
                                              "one_transition")
    x = torch.randn(6, manifest["feature_dim"])
    x[:, -1] = torch.tensor([0, 0, 0, 1, 1, 1])
    model = Student(x.shape[1], 7, "samples", hidden=8, components=1,
                    gripper_mode="categorical")
    uids = [f"row-{i}" for i in range(6)]
    result = diagnostic.evaluate(
        model, x, torch.zeros(6, 2, 7), [f"ep-{i % 3}" for i in range(6)], 7,
        uids=uids, trial_ids=[0] * 6, encoder_manifest=manifest, instructions=["same task"] * 6,
    )
    camera = result["camera_conditioning"]
    assert camera["camera_ranges"] == [[0, 2], [13, 15]]
    for index, row in enumerate(camera["observations"]):
        assert row["uid"] == uids[index] and row["permuted_from_uid"] != row["uid"]
        source = uids.index(row["permuted_from_uid"])
        assert row["history_valid"] == x[index, -1] == x[source, -1]
        assert row["matched_nll"] == result["observation_records"][index]["matched_nll"]


def test_offline_candidate_initial_and_proprio_control_have_identical_start_and_budget(
    tmp_path, monkeypatch,
):
    # Exercise report assembly only; no optimizer, simulator, VLM, or HTTP calls.
    settings = config(vlm_state_encoding="continuous")
    manifest = encoder_preprocessing_manifest(settings.vlm_model, settings.vlm_revision,
                                              576, 0, "continuous")
    rows = [dict(uid=f"episode-{episode}:{step}", episode_id=f"episode-{episode}",
                 trial_id=episode, step=step, features=torch.randn(587),
                 values=torch.zeros(2, 7)) for episode in range(8) for step in range(2)]
    source = dict(
        config=settings.to_dict(), replay=rows, updates=0, total_labels=len(rows),
        model_spec=Student(587, 7, "samples", hidden=8, components=2).spec,
        continuation_version=2, encoder_manifest=manifest,
        _source_provenance={"http_response_derivation_verified": True},
        _verified_raw_records={row["uid"]: {"observation": Observation(
            row["features"].numpy(), {"instruction": "same task"},
        )} for row in rows},
    )
    source_path = tmp_path / "checkpoint.pt"
    source_path.write_bytes(b"unit fixture intercepted by loader")
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(settings.to_dict()))
    output = tmp_path / "report"
    calls = []

    def fit(model, x, y, updates, batch, rate, seed):
        calls.append((copy.deepcopy(model.state_dict()), x.clone(), y.clone(),
                      updates, batch, rate, seed))
        with torch.no_grad():
            next(model.parameters()).add_(.01)
        return dict(updates=updates, first_50_mean_nll=1., last_50_mean_nll=.5)

    monkeypatch.setattr(diagnostic, "load_source_checkpoint", lambda *a, **k: source)
    monkeypatch.setattr(diagnostic, "validate_replay_configuration", lambda *a: None)
    monkeypatch.setattr(gate, "source_hashes", lambda *a: {"unit": "0" * 64})
    monkeypatch.setattr(diagnostic, "train", fit)
    monkeypatch.setattr(sys, "argv", [
        "conditioning", "--checkpoint", str(source_path), "--config", str(cfg),
        "--output", str(output), "--candidate", "hybrid-standardized",
        "--holdout-fraction", ".4", "--updates", "2", "--tiny-updates", "1",
    ])
    diagnostic.main()
    candidate = torch.load(output / "categorical-standardized.pt", weights_only=True)
    initial = torch.load(output / "categorical-standardized-initial.pt", weights_only=True)
    evidence = json.loads((output / "conditioning.json").read_text())
    assert initial["offline_updates"] == 0
    assert initial["initialization_kind"] == "fresh-before-first-update"
    assert candidate["initial_checkpoint_sha256"] == evidence["initial_checkpoint_sha256"]
    assert evidence["proprio_control"]["initial_checkpoint_sha256"] == (
        evidence["initial_checkpoint_sha256"]
    )
    assert calls[0][3:] == calls[1][3:]
    torch.testing.assert_close(calls[0][2], calls[1][2], rtol=0, atol=0)
    for key in initial["model"]:
        torch.testing.assert_close(initial["model"][key], calls[0][0][key], rtol=0, atol=0)
        torch.testing.assert_close(initial["model"][key], calls[1][0][key], rtol=0, atol=0)
    assert evidence["proprio_control"]["kind"] == "fitted-proprio-only-nll-v1"
    assert evidence["training_protocol"]["updates"] == 2
