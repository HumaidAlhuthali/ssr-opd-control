"""Synthetic acceptance/rejection fixtures; these are not robot pilot evidence."""

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ssr_opd import robotics_preflight as gate
from ssr_opd.config import Config
from ssr_opd.policy import Student
from ssr_opd.types import Observation
from ssr_opd.vlm import encoder_preprocessing_manifest


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    source_root = tmp_path / "source"
    monkeypatch.setattr(gate, "PROJECT_ROOT", source_root)
    for relative in gate.SOURCE_PATHS:
        path = source_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"test fixture for {relative}\n")
    pear = tmp_path / "pear"
    controller = pear / "pear/envs/libero/controller.py"
    controller.parent.mkdir(parents=True)
    controller.write_text("synthetic controller source hash fixture\n")
    for relative in (*gate.UPSTREAM_PROMPTS, "upstream/pear/envs/libero/env.py",
                     "upstream/pear/agent_loop/protocol.py"):
        path = pear / relative.removeprefix("upstream/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic prompt fixture\n")
    config = Config(
        environment="pear_libero", pear_root=str(pear), simulator_python="simulator-python",
        student_encoder="smolvlm", student_feature_normalization="standardize", max_steps=220,
        vlm_state_encoding="continuous", hidden=8, components=2,
        teacher_reasoning_effort="medium", teacher_top_p=0.95, teacher_top_k=20,
        teacher_repetition_penalty=1.0, teacher_enable_thinking=True,
        teacher_preserve_thinking=True,
        train_trials=list(range(10)), validation_trials=list(range(10, 40)),
    )
    model = Student(587, 7, kind="samples", hidden=8, components=2,
                    gripper_mode="categorical", feature_normalization="standardize")
    encoder = encoder_preprocessing_manifest(
        config.vlm_model, config.vlm_revision, 576, 0, "continuous",
    )
    model.fit_input_normalizer(torch.stack([torch.full((587,), float(i)) for i in range(3)]),
                               encoder_manifest=encoder)
    model.input_normalizer.calibration_metadata["training_trial_ids"] = [0, 1, 2]
    checkpoint = {"config": config.to_dict(), "model_spec": model.spec,
                  "model": model.state_dict(), "encoder_manifest": encoder,
                  "input_calibration": model.input_normalizer.calibration_metadata,
                  "source_sha256": gate.source_hashes(config)}
    source = tmp_path / "synthetic-http-source"
    source.mkdir()
    (source / "checkpoint.pt").write_bytes(b"synthetic loader boundary fixture")
    (source / "continuation-integrity.json").write_text('{"synthetic":true}')
    record_hashes = {uid: hashlib.sha256(uid.encode()).hexdigest()
                     for uid in [*(f"uid-{i}" for i in range(6)), "fit-uid"]}
    provenance = dict(
        kind="verified-pear-http-replay-v1", directory=str(source),
        checkpoint_sha256=gate.sha256_file(source / "checkpoint.pt"),
        integrity_sha256=gate.sha256_file(source / "continuation-integrity.json"),
        http_response_derivation_verified=True, records=record_hashes,
    )
    training = dict(updates=10, batch_size=2, learning_rate=.001, seed=8)
    checkpoint.update(source_provenance=provenance, training_protocol=training)
    initial_path = tmp_path / "initial.pt"

    def initial_checkpoint():
        initial = copy.deepcopy(checkpoint)
        initial.pop("initial_checkpoint_sha256", None)
        initial.update(initialization_kind="fresh-before-first-update", offline_updates=0)
        initial["model"]["head.bias"][0] += 1
        torch.save(initial, initial_path)
        checkpoint["initial_checkpoint_sha256"] = gate.sha256_file(initial_path)
        return initial

    initial = initial_checkpoint()

    def synthetic_verified_chain(directory, *, require_teacher_evidence):
        # This unit fixture replaces only the already-tested HTTP/archive loader.
        # No resulting file is usable as real robotics provenance.
        assert Path(directory) == source and require_teacher_evidence is True
        records = {}
        for uid in record_hashes:
            index = int(uid.split("-")[1]) if uid.startswith("uid-") else None
            records[uid] = dict(
                observation=Observation(torch.zeros(
                    checkpoint["model_spec"]["feature_dim"],
                ).numpy(), {"instruction": "synthetic task"}),
                metadata=dict(episode_id=f"episode-{index // 2}" if index is not None
                              else "fit-episode", trial_id=index // 2 if index is not None else 5),
            )
        return dict(
            http_response_derivation_verified=True,
            state=dict(config=checkpoint["config"], encoder_manifest=checkpoint["encoder_manifest"],
                       teacher_context_manifest=gate.configured_manifest(
                           Config(**checkpoint["config"]), require_explicit=True)),
            nodes=[dict(traces=[dict(uid=uid, record_sha256=sha)
                                for uid, sha in record_hashes.items()])], raw_records=records,
        )

    monkeypatch.setattr(gate, "load_verified_replay_chain", synthetic_verified_chain)
    checkpoint_path = tmp_path / "candidate.pt"
    torch.save(checkpoint, checkpoint_path)
    bindings = dict(schema_version=1, architecture=gate.ARCHITECTURE,
                    config_sha256=gate.canonical_config_sha256(config),
                    checkpoint_sha256=gate.sha256_file(checkpoint_path),
                    source_sha256=gate.source_hashes(config))
    observations = [
        dict(uid=f"uid-{i}", episode_id=f"episode-{i // 2}", trial_id=i // 2,
             matched_nll=-2.0, permuted_nll=-1.0 + i / 10,
             permuted_from_uid=f"uid-{(i + 2) % 6}") for i in range(6)
    ]
    conditioning = dict(
        **bindings, fit_episode_ids=["fit-episode"], calibration_episode_ids=["fit-episode"],
        observations=observations, source_provenance=copy.deepcopy(provenance),
        training_protocol=training,
        initial_checkpoint_sha256=checkpoint["initial_checkpoint_sha256"],
        physical_errors=dict(translation_mae_cm=[0.1, 0.2, 0.3],
                             rotation_mae_rad=[0.01, 0.02, 0.03],
                             gripper_confusion=[[2, 0, 0], [0, 2, 0], [0, 0, 2]]),
    )
    conditioning["camera_conditioning"] = dict(
        kind="camera-only-permutation-v1", feature_schema=encoder["feature_schema"],
        camera_ranges=[[0, 576]], observations=[dict(
            uid=row["uid"], episode_id=row["episode_id"], trial_id=row["trial_id"],
            matched_nll=row["matched_nll"], camera_permuted_nll=-.5,
            permuted_from_uid=row["permuted_from_uid"], history_valid=0,
            instruction_sha256=hashlib.sha256(b"synthetic task").hexdigest(),
        ) for row in observations],
    )
    conditioning["proprio_control"] = dict(
        kind="fitted-proprio-only-nll-v1", image_replacement="fit-only-mean", **training,
        fit_episode_ids=["fit-episode"], calibration_episode_ids=["fit-episode"],
        observations=[dict(uid=row["uid"], episode_id=row["episode_id"], trial_id=row["trial_id"],
                           matched_nll=row["matched_nll"], proprio_only_nll=-.5)
                      for row in observations],
    )
    contract = dict(**bindings, backend="native_libero", trial_id=0,
                    controller="pear.envs.libero.controller.MotionController", measurements=[])
    for phase, request, before, after, gap in (
        ("open", 1, -1, 1, 7.9), ("hold_after_open", 0, 1, 1, 7.9),
        ("close", -1, 1, -1, 0.3), ("hold_after_close", 0, -1, -1, 0.3),
    ):
        contract["measurements"].append(dict(
            phase=phase, requested_gripper=request, command_before=before,
            command_after=after, gap_cm=gap, native_steps=4,
        ))

    def pilot(actor, baseline=False):
        wins = [] if baseline else [5, 6, 7, 8]
        return dict(
            **bindings, actor=actor, episodes=5, completed_episodes=5, successes=len(wins),
            aborted_episodes=0, hold_decisions=0,
            teacher_queries=10 if actor == "teacher" else 0,
            teacher_executed_moves=10 if actor == "teacher" else 0,
            student_executed_moves=10 if actor == "student" else 0,
            training_updates=0, action_selection="deterministic",
            evaluated_checkpoint_sha256=(checkpoint["initial_checkpoint_sha256"] if baseline
                                         else bindings["checkpoint_sha256"]),
            weights_before_sha256=gate.model_state_sha256(
                initial["model"] if baseline else checkpoint["model"]),
            weights_after_sha256=gate.model_state_sha256(
                initial["model"] if baseline else checkpoint["model"]),
            episode_records=[dict(
                seed=trial, completed=True, success=trial in wins, steps=2,
                native_steps=35 if trial in wins else 220, native_step_limit=220,
                termination_reason="success" if trial in wins else "environment_done", seconds=5.0,
            ) for trial in (5, 6, 7, 8, 9)],
            step_records=[dict(seed=trial, step=i, actor=actor, executed=True, latency_ms=1.0)
                          for trial in (5, 6, 7, 8, 9) for i in range(2)],
        )

    documents = dict(conditioning=conditioning, controller_contract=contract,
                     teacher_pilot=pilot("teacher"), student_pilot=pilot("student"),
                     initial_student_pilot=pilot("student", baseline=True),
                     pilot_plan=dict(
                         **bindings, kind="pear-vision-five-start-preflight-v2",
                         prepared_before_pilots=True, trial_ids=[5, 6, 7, 8, 9],
                         minimum_successes=4, student_action_selection="deterministic",
                         training_updates=0, initial_baseline_rule="strict_success_count_gain",
                         initial_checkpoint_sha256=checkpoint["initial_checkpoint_sha256"],
                     ))
    protocol = gate.configured_manifest(config, require_explicit=True)
    documents["teacher_protocol"] = dict(
        **bindings, request_manifest=protocol,
        request_contract_sha256=gate.protocol_sha256(protocol),
        observed_model_identity=dict(id=config.teacher_model),
        runtime_attestation="not_proven_by_models_response",
    )
    manifest = {**bindings, "artifacts": {}}
    report_path = tmp_path / "preflight.json"

    def refresh_control():
        control_path = tmp_path / "proprio.pt"
        ranges = gate.camera_feature_ranges(checkpoint["encoder_manifest"])
        fills = torch.zeros(sum(stop - start for start, stop in ranges))
        torch.save(dict(
            model_spec=checkpoint["model_spec"], model=checkpoint["model"],
            updates=training["updates"], image_fill_values=fills,
            initial_checkpoint_sha256=checkpoint["initial_checkpoint_sha256"],
        ), control_path)
        documents["conditioning"]["proprio_control"].update(
            control_checkpoint=dict(path=str(control_path), sha256=gate.sha256_file(control_path)),
            fit_uids=["fit-uid"],
            image_fill_sha256=hashlib.sha256(fills.numpy().tobytes()).hexdigest(),
            initial_checkpoint_sha256=checkpoint["initial_checkpoint_sha256"],
        )

    def write():
        manifest["artifacts"]["checkpoint"] = dict(
            path="candidate.pt", sha256=gate.sha256_file(checkpoint_path),
        )
        manifest["artifacts"]["initial_checkpoint"] = dict(
            path="initial.pt", sha256=gate.sha256_file(initial_path),
        )
        plan_path = tmp_path / "pilot_plan.json"
        plan_path.write_text(json.dumps(documents["pilot_plan"]))
        for name in ("teacher_pilot", "student_pilot", "initial_student_pilot"):
            documents[name]["pilot_plan_sha256"] = gate.sha256_file(plan_path)
        for name, document in documents.items():
            path = tmp_path / f"{name}.json"
            path.write_text(json.dumps(document))
            manifest["artifacts"][name] = dict(path=path.name, sha256=gate.sha256_file(path))
        report_path.write_text(json.dumps(manifest))

    def rewrite_checkpoint():
        nonlocal initial
        initial = initial_checkpoint()
        torch.save(checkpoint, checkpoint_path)
        digest = gate.sha256_file(checkpoint_path)
        manifest["checkpoint_sha256"] = digest
        for document in documents.values():
            document["checkpoint_sha256"] = digest
        for name in ("conditioning", "pilot_plan"):
            documents[name]["initial_checkpoint_sha256"] = checkpoint["initial_checkpoint_sha256"]
        for name in ("teacher_pilot", "student_pilot", "initial_student_pilot"):
            baseline = name == "initial_student_pilot"
            documents[name]["evaluated_checkpoint_sha256"] = (
                checkpoint["initial_checkpoint_sha256"] if baseline else digest
            )
            for field in ("weights_before_sha256", "weights_after_sha256"):
                documents[name][field] = gate.model_state_sha256(
                    initial["model"] if baseline else checkpoint["model"],
                )
        try:
            documents["conditioning"]["camera_conditioning"].update(
                feature_schema=checkpoint["encoder_manifest"]["feature_schema"],
                camera_ranges=[list(pair) for pair in gate.camera_feature_ranges(
                    checkpoint["encoder_manifest"],
                )],
            )
            refresh_control()
        except (KeyError, ValueError):
            pass  # Deliberately malformed checkpoint tests must reach the real gate.
        write()

    refresh_control()
    write()
    return SimpleNamespace(config=config, report=report_path, documents=documents,
                           manifest=manifest, checkpoint=checkpoint,
                           checkpoint_path=checkpoint_path,
                           write=write, rewrite_checkpoint=rewrite_checkpoint,
                           source_root=source_root, controller_source=controller)


def test_verified_evidence_returns_exact_checkpoint_and_recomputes_ci(evidence):
    result = gate.validate_preflight(evidence.config, evidence.report)
    assert result["resolved_checkpoint_path"] == str(evidence.checkpoint_path)
    assert result["verified_conditioning"]["paired_bootstrap_95_ci"][0] > 1
    assert result["verified_conditioning"]["episode_count"] == 3
    assert result["verified_pilots"]["student"]["successes"] == 4
    # Only successful episodes may finish earlier than the real native horizon.
    assert evidence.documents["student_pilot"]["episode_records"][0]["native_steps"] == 35


def test_candidate_check_is_available_before_pilots_exist(evidence):
    (evidence.report.parent / "student_pilot.json").unlink()
    result = gate.validate_candidate_evidence(
        evidence.config, evidence.checkpoint_path, evidence.report.parent / "conditioning.json",
    )
    assert "verified_pilots" not in result
    assert result["checkpoint_sha256"] == evidence.manifest["checkpoint_sha256"]
    with pytest.raises(ValueError, match="required evidence unavailable"):
        gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("entrypoint", ["candidate", "long_run"])
def test_legacy_angle_encoding_cannot_authorize_another_robotics_run(evidence, entrypoint):
    legacy = replace(evidence.config, vlm_state_encoding="legacy")
    with pytest.raises(ValueError, match="continuous angle encoding.*legacy.*blocked"):
        if entrypoint == "candidate":
            gate.validate_candidate_evidence(
                legacy, evidence.checkpoint_path, evidence.report.parent / "conditioning.json",
            )
        else:
            gate.validate_preflight(legacy, evidence.report)


@pytest.mark.parametrize("changed", ["legacy_width", "v3_width", "spatial_width", "hidden",
                                     "components",
                                     "initialization", "covariance", "encoder_schema",
                                     "encoder_prompt", "encoder_command", "encoder_field_order",
                                     "unknown_revision", "digest_only", "missing_encoder"])
def test_checkpoint_configuration_must_match_actual_feature_and_model_schema(evidence, changed):
    checkpoint = evidence.checkpoint
    if changed in ("legacy_width", "v3_width", "spatial_width"):
        dimension = {"legacy_width": 583, "v3_width": 586, "spatial_width": 2122}[changed]
        model = Student(dimension, 7, "samples", hidden=8, components=2,
                        gripper_mode="categorical", feature_normalization="standardize")
        model.fit_input_normalizer(torch.stack((torch.zeros(dimension), torch.ones(dimension))))
        checkpoint.update(model_spec=model.spec, model=model.state_dict())
    elif changed in ("hidden", "components"):
        checkpoint["model_spec"][changed] += 1
    elif changed == "initialization":
        checkpoint["model_spec"]["mean_initialization"] = "zero"
    elif changed == "covariance":
        checkpoint["model_spec"].update(covariance_mode="fixed", fixed_action_std=[0.25] * 6)
    elif changed in ("encoder_schema", "encoder_prompt", "encoder_command", "encoder_field_order"):
        encoder = encoder_preprocessing_manifest(
            evidence.config.vlm_model, evidence.config.vlm_revision, 576, 0, "continuous",
        )
        if changed == "encoder_schema":
            encoder["feature_schema"] = "smolvlm-last-token-continuous-proprio-v3"
        elif changed == "encoder_prompt":
            encoder["state_in_vlm_prompt"] = True
        elif changed == "encoder_command":
            encoder["gripper_command"]["required"] = False
        else:
            encoder["proprio_fields"][-2:] = list(reversed(encoder["proprio_fields"][-2:]))
        checkpoint["encoder_manifest"] = encoder
    elif changed == "unknown_revision":
        # Even a consistently hashed unknown revision must not borrow the pinned width.
        evidence.config = replace(evidence.config, vlm_revision="unknown")
        checkpoint["config"] = evidence.config.to_dict()
        digest = gate.canonical_config_sha256(evidence.config)
        evidence.manifest["config_sha256"] = digest
        for document in evidence.documents.values():
            document["config_sha256"] = digest
    elif changed == "missing_encoder":
        checkpoint.pop("encoder_manifest")
    else:
        checkpoint["config_sha256"] = evidence.manifest["config_sha256"]
        checkpoint.pop("config")
    evidence.rewrite_checkpoint()
    with pytest.raises(ValueError, match="feature dimension|model/config mismatch|encoder manifest|"
                                        "feature-width schema|complete configuration"):
        gate.validate_preflight(evidence.config, evidence.report)


def test_continuous_spatial_features_match_the_declared_encoder_schema(evidence):
    config = replace(evidence.config, vlm_spatial_side=16)
    model = Student(2123, 7, "samples", hidden=8, components=2,
                    gripper_mode="categorical", feature_normalization="standardize")
    evidence.config = config
    encoder = encoder_preprocessing_manifest(
        config.vlm_model, config.vlm_revision, 576, 16, "continuous",
    )
    model.fit_input_normalizer(torch.stack([torch.full((2123,), float(i)) for i in range(3)]),
                               encoder_manifest=encoder)
    model.input_normalizer.calibration_metadata["training_trial_ids"] = [0, 1, 2]
    evidence.checkpoint.update(config=config.to_dict(), model_spec=model.spec,
                               model=model.state_dict(), encoder_manifest=encoder,
                               input_calibration=model.input_normalizer.calibration_metadata)
    digest = gate.canonical_config_sha256(config)
    evidence.manifest["config_sha256"] = digest
    for document in evidence.documents.values():
        document["config_sha256"] = digest
    evidence.rewrite_checkpoint()
    result = gate.validate_preflight(config, evidence.report)
    assert result["verified_pilots"]["student"]["successes"] == 4


@pytest.mark.parametrize("changed", [
    "missing", "legacy_kind", "few_observations", "inconsistent_observations",
    "few_trials", "duplicate_trials", "heldout_trial", "schema", "semantic_width",
    "spatial_side", "floor", "semantic_scale", "xyz_scale", "angle_mean", "angle_scale",
    "width_mean", "width_scale", "command_mean", "command_scale",
])
def test_calibration_provenance_and_physical_buffers_are_required(evidence, changed):
    metadata = evidence.checkpoint["input_calibration"]
    state = evidence.checkpoint["model"]
    if changed == "missing":
        evidence.checkpoint.pop("input_calibration")
    elif changed == "legacy_kind":
        metadata["kind"] = "training-feature-standardization-v1"
    elif changed == "few_observations":
        metadata["unique_observations"] = 2
    elif changed == "inconsistent_observations":
        metadata["observations"] = 2
    elif changed == "few_trials":
        metadata["training_trial_ids"] = [0, 1]
    elif changed == "duplicate_trials":
        metadata["training_trial_ids"] = [0, 1, 1]
    elif changed == "heldout_trial":
        metadata["training_trial_ids"] = [0, 1, 10]
    elif changed in ("schema", "semantic_width", "spatial_side", "floor"):
        key, value = {
            "schema": ("feature_schema", "smolvlm-last-token-continuous-proprio-v3"),
            "semantic_width": ("semantic_dim", 575), "spatial_side": ("spatial_side", 16),
            "floor": ("min_scale", 0.001),
        }[changed]
        metadata[key] = value
    else:
        key, index, value = {
            "semantic_scale": ("scale", 0, 0.01), "xyz_scale": ("scale", 576, 0.05),
            "angle_mean": ("mean", 579, 1.0), "angle_scale": ("scale", 579, 0.05),
            "width_mean": ("mean", 585, 0.0), "width_scale": ("scale", 585, 0.05),
            "command_mean": ("mean", 586, 1.0), "command_scale": ("scale", 586, 0.05),
        }[changed]
        state[f"input_normalizer.{key}"][index] = value
    evidence.rewrite_checkpoint()
    with pytest.raises(ValueError, match="calibration"):
        gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("buffer", ["mean", "scale"])
def test_spatial_calibration_requires_fixed_pixel_scaling(evidence, buffer):
    test_continuous_spatial_features_match_the_declared_encoder_schema(evidence)
    evidence.checkpoint["model"][f"input_normalizer.{buffer}"][576] = 0.05
    evidence.rewrite_checkpoint()
    with pytest.raises(ValueError, match="fixed RGB/proprioception scaling"):
        gate.validate_preflight(evidence.config, evidence.report)


def test_bare_pass_and_missing_artifacts_do_not_authorize_run(tmp_path, evidence):
    report = tmp_path / "bare.json"
    report.write_text('{"passed": true}')
    with pytest.raises(ValueError, match="schema_version"):
        gate.validate_preflight(evidence.config, report)
    with pytest.raises(ValueError, match="required evidence unavailable"):
        gate.validate_preflight(evidence.config, tmp_path / "missing.json")


@pytest.mark.parametrize("changed", ["checkpoint", "conditioning", "teacher_pilot"])
def test_mutated_artifact_hash_is_rejected(evidence, changed):
    reference = evidence.manifest["artifacts"][changed]
    with (evidence.report.parent / reference["path"]).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match=f"{changed} artifact hash mismatch"):
        gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("changed", ["config", "policy", "controller", "manifest_config"])
def test_stale_configuration_and_code_are_rejected(evidence, changed):
    config = evidence.config
    if changed == "config":
        config = replace(config, labels_per_iteration=config.labels_per_iteration + 1)
    elif changed == "policy":
        (evidence.source_root / "src/ssr_opd/policy.py").write_text("changed implementation")
    elif changed == "controller":
        evidence.controller_source.write_text("changed native controller")
    else:
        evidence.manifest["config_sha256"] = "0" * 64
        evidence.write()
    with pytest.raises(ValueError, match="digest mismatch|source hash mismatch"):
        gate.validate_preflight(config, evidence.report)


@pytest.mark.parametrize("relative", [
    "src/ssr_opd/handoff.py", "src/ssr_opd/async_teacher.py",
    "src/ssr_opd/replay.py", "src/ssr_opd/types.py",
    "upstream/pear/envs/libero/env.py", "upstream/pear/agent_loop/protocol.py",
])
@pytest.mark.parametrize("entrypoint", ["candidate", "long_run"])
def test_changed_control_and_supervision_dependencies_revoke_evidence(
    evidence, relative, entrypoint,
):
    root = (Path(evidence.config.pear_root) if relative.startswith("upstream/")
            else evidence.source_root)
    path = root / relative.removeprefix("upstream/")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("changed runtime implementation after pilot evidence was produced\n")
    with pytest.raises(ValueError, match="source_sha256|source hash mismatch"):
        if entrypoint == "candidate":
            gate.validate_candidate_evidence(
                evidence.config, evidence.checkpoint_path,
                evidence.report.parent / "conditioning.json",
            )
        else:
            gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("changed", ["legacy_gripper", "normalization", "std_floor", "unfitted",
                                     "nan", "zero_scale", "extra_state", "config_binding"])
def test_legacy_or_invalid_candidate_checkpoint_is_rejected(evidence, changed):
    checkpoint = evidence.checkpoint
    if changed == "legacy_gripper":
        checkpoint["model_spec"].pop("gripper_mode")
    elif changed == "normalization":
        checkpoint["model_spec"]["feature_normalization"] = "none"
    elif changed == "std_floor":
        checkpoint["model_spec"].pop("min_action_std")
    elif changed == "unfitted":
        checkpoint["model"]["input_normalizer.fitted"].fill_(False)
    elif changed == "nan":
        checkpoint["model"]["input_normalizer.mean"][0] = float("nan")
    elif changed == "zero_scale":
        checkpoint["model"]["input_normalizer.scale"][0] = 0
    elif changed == "extra_state":
        checkpoint["model"]["unrecognized_weight"] = torch.zeros(1)
    else:
        checkpoint["config"]["seed"] += 1
    evidence.rewrite_checkpoint()
    with pytest.raises(ValueError):
        gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("changed", ["nonpositive_ci", "leaked_episode", "repeated_uid",
                                     "no_permutation", "test_trial", "two_episodes", "nan_error",
                                     "missing_errors", "stale_checkpoint"])
def test_conditioning_must_be_heldout_and_measured(evidence, changed):
    document = evidence.documents["conditioning"]
    rows = document["observations"]
    if changed == "nonpositive_ci":
        for row in rows:
            row["permuted_nll"] = row["matched_nll"]
    elif changed == "leaked_episode":
        document["calibration_episode_ids"].append(rows[0]["episode_id"])
    elif changed == "repeated_uid":
        rows[0]["uid"] = rows[1]["uid"]
    elif changed == "no_permutation":
        rows[0]["permuted_from_uid"] = rows[0]["uid"]
    elif changed == "test_trial":
        rows[0]["trial_id"] = 40
    elif changed == "two_episodes":
        rows[4]["episode_id"] = rows[5]["episode_id"] = rows[0]["episode_id"]
    elif changed == "nan_error":
        document["physical_errors"]["translation_mae_cm"][0] = float("nan")
    elif changed == "missing_errors":
        document.pop("physical_errors")
    else:
        document["checkpoint_sha256"] = "f" * 64
    evidence.write()
    with pytest.raises(ValueError):
        gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("changed", ["closed_gap", "open_gap", "hold_command", "hold_gap",
                                     "no_native_steps", "fake_backend"])
def test_contract_requires_measured_native_motion_and_exact_hold(evidence, changed):
    contract = evidence.documents["controller_contract"]
    rows = contract["measurements"]
    if changed == "closed_gap":
        rows[2]["gap_cm"] = 1.0
    elif changed == "open_gap":
        rows[0]["gap_cm"] = 6.0
    elif changed == "hold_command":
        rows[1]["command_after"] = 0.999
    elif changed == "hold_gap":
        rows[3]["gap_cm"] = 7.0
    elif changed == "no_native_steps":
        rows[0]["native_steps"] = 0
    else:
        contract["backend"] = "mock"
    evidence.write()
    with pytest.raises(ValueError):
        gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("changed", ["zero_success", "abort", "truncated", "test_trial",
                                     "repeat_trial", "two_trials", "teacher_assisted",
                                     "missing_step", "nan_time", "wrong_horizon"])
def test_student_pilot_must_demonstrate_unassisted_full_horizon_success(evidence, changed):
    pilot = evidence.documents["student_pilot"]
    episodes = pilot["episode_records"]
    if changed == "zero_success":
        episodes[0].update(success=False, native_steps=220, termination_reason="environment_done")
        pilot["successes"] = 0
    elif changed == "abort":
        episodes[1]["completed"] = False
    elif changed == "truncated":
        episodes[-1]["native_steps"] = 219
    elif changed == "test_trial":
        episodes[0]["seed"] = 40
    elif changed == "repeat_trial":
        episodes[1]["seed"] = episodes[0]["seed"]
    elif changed == "two_trials":
        episodes.pop()
    elif changed == "teacher_assisted":
        pilot["teacher_queries"] = 1
    elif changed == "missing_step":
        pilot["step_records"].pop()
    elif changed == "nan_time":
        episodes[0]["seconds"] = float("inf")
    else:
        episodes[0]["native_step_limit"] = 30
    evidence.write()
    with pytest.raises(ValueError):
        gate.validate_preflight(evidence.config, evidence.report)


def test_teacher_requires_success_independently_of_student(evidence):
    teacher = evidence.documents["teacher_pilot"]
    teacher["episode_records"][0].update(
        success=False, native_steps=220, termination_reason="environment_done",
    )
    teacher["successes"] = 0
    evidence.write()
    with pytest.raises(ValueError, match="teacher pilot needs at least 4/5"):
        gate.validate_preflight(evidence.config, evidence.report)


def test_conditioning_ci_weights_independent_episodes_not_repeated_observations(evidence):
    conditioning = evidence.documents["conditioning"]
    rows = []
    for episode, count, gain in ((0, 100, 1.0), (1, 2, -1.0), (2, 2, -1.0)):
        for _ in range(count):
            rows.append(dict(uid=f"many-{len(rows)}", episode_id=f"heldout-{episode}",
                             trial_id=episode, matched_nll=0.0, permuted_nll=gain))
    for i, row in enumerate(rows):
        row["permuted_from_uid"] = rows[(i + 1) % len(rows)]["uid"]
    # Pooling observations would claim improvement because one trajectory dominates.
    assert sum(row["permuted_nll"] for row in rows) > 0
    conditioning["observations"] = rows
    conditioning["physical_errors"]["gripper_confusion"] = [[0, 0, 0], [0, 104, 0], [0, 0, 0]]
    evidence.write()
    with pytest.raises(ValueError, match="paired episode bootstrap"):
        gate.validate_preflight(evidence.config, evidence.report)


def test_full_config_canonical_digest_is_order_independent(evidence):
    values = evidence.config.to_dict()
    assert gate.canonical_config_sha256(values) == gate.canonical_config_sha256(
        dict(reversed(list(values.items()))),
    )
    changed = copy.deepcopy(values)
    changed["handoff"]["teacher_timeout_seconds"] += 1
    assert gate.canonical_config_sha256(values) != gate.canonical_config_sha256(changed)


@pytest.mark.parametrize("field", [
    "teacher_reasoning_effort", "teacher_top_p", "teacher_top_k",
    "teacher_repetition_penalty", "teacher_enable_thinking", "teacher_preserve_thinking",
])
def test_inherited_teacher_defaults_cannot_qualify_long_run(evidence, field):
    with pytest.raises(ValueError, match="requires explicit"):
        gate.validate_preflight(replace(evidence.config, **{field: None}), evidence.report)


@pytest.mark.parametrize("field,value", [
    ("top_k", -1), ("top_p", 0.8), ("max_tokens", 6000), ("temperature", 1.0),
])
def test_rehashed_protocol_cannot_change_teacher_distribution(evidence, field, value):
    protocol = evidence.documents["teacher_protocol"]
    protocol["request_manifest"][field] = value
    protocol["request_contract_sha256"] = gate.protocol_sha256(protocol["request_manifest"])
    evidence.write()
    with pytest.raises(ValueError, match="request contract"):
        gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("relative", gate.UPSTREAM_PROMPTS)
def test_prompt_text_change_invalidates_prior_pilot_evidence(evidence, relative):
    path = Path(evidence.config.pear_root) / relative.removeprefix("upstream/")
    path.write_text(path.read_text() + "changed observation interpretation")
    with pytest.raises(ValueError, match="source hash"):
        gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("changed", ["missing", "flag", "records", "source_file", "candidate"])
def test_http_replay_proof_is_reopened_not_accepted_as_a_boolean(evidence, changed):
    proof = evidence.documents["conditioning"]["source_provenance"]
    if changed == "missing":
        evidence.documents["conditioning"].pop("source_provenance")
    elif changed == "flag":
        proof["http_response_derivation_verified"] = False
    elif changed == "records":
        proof["records"] = {"invented": "0" * 64}
        evidence.checkpoint["source_provenance"] = copy.deepcopy(proof)
        evidence.rewrite_checkpoint()
    elif changed == "source_file":
        (Path(proof["directory"]) / "checkpoint.pt").write_bytes(b"changed actual source")
    else:
        evidence.checkpoint["source_provenance"]["integrity_sha256"] = "0" * 64
        evidence.rewrite_checkpoint()
    evidence.write()
    with pytest.raises(ValueError, match="provenance|source.*mismatch|coverage"):
        gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("changed", ["camera_missing", "camera_ci", "instruction", "range",
                                     "proprio_missing", "proprio_ci", "budget", "fit_leak",
                                     "control_weights", "fill"])
def test_visual_evidence_cannot_be_replaced_by_proprio_or_unbound_controls(evidence, changed):
    document = evidence.documents["conditioning"]
    camera, proprio = document["camera_conditioning"], document["proprio_control"]
    if changed == "camera_missing":
        document.pop("camera_conditioning")
    elif changed == "camera_ci":
        for row in camera["observations"]:
            row["camera_permuted_nll"] = row["matched_nll"]
    elif changed == "instruction":
        camera["observations"][0]["instruction_sha256"] = "0" * 64
    elif changed == "range":
        camera["camera_ranges"][0][1] += 1
    elif changed == "proprio_missing":
        document.pop("proprio_control")
    elif changed == "proprio_ci":
        for row in proprio["observations"]:
            row["proprio_only_nll"] = row["matched_nll"]
    elif changed == "budget":
        proprio["updates"] -= 1
    elif changed == "fit_leak":
        proprio["fit_uids"] = ["uid-0"]
    elif changed == "control_weights":
        Path(proprio["control_checkpoint"]["path"]).write_bytes(b"corrupted weights")
    else:
        proprio["image_fill_sha256"] = "0" * 64
    evidence.write()
    with pytest.raises(ValueError, match="camera|proprio|vision versus"):
        gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("changed", ["three_wins", "updated", "weights", "plan_trials",
                                     "baseline_no_gain", "initial_binding"])
def test_five_start_gate_requires_frozen_progress_over_preupdate_baseline(evidence, changed):
    student = evidence.documents["student_pilot"]
    if changed == "three_wins":
        student["episode_records"][0].update(
            success=False, native_steps=220, termination_reason="environment_done",
        )
        student["successes"] -= 1
    elif changed == "updated":
        student["training_updates"] = 1
    elif changed == "weights":
        student["weights_after_sha256"] = "0" * 64
    elif changed == "plan_trials":
        evidence.documents["pilot_plan"]["trial_ids"] = [4, 5, 6, 7, 8]
    elif changed == "baseline_no_gain":
        baseline = evidence.documents["initial_student_pilot"]
        baseline["episode_records"] = copy.deepcopy(student["episode_records"])
        baseline["successes"] = student["successes"]
    else:
        evidence.documents["conditioning"]["initial_checkpoint_sha256"] = "0" * 64
    evidence.write()
    with pytest.raises(ValueError, match="4/5|update|frozen|predeclared|improve|initial"):
        gate.validate_preflight(evidence.config, evidence.report)


@pytest.mark.parametrize("changed", [None, "second_frame", "history_scale", "frames"])
def test_v5_calibration_gate_enforces_shared_frames_and_physical_history(changed):
    manifest = encoder_preprocessing_manifest("synthetic", "fixture", 3, 2, "continuous",
                                               "one_transition")
    width = manifest["observation_feature_dim"]
    frames = torch.stack([torch.full((width,), float(i)) for i in range(3)])
    features = torch.cat((frames, frames, torch.zeros(3, 8)), dim=-1)
    model = Student(manifest["feature_dim"], 7, "samples", hidden=8, components=2,
                    gripper_mode="categorical", feature_normalization="standardize")
    model.fit_input_normalizer(features, manifest)
    metadata = model.input_normalizer.calibration_metadata
    metadata["training_trial_ids"] = [0, 1, 2]
    checkpoint = dict(model=model.state_dict(), input_calibration=metadata)
    config = SimpleNamespace(vlm_history_mode="one_transition", robot_action_contract="bounded",
                             train_trials=list(range(10)))
    if changed == "second_frame":
        checkpoint["model"]["input_normalizer.mean"][width] += 1
    elif changed == "history_scale":
        checkpoint["model"]["input_normalizer.scale"][-1] = .05
    elif changed == "frames":
        metadata["unique_frames"] = 2
    if changed is None:
        gate.validate_checkpoint_calibration(checkpoint, config, manifest)
    else:
        with pytest.raises(ValueError, match="calibration"):
            gate.validate_checkpoint_calibration(checkpoint, config, manifest)
