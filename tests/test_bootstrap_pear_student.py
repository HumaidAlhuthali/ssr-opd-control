"""Synthetic bootstrap plumbing tests; no model assets, teacher, or native simulator."""

import copy
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_student_online_diagnostic import FakeRawEnv, config

from ssr_opd.hybrid_distribution import HybridActionMixture
from ssr_opd.pear_demonstrations import DemonstrationDataset, PearDemonstration
from ssr_opd.robotics_preflight import validate_checkpoint_calibration
from ssr_opd.types import Observation
from ssr_opd.vlm import SMOLVLM_MODEL, SMOLVLM_REVISION, encoder_preprocessing_manifest

SPEC = importlib.util.spec_from_file_location(
    "bootstrap_pear_student", Path(__file__).parents[1] / "scripts/bootstrap_pear_student.py",
)
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)


class FakeEncoder:
    def __init__(self, calls):
        self.calls = calls
        self.manifest = encoder_preprocessing_manifest(
            SMOLVLM_MODEL, SMOLVLM_REVISION, 576, 16, "continuous", "one_transition", "upstream",
        )
        self.manifest.update(frozen=True, parameters=1)
        self.feature_dim = self.manifest["feature_dim"]

    @staticmethod
    def current(index):
        value = np.zeros(2123, dtype=np.float32)
        value[:576] = np.sin(np.arange(576) * .01 + index * .2)
        value[576:2112] = .5
        value[2112] = index * .1
        value[2118:2121] = 1.
        value[2121:] = 1.
        return value

    def encode(self, observation):
        index = observation.context["state"]["arm"]["x"]
        self.calls.append(index)
        current = self.current(index)
        previous = current if index == 0 else self.current(index - 1)
        return np.concatenate((previous, current, np.zeros(7), [float(index != 0)])).astype(
            np.float32,
        )


@pytest.fixture
def setup(monkeypatch, tmp_path):
    cfg = config(
        student_covariance_mode="fixed", student_fixed_action_std=bootstrap.ARM_STD,
        student_feature_normalization="standardize", vlm_state_encoding="continuous",
        vlm_history_mode="one_transition", vlm_spatial_side=16,
        robot_action_contract="upstream", teacher_context_mode="one_transition",
        teacher_tokenizer_snapshot="unit-only", teacher_context_limit=65536,
        teacher_tokenizer_python=sys.executable,
        teacher_reasoning_effort="medium", teacher_top_p=.95, teacher_top_k=-1,
        teacher_repetition_penalty=1., teacher_enable_thinking=True,
        teacher_preserve_thinking=True,
        hidden=128, components=4, learning_rate=.0003, suite="libero_object", task_id=1,
    )
    rows = tuple(PearDemonstration(
        observation=Observation(np.empty(0, dtype=np.float32), dict(state=dict(arm=dict(x=i)))),
        action=np.asarray([.05 * i, 0, 0, 0, 0, 0, -1 if i > 3 else 0], dtype=np.float32),
        raw_action=dict(unit_fake_index=i), uid=f"unit-demo-{i}", native_step=i * 4,
        provenance=dict(kind="unit-fake-only", training_trial_id=0),
    ) for i in range(8))
    dataset = DemonstrationDataset(rows, dict(kind="unit-fake-only", training_trial_id=0))
    calls = []
    monkeypatch.setattr(bootstrap, "load_demonstrations", lambda path: dataset)
    monkeypatch.setattr(bootstrap, "make_encoder", lambda cfg: FakeEncoder(calls))
    cache = bootstrap.prepare_features(cfg, tmp_path / "unit-source", tmp_path / "cache")
    return cfg, dataset, calls, cache


def test_single_action_warmstart_has_honest_counts_and_immutable_baseline(setup, monkeypatch,
                                                                        tmp_path):
    cfg, dataset, calls, cache = setup
    shapes = []
    original = HybridActionMixture.log_prob

    def audited_log_prob(self, value):
        shapes.append(tuple(value.shape))
        return original(self, value)

    monkeypatch.setattr(HybridActionMixture, "log_prob", audited_log_prob)
    output = bootstrap.train(cache, tmp_path / "run", updates=3)
    assert calls == list(range(8))  # Training reused the eight encoded rows.
    assert shapes and set(shapes) == {(8, 7)}  # No duplicated K=2 supervision.
    initial = torch.load(output / "initial-checkpoint.pt", weights_only=True)
    final = torch.load(output / "checkpoint.pt", weights_only=True)
    summary = json.loads((output / "summary.json").read_text())
    diagnostics = json.loads((output / "update-diagnostics.json").read_text())
    assert [row["update"] for row in diagnostics] == [1, 2, 3]
    assert all(np.isfinite(row["loss_before_update"]) for row in diagnostics)
    assert initial["offline_updates"] == 0 and final["offline_updates"] == 3
    assert initial["updates"] == final["updates"] == 0
    assert final["total_labels"] == final["unique_demonstration_actions"] == 8
    assert final["teacher_samples_per_state"] == 1 and not final["distributional_opd"]
    assert final["input_calibration"]["training_trial_ids"] == [0]
    assert not final["input_calibration"]["production_calibration_eligible"]
    for name in ("input_normalizer.mean", "input_normalizer.scale", "fixed_action_std"):
        assert torch.equal(initial["model"][name], final["model"][name])
    assert summary["new_teacher_queries"] == summary["new_environment_actions"] == 0
    assert not summary["task_success_measured"] and not summary["qualification_evidence"]
    assert len(summary["initial"]["rows"]) == len(summary["final"]["rows"]) == len(dataset.records)
    assert summary["final"]["mean_single_action_nll"] < summary["initial"]["mean_single_action_nll"]
    before = {path.name: bootstrap.sha256(path) for path in output.iterdir()}
    model, loaded_cfg, state, _ = bootstrap.load_run(output)
    assert loaded_cfg.to_dict() == cfg.to_dict() and state["offline_updates"] == 3
    assert model.spec["feature_dim"] == 4254
    assert before == {path.name: bootstrap.sha256(path) for path in output.iterdir()}
    with pytest.raises(ValueError, match="three unique training trial IDs"):
        validate_checkpoint_calibration(state, cfg, state["encoder_manifest"])


@pytest.mark.parametrize("updates", [0, -1, 401, True, 1.5])
def test_unreviewed_update_budget_fails_before_reading_data(tmp_path, updates):
    with pytest.raises(ValueError, match="bounded full-batch"):
        bootstrap.train(tmp_path / "missing-cache", tmp_path / "run", updates)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("gain", [0., -.05, 1.01, float("nan"), float("inf"), True, None])
def test_invalid_semantic_gain_fails_before_reading_data(tmp_path, gain):
    with pytest.raises(ValueError, match="Semantic gain"):
        bootstrap.train(tmp_path / "missing-cache", tmp_path / "run", 1, gain)
    assert not (tmp_path / "run").exists()


def test_semantic_gain_changes_only_two_semantic_blocks(setup):
    cfg, _, _, cache = setup
    _, data, _, _ = bootstrap.load_features(cache)
    default = bootstrap.fit_student(cfg, data)
    explicit_one = bootstrap.fit_student(cfg, data, semantic_gain=1.)
    scaled = bootstrap.fit_student(cfg, data, semantic_gain=.05)
    assert torch.equal(default.input_normalizer.mean, scaled.input_normalizer.mean)
    assert torch.equal(default.input_normalizer.scale, explicit_one.input_normalizer.scale)
    expected_scale = default.input_normalizer.scale.clone()
    blocks = scaled.input_normalizer.calibration_metadata["semantic_gain_transform"][
        "blocks_start_stop"]
    assert blocks == [[0, 576], [2123, 2699]]
    mask = torch.zeros(bootstrap.FEATURE_DIM, dtype=torch.bool)
    for start, stop in blocks:
        expected_scale[start:stop] /= .05
        mask[start:stop] = True
    assert torch.equal(scaled.input_normalizer.scale, expected_scale)
    original_features = data["features"].clone()
    default_features = default.input_normalizer(data["features"])
    scaled_features = scaled.input_normalizer(data["features"])
    assert torch.equal(scaled_features[:, ~mask], default_features[:, ~mask])
    torch.testing.assert_close(scaled_features[:, mask], default_features[:, mask] * .05)
    assert torch.equal(data["features"], original_features)
    assert scaled.input_normalizer.calibration_metadata["semantic_gain"] == .05
    assert not scaled.input_normalizer.calibration_metadata["semantic_gain_transform"][
        "estimated_from_data"]


def test_semantic_gain_is_frozen_and_restored_with_checkpoint(setup, tmp_path):
    _, _, calls, cache = setup
    run = bootstrap.train(cache, tmp_path / "run", updates=3, semantic_gain=.05)
    assert calls == list(range(8))
    initial, _, initial_state, _ = bootstrap.load_run(run, "initial")
    final, _, final_state, _ = bootstrap.load_run(run)
    for name in ("input_normalizer.mean", "input_normalizer.scale", "fixed_action_std"):
        assert torch.equal(initial.state_dict()[name], final.state_dict()[name])
    for state in (initial_state, final_state):
        assert state["semantic_gain"] == state["input_calibration"]["semantic_gain"] == .05
    for name in ("manifest.json", "summary.json"):
        assert json.loads((run / name).read_text())["semantic_gain"] == .05
    data = torch.load(run / "training-data.pt", weights_only=True)
    expected = json.loads((run / "summary.json").read_text())["final"]["rows"]
    actual = final.deterministic_action_tensor(data["features"])
    torch.testing.assert_close(actual, torch.tensor([row["student_action"] for row in expected]),
                               rtol=0, atol=0)


def test_semantic_gain_cannot_be_relabelled_without_matching_buffers(setup, tmp_path):
    _, _, _, cache = setup
    run = bootstrap.train(cache, tmp_path / "run", updates=1, semantic_gain=.05)
    state = torch.load(run / "checkpoint.pt", weights_only=True)
    state["semantic_gain"] = state["input_calibration"]["semantic_gain"] = .1
    torch.save(state, run / "checkpoint.pt")
    for name in ("manifest.json", "summary.json"):
        value = json.loads((run / name).read_text())
        value["semantic_gain"] = .1
        (run / name).write_text(json.dumps(value))
    integrity = json.loads((run / "integrity.json").read_text())
    for name in ("checkpoint.pt", "manifest.json", "summary.json"):
        integrity["files"][name] = bootstrap.sha256(run / name)
    (run / "integrity.json").write_text(json.dumps(integrity))
    with pytest.raises(ValueError, match="calibration/covariance buffers"):
        bootstrap.load_run(run)


@pytest.mark.parametrize("gain", [0., -1., 20.01, float("nan"), float("inf"), True, None])
def test_invalid_proprio_gain_fails_before_reading_data(tmp_path, gain):
    with pytest.raises(ValueError, match="Proprioception gain"):
        bootstrap.train(tmp_path / "missing-cache", tmp_path / "run", 1, .05, gain)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("gain", [.5, 10., 20.])
def test_proprio_gain_scales_only_both_eleven_field_blocks(setup, gain):
    cfg, _, _, cache = setup
    _, data, _, _ = bootstrap.load_features(cache)
    default = bootstrap.fit_student(cfg, data, semantic_gain=.05)
    changed = bootstrap.fit_student(cfg, data, semantic_gain=.05, proprio_gain=gain)
    transform = changed.input_normalizer.calibration_metadata["proprio_gain_transform"]
    assert transform["blocks_start_stop"] == [[2112, 2123], [4235, 4246]]
    assert transform["fields"] == data["encoder_manifest"]["proprio_fields"]
    assert len(transform["fields"]) == 11
    assert transform["fixed_before_optimization"] and not transform["estimated_from_data"]
    assert torch.equal(default.input_normalizer.mean, changed.input_normalizer.mean)
    expected_scale = default.input_normalizer.scale.clone()
    mask = torch.zeros(bootstrap.FEATURE_DIM, dtype=torch.bool)
    for start, stop in transform["blocks_start_stop"]:
        expected_scale[start:stop] /= gain
        mask[start:stop] = True
    assert torch.equal(changed.input_normalizer.scale, expected_scale)
    inputs = data["features"].clone()
    original, scaled = default.input_normalizer(inputs), changed.input_normalizer(inputs)
    assert torch.equal(original[:, ~mask], scaled[:, ~mask])
    torch.testing.assert_close(scaled[:, mask], original[:, mask] * gain)
    assert torch.equal(inputs, data["features"])
    assert changed.input_normalizer.calibration_metadata["semantic_gain"] == .05
    assert not changed.input_normalizer.calibration_metadata["production_calibration_eligible"]


def test_default_proprio_gain_preserves_historical_tensor_math(setup, tmp_path):
    cfg, _, _, cache = setup
    _, data, _, _ = bootstrap.load_features(cache)
    # Recreate the prior semantic-only initialization independently: no proprio transform.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed)
        historical = bootstrap.Student(**bootstrap.online_helpers().student_parameters(
            cfg, bootstrap.FEATURE_DIM)).cpu()
        historical.fit_input_normalizer(data["features"], encoder_manifest=data["encoder_manifest"])
        for start, stop in ((0, 576), (2123, 2699)):
            historical.input_normalizer.scale[start:stop].div_(.05)
        torch.manual_seed(cfg.seed)
        current = bootstrap.fit_student(cfg, data, semantic_gain=.05)
    assert all(torch.equal(value, current.state_dict()[name])
               for name, value in historical.state_dict().items())
    assert torch.equal(historical(data["features"]), current(data["features"]))
    default = bootstrap.train(cache, tmp_path / "default", updates=3, semantic_gain=.05)
    explicit = bootstrap.train(cache, tmp_path / "explicit", updates=3,
                               semantic_gain=.05, proprio_gain=1.)
    for name in ("initial-checkpoint.pt", "checkpoint.pt"):
        left = torch.load(default / name, weights_only=True)
        right = torch.load(explicit / name, weights_only=True)
        assert all(torch.equal(value, right["model"][key]) for key, value in left["model"].items())
        assert left["model_spec"] == right["model_spec"] == historical.spec
    assert json.loads((default / "update-diagnostics.json").read_text()) == json.loads(
        (explicit / "update-diagnostics.json").read_text())


def test_proprio_gain_is_installed_before_optimizer_and_restored_exactly(
    setup, tmp_path, monkeypatch,
):
    cfg, _, calls, cache = setup
    _, data, _, _ = bootstrap.load_features(cache)
    expected = bootstrap.fit_student(cfg, data, .05).input_normalizer.scale.clone()
    expected[2112:2123] /= 10.
    expected[4235:4246] /= 10.
    original_fit = bootstrap.fit_student
    original = torch.optim.Adam
    seen, created = [], []

    def fit(*args, **kwargs):
        student = original_fit(*args, **kwargs)
        created.append(student)
        return student

    def optimizer(parameters, **kwargs):
        assert created and torch.equal(created[-1].input_normalizer.scale, expected)
        assert created[-1].input_normalizer.calibration_metadata["proprio_gain"] == 10.
        seen.append(True)
        return original(parameters, **kwargs)

    monkeypatch.setattr(bootstrap, "fit_student", fit)
    monkeypatch.setattr(torch.optim, "Adam", optimizer)
    run = bootstrap.train(cache, tmp_path / "run", updates=3, semantic_gain=.05, proprio_gain=10.)
    assert seen == [True] and calls == list(range(8))
    initial, _, initial_state, _ = bootstrap.load_run(run, "initial")
    final, _, final_state, _ = bootstrap.load_run(run)
    for name in ("input_normalizer.mean", "input_normalizer.scale", "fixed_action_std"):
        assert torch.equal(initial.state_dict()[name], final.state_dict()[name])
    for state in (initial_state, final_state):
        assert state["proprio_gain"] == state["input_calibration"]["proprio_gain"] == 10.
        assert state["proprio_gain_transform"] == state["input_calibration"][
            "proprio_gain_transform"]
        assert state["total_labels"] == 8 and state["teacher_samples_per_state"] == 1
        assert not state["distributional_opd"] and not state["qualification_evidence"]
    for name in ("manifest.json", "summary.json"):
        record = json.loads((run / name).read_text())
        assert record["proprio_gain"] == 10.
        assert record["proprio_gain_transform"] == final_state["proprio_gain_transform"]
    data = torch.load(run / "training-data.pt", weights_only=True)
    expected = json.loads((run / "summary.json").read_text())["final"]["rows"]
    assert torch.equal(final.deterministic_action_tensor(data["features"]),
                       torch.tensor([row["student_action"] for row in expected]))


@pytest.mark.parametrize("tamper", ["gain", "range", "scale", "manifest"])
def test_proprio_gain_or_buffers_cannot_be_relabelled_after_training(setup, tmp_path, tamper):
    _, _, _, cache = setup
    run = bootstrap.train(cache, tmp_path / "run", updates=1, semantic_gain=.05, proprio_gain=10.)
    state = torch.load(run / "checkpoint.pt", weights_only=True)
    manifest = json.loads((run / "manifest.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    if tamper == "gain":
        state["proprio_gain"] = state["input_calibration"]["proprio_gain"] = 5.
        manifest["proprio_gain"] = summary["proprio_gain"] = 5.
    elif tamper == "range":
        for record in (state, state["input_calibration"], manifest, summary):
            record["proprio_gain_transform"]["blocks_start_stop"][0] = [2112, 2122]
    elif tamper == "scale":
        state["model"]["input_normalizer.scale"][2112] *= 2
    else:
        manifest["proprio_gain"] = 5.
    torch.save(state, run / "checkpoint.pt")
    for name, record in (("manifest.json", manifest), ("summary.json", summary)):
        (run / name).write_text(json.dumps(record))
    integrity = json.loads((run / "integrity.json").read_text())
    for name in ("checkpoint.pt", "manifest.json", "summary.json"):
        integrity["files"][name] = bootstrap.sha256(run / name)
    (run / "integrity.json").write_text(json.dumps(integrity))
    with pytest.raises(ValueError, match="calibration|gain metadata"):
        bootstrap.load_run(run)


def test_cli_passes_explicit_gains_only_to_fresh_training(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(bootstrap, "train", lambda *args: seen.append(args) or tmp_path / "run")
    monkeypatch.setattr(sys, "argv", ["bootstrap_pear_student.py", "train", "--feature-cache",
        str(tmp_path / "cache"), "--output", str(tmp_path / "run"), "--updates", "400",
        "--semantic-gain", ".05", "--proprio-gain", "10"])
    bootstrap.main()
    assert seen == [(tmp_path / "cache", tmp_path / "run", 400, .05, 10.)]


@pytest.mark.parametrize("field,value", [("device", "cuda"), ("hidden", 256),
                                         ("learning_rate", .003), ("task_id", 0)])
def test_configuration_changes_fail_before_encoder(setup, monkeypatch, tmp_path, field, value):
    cfg, _, _, _ = setup
    setattr(cfg, field, value)
    monkeypatch.setattr(bootstrap, "make_encoder", lambda *a: pytest.fail("encoder loaded"))
    with pytest.raises(ValueError, match="reviewed configuration"):
        bootstrap.prepare_features(cfg, tmp_path / "unit-source", tmp_path / "unused")


def test_corrupted_cache_and_changed_raw_demo_are_rejected(setup, monkeypatch, tmp_path):
    _, dataset, _, cache = setup
    modified = dataset.records[0].action.copy()
    modified[0] += .1
    changed = replace(dataset, records=(replace(dataset.records[0], action=modified),
                                        *dataset.records[1:]))
    monkeypatch.setattr(bootstrap, "load_demonstrations", lambda path: changed)
    with pytest.raises(ValueError, match="verified raw teacher episode"):
        bootstrap.train(cache, tmp_path / "invalid-raw", updates=1)
    feature_path = cache / "features.pt"
    feature_path.write_bytes(feature_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        bootstrap.train(cache, tmp_path / "invalid-cache", updates=1)


def test_frozen_evaluation_uses_no_teacher_or_optimizer(setup, monkeypatch, tmp_path):
    _, _, _, cache = setup
    run = bootstrap.train(cache, tmp_path / "run", updates=1)
    helper = bootstrap.online_helpers()
    env = FakeRawEnv([], horizon=3)
    monkeypatch.setattr(helper, "PearLibero", lambda *a, **kw: env)
    monkeypatch.setattr(helper, "PearTeacher", lambda *a, **kw: pytest.fail("teacher call"))
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **kw: pytest.fail("optimizer call"))
    before = {path.name: bootstrap.sha256(path) for path in run.iterdir()}
    output = bootstrap.evaluate(run, tmp_path / "evaluation", trials=[0], max_actions=5)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["weights_unchanged"] and summary["source_unchanged"]
    assert summary["optimizer_updates"] == summary["new_teacher_queries"] == 0
    assert summary["episodes"][0]["completed"] and not summary["episodes"][0]["truncated"]
    assert summary["episodes"][0]["native_steps"] == 3
    assert env.resets == [0] and env.closed
    assert not summary["qualification_evidence"] and not summary["long_run_authorized"]
    assert before == {path.name: bootstrap.sha256(path) for path in run.iterdir()}


def test_heldout_evaluation_rejected_before_encoder_or_simulator(setup, monkeypatch, tmp_path):
    _, _, _, cache = setup
    run = bootstrap.train(cache, tmp_path / "run", updates=1)
    monkeypatch.setattr(bootstrap, "make_encoder", lambda *a: pytest.fail("encoder loaded"))
    with pytest.raises(ValueError, match="TRAIN starts"):
        bootstrap.evaluate(run, tmp_path / "heldout", trials=[10])


def test_normalizer_tamper_rejected_even_after_file_rebinding(setup, tmp_path):
    _, _, _, cache = setup
    run = bootstrap.train(cache, tmp_path / "run", updates=1)
    state = torch.load(run / "checkpoint.pt", weights_only=True)
    state["input_calibration"] = copy.deepcopy(state["input_calibration"])
    state["input_calibration"]["training_trial_ids"] = [0, 1, 2]
    torch.save(state, run / "checkpoint.pt")
    integrity = json.loads((run / "integrity.json").read_text())
    integrity["files"]["checkpoint.pt"] = bootstrap.sha256(run / "checkpoint.pt")
    (run / "integrity.json").write_text(json.dumps(integrity))
    with pytest.raises(ValueError, match="calibration provenance"):
        bootstrap.load_run(run)
