"""Synthetic archived probes only; no services, teacher inference or native physics."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from test_student_online_diagnostic import config, dependencies, diagnostic

from ssr_opd.diagnostic_continuation import bind_finished_run, sha256
from ssr_opd.policy import Student

SPEC = importlib.util.spec_from_file_location(
    "gradient_probe_analysis",
    Path(__file__).parents[1] / "scripts/analyze_student_gradient_probe.py",
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def fake_probe(monkeypatch, directory):
    cfg = config(student_covariance_mode="fixed", student_fixed_action_std=diagnostic.INITIAL_STD)
    dependencies(monkeypatch, cfg)
    diagnostic.run(cfg, diagnostic.Settings(), directory, [0],
                   diagnostic.Budget(labels=4, label_batch=4, updates_per_batch=2))
    return directory


def test_verified_analysis_is_read_only_and_uses_all_samples(monkeypatch, tmp_path):
    directory = fake_probe(monkeypatch, tmp_path / "probe")
    hashes = {str(path): sha256(path) for path in directory.rglob("*") if path.is_file()}
    rng_before = torch.get_rng_state().clone()
    # After fixture creation even a hidden optimizer step is an error.
    monkeypatch.setattr(torch.optim.Adam, "step",
                        lambda *args, **kwargs: pytest.fail("optimizer call"))
    report = analysis.analyze(directory)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert hashes == {str(path): sha256(path) for path in directory.rglob("*") if path.is_file()}
    assert report["raw_http_response_derivation_verified"]
    assert report["observed_labels"] == 4
    assert report["teacher_samples_per_observation"] == 2
    assert report["new_optimizer_updates"] == report["new_teacher_queries"] == 0
    assert report["qualification_evidence"] is False
    assert report["gradient_diagnostics"]["updates"] == 2
    state = torch.load(directory / "checkpoint.pt", weights_only=True)
    model = Student(**state["model_spec"])
    model.load_state_dict(state["model"])
    x = torch.stack([row["features"] for row in state["replay"]])
    y = torch.stack([row["values"] for row in state["replay"]])
    expected = -model.distribution(x).log_prob(y.transpose(0, 1)).mean()
    assert report["final"]["batch_loss_equal_weight_all_rows"] == pytest.approx(
        float(expected.detach()),
    )
    assert all(len(row["nll_each_teacher_sample"]) == 2 for row in report["final"]["observations"])
    confusion = report["final"]["physical_errors"][
        "gripper_confusion_rows_teacher_cols_student_close_hold_open"
    ]
    assert sum(map(sum, confusion)) == 8


def test_raw_teacher_corruption_is_rejected(monkeypatch, tmp_path):
    directory = fake_probe(monkeypatch, tmp_path / "probe")
    response = next((directory / "archive").rglob("*.json"))
    response.write_text(response.read_text() + "broken")
    with pytest.raises((ValueError, json.JSONDecodeError)):
        analysis.analyze(directory)


def test_even_rebound_initial_checkpoint_must_be_the_zero_update_baseline(monkeypatch, tmp_path):
    directory = fake_probe(monkeypatch, tmp_path / "probe")
    initial_path = directory / "initial-checkpoint.pt"
    initial = torch.load(initial_path, weights_only=True)
    initial["updates"] = 1
    torch.save(initial, initial_path)
    digest = sha256(initial_path)
    state = torch.load(directory / "checkpoint.pt", weights_only=True)
    state["initial_checkpoint_sha256"] = digest
    torch.save(state, directory / "checkpoint.pt")
    for name in ("manifest.json", "summary.json"):
        path = directory / name
        record = json.loads(path.read_text())
        record["initial_checkpoint_sha256"] = digest
        path.write_text(json.dumps(record))
    bind_finished_run(directory, True)
    with pytest.raises(ValueError, match="zero initial"):
        analysis.analyze(directory)


def test_changed_fixed_covariance_cannot_appear_as_learning(monkeypatch, tmp_path):
    directory = fake_probe(monkeypatch, tmp_path / "probe")
    state = torch.load(directory / "checkpoint.pt", weights_only=True)
    state["model"]["fixed_action_std"][0] *= 0.5
    torch.save(state, directory / "checkpoint.pt")
    bind_finished_run(directory, True)
    with pytest.raises(ValueError, match="fixed transform"):
        analysis.analyze(directory)


def test_physical_metrics_and_confusion_have_explicit_units():
    model = Student(feature_dim=2, action_dim=7, kind="samples", hidden=2, components=1,
                    gripper_mode="categorical", covariance_mode="fixed",
                    fixed_action_std=diagnostic.INITIAL_STD, mean_initialization="zero")
    with torch.no_grad():
        model.head.bias[-3:] = torch.tensor([0.0, 4.0, 0.0])
    targets = torch.tensor([[[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
                             [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]])
    result = analysis.evaluate_rows(model, torch.zeros(1, 2), targets, [dict(uid="synthetic")])
    assert result["observations"][0]["teacher_xyz_cm"][0] == [10.0, 0.0, 0.0]
    assert result["physical_errors"]["arm_mae_all_teacher_samples"]["x_cm"] == 5.0
    confusion = result["physical_errors"][
        "gripper_confusion_rows_teacher_cols_student_close_hold_open"
    ]
    assert confusion == [
        [0, 1, 0], [0, 0, 0], [0, 1, 0],
    ]


def test_malformed_gradient_diagnostics_fail_instead_of_becoming_zero():
    with pytest.raises(ValueError, match="Missing or inconsistent"):
        analysis.gradient_summary([dict(update=1, loss=0.0, diagnostics=None)], 1)
