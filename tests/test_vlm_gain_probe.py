"""Development/evaluation separation and the no-new-label control contract."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "gain_probe", Path(__file__).parents[1] / "scripts/vlm_gain_probe.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_locked_evaluation_starts_rejected_before_loading_any_runtime(tmp_path):
    with pytest.raises(ValueError, match="Only predeclared training"):
        probe.evaluate(dict(trial_ids=[40, 41], training_trial_ids=list(range(10))),
                       tmp_path, 0, None)


def test_demo_control_cannot_import_a_student_correction(monkeypatch, tmp_path):
    rows = [dict(origin="teacher_demonstration") for _ in range(7)]
    rows.append(dict(origin="current_on_policy_pool"))
    monkeypatch.setattr(probe.torch, "load", lambda *a, **k:
                        dict(encoder_manifest={}, rows=rows))
    state = dict(updates=400, phase="demonstrations", spec=dict(objective="forward_kl"))
    base = SimpleNamespace(load_head=lambda *a, **k: (None, state))
    with pytest.raises(ValueError, match="original eight demonstrations"):
        probe.demo_control(dict(feature_file="unit", warmstart="unit"), tmp_path, 0, base)


def test_control_cannot_switch_loss_family_from_parent(monkeypatch, tmp_path):
    monkeypatch.setattr(probe.torch, "load", lambda *a, **k: dict(encoder_manifest={}))
    state = dict(updates=400, phase="demonstrations", spec=dict(objective="forward_kl"))
    base = SimpleNamespace(load_head=lambda *a, **k: (None, state))
    with pytest.raises(ValueError, match="same-objective"):
        probe.demo_control(dict(feature_file="unit", warmstart="unit", objective="mse"),
                           tmp_path, 0, base)


def test_unknown_objective_rejected_before_loading_runtime():
    with pytest.raises(ValueError, match="fixed MSE or distributional"):
        probe.check(dict(objective="unknown"))


def test_expanded_baseline_cannot_read_final_starts(tmp_path):
    with pytest.raises(ValueError, match="declared Object tasks"):
        probe.expanded_baseline(dict(trial_ids=[40], suite_tasks=[["libero_object", 0],
                               ["libero_object", 6]]), tmp_path, 0, None)


def test_cpu_probe_rejects_heldout_starts_before_loading_model(tmp_path):
    with pytest.raises(ValueError, match="small TRAIN cases"):
        probe.cpu_probe(dict(conditions=[["libero_object", 6, 25]]), tmp_path, 0, None)


def test_validation_cannot_consume_final_test_or_training_starts(tmp_path):
    for trials in ([0, 1, 3], list(range(25, 50)), [10, 11, 25]):
        with pytest.raises(ValueError, match="exactly VAL10"):
            probe.validation(dict(trial_ids=trials), tmp_path, 0, None)
