"""Synthetic archives; no real teacher, simulator, cloud or training data."""

import importlib.util
from pathlib import Path

import pytest
import torch
from test_student_online_diagnostic import config, dependencies, diagnostic

from ssr_opd.diagnostic_continuation import sha256

SPEC = importlib.util.spec_from_file_location(
    "multiround_analysis", Path(__file__).parents[1] / "scripts/analyze_student_multiround.py",
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def fake_chain(monkeypatch, tmp_path):
    cfg = config(student_covariance_mode="fixed", student_fixed_action_std=diagnostic.INITIAL_STD)
    parent, child = tmp_path / "parent", tmp_path / "child"
    dependencies(monkeypatch, cfg)
    diagnostic.run(cfg, diagnostic.Settings(), parent, [0],
                   diagnostic.Budget(labels=2, label_batch=2, updates_per_batch=2))
    dependencies(monkeypatch, cfg)
    diagnostic.run(cfg, diagnostic.Settings(), child, [0],
                   diagnostic.Budget(labels=4, label_batch=2, updates_per_batch=2),
                   continue_from=parent)
    return parent, child


def test_analysis_preserves_archive_rng_and_uses_all_samples(monkeypatch, tmp_path):
    parent, child = fake_chain(monkeypatch, tmp_path)
    hashes = {str(p): sha256(p) for p in tmp_path.rglob("*") if p.is_file()}
    rng = torch.get_rng_state().clone()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **kw: pytest.fail("optimizer call"))
    report = analysis.analyze(child)
    assert torch.equal(rng, torch.get_rng_state())
    assert hashes == {str(p): sha256(p) for p in tmp_path.rglob("*") if p.is_file()}
    assert report["raw_http_response_derivation_verified"]
    assert report["parent_updates"] == 2 and report["final_updates"] == 6
    assert report["parent_labels"] == 2 and report["final_labels"] == 6
    assert report["new_optimizer_updates"] == report["new_teacher_queries"] == 0
    assert report["groups"]["new_observations"]["samples"] == 8
    assert report["groups"]["parent_observations"]["samples"] == 4
    assert report["groups"]["all_replay"]["samples"] == 12
    assert set(report["new_rows_by_collection_policy"]) == {"2", "4"}
    coverage = report["groups"]["new_observations"]["teacher_command_coverage"]
    assert coverage["close"] == 8 and coverage["positive_z"] == 0
    assert report["gradient_diagnostics"]["updates"] == 4
    assert report["gradient_diagnostics"]["records"][0]["update"] == 3


def test_corrupted_parent_http_evidence_is_rejected(monkeypatch, tmp_path):
    parent, child = fake_chain(monkeypatch, tmp_path)
    path = next((parent / "archive").rglob("*.json"))
    path.write_text(path.read_text() + "broken")
    with pytest.raises(ValueError):
        analysis.analyze(child)


def test_fresh_run_is_not_a_continuation(monkeypatch, tmp_path):
    parent, _ = fake_chain(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="strict continuation"):
        analysis.analyze(parent)
