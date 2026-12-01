"""Synthetic frozen-validation pipeline checks; all environment results are unit fakes."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_student_online_diagnostic import FakeRawEnv, config

from ssr_opd.handoff import Phase

SPEC = importlib.util.spec_from_file_location(
    "bootstrap_pear_validation", Path(__file__).parents[1] / "scripts/bootstrap_pear_validation.py",
)
validation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validation)


class FrozenStudent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("semantic_scale", torch.tensor([20.]))

    def act(self, features, deterministic):
        assert deterministic
        return np.zeros(7, dtype=np.float32), .1


class Env(FakeRawEnv):
    def __init__(self, failures=(), abort_trial=None, truncated=False):
        super().__init__([], horizon=280)
        self.failures, self.abort_trial, self.truncated = failures, abort_trial, truncated
        self.recordings = []

    def reset(self, trial):
        self.current_trial = trial
        return super().reset(trial)

    def step_with_actor(self, action, *, actor):
        assert actor == "student"
        if self.current_trial == self.abort_trial:
            raise RuntimeError("unit native abort")
        success = self.current_trial not in self.failures and not self.truncated
        native = 1 if success or self.truncated else 280
        self.actions.append(action.copy())
        self.observation = self.make_observation(native, float(self.current_trial) + 1)
        return self.observation, not self.truncated, success


@pytest.fixture
def setup(monkeypatch):
    cfg = config(robot_action_contract="upstream")
    student = FrozenStudent()
    state = dict(encoder_manifest={"unit-only": True})
    receipt = dict(parent_binding=dict(files={"checkpoint.pt": "unit-sha"}))
    monkeypatch.setattr(validation.opd, "load_parent", lambda *args: (
        student, cfg, state, {}, receipt))
    monkeypatch.setattr(validation.bootstrap, "make_encoder", lambda config: SimpleNamespace(
        manifest=state["encoder_manifest"]))
    monkeypatch.setattr(torch.optim, "Adam", lambda *args, **kwargs: pytest.fail("optimizer"))
    monkeypatch.setattr(validation.handoff, "make_teacher",
                        lambda *args, **kwargs: pytest.fail("teacher"))
    return cfg, student


@pytest.mark.parametrize("failures,phase", [(3, Phase.TRIAL), (4, Phase.STARTUP)])
def test_all_twenty_starts_keep_failures_and_only_genuine_gate_admits_trial(
    setup, tmp_path, monkeypatch, failures, phase,
):
    cfg, student = setup
    env = Env(failures=set(range(10, 10 + failures)))
    monkeypatch.setattr(validation.opd, "make_environment", lambda *args: env)
    output = validation.run(tmp_path / "run", parent="unit", parent_source_root="unit")
    summary = json.loads((output / "summary.json").read_text())
    assert env.resets == list(range(10, 30)) and env.closed
    assert summary["complete"] and summary["completed_episodes"] == 20
    assert summary["successes"] == 20 - failures and len(summary["episodes"]) == 20
    assert summary["teacher_queries"] == summary["optimizer_updates"] == 0
    assert summary["weights_unchanged"] and summary["source_unchanged"]
    assert not summary["student_trial_admitted"] and not summary["deployment_qualified"]
    assert torch.equal(student.semantic_scale, torch.tensor([20.]))
    results, _ = validation.handoff.validation_results(output, "unit-sha", cfg)
    controller = validation.handoff.make_controller(cfg, results)
    assert controller.phase == phase and controller.validations == 1
    assert len(controller.validation_episodes) == 20


def test_abort_keeps_attempted_failure_and_cannot_be_validation_evidence(
    setup, tmp_path, monkeypatch,
):
    cfg, _ = setup
    env = Env(abort_trial=12)
    monkeypatch.setattr(validation.opd, "make_environment", lambda *args: env)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="unit native abort"):
        validation.run(output, parent="unit", parent_source_root="unit")
    summary = json.loads((output / "summary.json").read_text())
    assert not summary["complete"] and summary["attempted_trial_ids"] == [10, 11, 12]
    assert summary["episodes"][-1]["aborted"] and env.closed
    assert not summary["handoff_trial_evidence_ready"]
    with pytest.raises(ValueError, match="provenance/checkpoint"):
        validation.handoff.validation_results(output, "unit-sha", cfg)


def test_macro_truncation_is_retained_for_all_starts_but_never_admitted(
    setup, tmp_path, monkeypatch,
):
    cfg, _ = setup
    env = Env(truncated=True)
    monkeypatch.setattr(validation.opd, "make_environment", lambda *args: env)
    output = validation.run(tmp_path / "run", parent="unit", parent_source_root="unit",
                            max_actions=1)
    summary = json.loads((output / "summary.json").read_text())
    assert env.resets == list(range(10, 30))
    assert not summary["complete"] and all(row["truncated"] for row in summary["episodes"])
    with pytest.raises(ValueError):
        validation.handoff.validation_results(output, "unit-sha", cfg)


def test_deadline_prevents_another_native_action():
    class Expired:
        def remaining(self):
            raise TimeoutError("unit expired")

    raw = Env()
    env = validation.DeadlineEnvironment(raw, Expired())
    with pytest.raises(TimeoutError):
        env.step_with_actor(np.zeros(7), actor="student")
    with pytest.raises(TimeoutError):
        env.reset(10)
    assert raw.actions == raw.resets == []


def test_split_overlap_rejected_before_encoder(setup, tmp_path, monkeypatch):
    cfg, _ = setup
    cfg.train_trials = [0, 10]
    monkeypatch.setattr(validation.bootstrap, "make_encoder", lambda *args: pytest.fail("encoder"))
    with pytest.raises(ValueError, match="exclusively held-out"):
        validation.run(tmp_path / "run", parent="unit", parent_source_root="unit")
    assert not (tmp_path / "run").exists()
