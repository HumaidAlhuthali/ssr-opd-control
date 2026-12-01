"""Synthetic CPU concurrency tests; these do not supply robotics qualification."""

import importlib.util
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from ssr_opd.handoff import HandoffConfig, HandoffController, Phase, ValidationResult
from ssr_opd.policy import Student
from ssr_opd.replay import Example
from ssr_opd.types import TeacherTarget

SPEC = importlib.util.spec_from_file_location(
    "scheduler_integration_example",
    Path(__file__).parents[1] / "scripts/scheduler_integration_example.py",
)
example = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = example
SPEC.loader.exec_module(example)
FEATURES = np.ones(3, dtype=np.float32)


def setup():
    student = Student(3, 2, hidden=8, feature_normalization="standardize")
    student.fit_input_normalizer(torch.tensor([[0., 0., 0.], [2., 2., 2.]]))
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.zero_()
        student.head.bias.copy_(torch.tensor([-.1, .1]))
    controller = HandoffController(HandoffConfig(), 1.)
    contract = dict(encoder="unit-only", calibration=student.input_normalizer.calibration_metadata)
    exchange = example.SnapshotExchange(student, controller, contract=contract)
    return student, controller, exchange, contract


def batch():
    target = TeacherTarget("categorical", np.array([.9, .1], dtype=np.float32))
    return [Example("synthetic-only", FEATURES, target, 0, "student", 0)]


def trained_candidate(exchange):
    candidate = exchange.begin_candidate(learning_rate=.5)
    assert np.isfinite(candidate.update(batch()))
    return candidate, candidate.seal()


def validation(version, name):
    # Explicitly fabricated unit evidence; real callers first verify evaluator artifacts.
    return ValidationResult(version, name, tuple(f"{name}-{i}" for i in range(20)),
                            20, True, 0, 0)


def test_model_buffers_contract_and_sealed_copy_are_independent():
    student, _, exchange, contract = setup()
    old = exchange.infer(FEATURES)
    candidate, sealed = trained_candidate(exchange)
    assert sealed.identity.sha256 != old.identity.sha256
    assert exchange.infer(FEATURES) == old
    original_candidate_hash = sealed.identity.sha256
    candidate.update(batch())
    with torch.no_grad():
        student.input_normalizer.mean.fill_(50.)
        student.head.bias.fill_(100.)
    contract["calibration"]["observations"] = 999
    assert exchange.infer(FEATURES) == old
    assert example._digest(sealed._policy._student, sealed._policy._contract_json) == (
        original_candidate_hash
    )
    assert not any(p.requires_grad for p in sealed._policy._student.parameters())
    assert not sealed._policy._student.training
    exchange.publish(sealed)
    assert exchange.infer(FEATURES).identity == sealed.identity


def test_hybrid_robot_head_preserves_fixed_covariance_and_detached_actions():
    student = Student(
        3, 7, kind="samples", hidden=8, components=2, gripper_mode="categorical",
        mean_initialization="zero", covariance_mode="fixed",
        fixed_action_std=[.25, .25, .25, .001, .001, .001],
    )
    exchange = example.SnapshotExchange(
        student, HandoffController(HandoffConfig(), 1.), contract={"synthetic_features": 3},
    )
    before = exchange.infer(FEATURES)
    original_action = before.action.copy()
    before.action.fill(9.)
    np.testing.assert_array_equal(exchange.infer(FEATURES).action, original_action)
    candidate = exchange.begin_candidate(learning_rate=.001)
    target = TeacherTarget("samples", np.array([
        [.1, .1, .1, 0, 0, 0, -1], [.2, .2, .2, 0, 0, 0, -1],
    ], dtype=np.float32))
    candidate.update([Example("unit-robot-state", FEATURES, target, 0, "student", 0)])
    sealed = candidate.seal()
    torch.testing.assert_close(sealed._policy._student.fixed_action_std, student.fixed_action_std)
    exchange.publish(sealed)
    after = exchange.infer(FEATURES)
    assert after.action.shape == (7,) and after.action[-1] in (-1, 0, 1)
    assert after.identity.sha256 != before.identity.sha256


def test_inference_is_unchanged_during_partial_optimizer_step(monkeypatch):
    _, _, exchange, _ = setup()
    candidate = exchange.begin_candidate(learning_rate=.5)
    old = exchange.infer(FEATURES)
    halfway, release = threading.Event(), threading.Event()
    original_step = candidate._trainer.optimizer.step

    def split_step(*args, **kwargs):
        # Deliberately expose a partial optimizer mutation inside the private learner.
        with torch.no_grad():
            candidate._trainer.student.head.bias.add_(torch.tensor([5., -5.]))
        halfway.set()
        assert release.wait(5), "test failed to release learner"
        return original_step(*args, **kwargs)

    monkeypatch.setattr(candidate._trainer.optimizer, "step", split_step)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(candidate.update, batch())
        try:
            assert halfway.wait(5), "learner did not reach partial update"
            assert all(exchange.infer(FEATURES) == old for _ in range(10))
        finally:
            release.set()
        assert np.isfinite(future.result(timeout=5))
    sealed = candidate.seal()
    exchange.publish(sealed)
    new = exchange.infer(FEATURES)
    assert new.identity == sealed.identity and new.action != old.action


def test_reader_keeps_complete_old_snapshot_across_publication(monkeypatch):
    _, _, exchange, _ = setup()
    old = exchange.infer(FEATURES)
    _, sealed = trained_candidate(exchange)
    captured, release = threading.Event(), threading.Event()
    original_act = example._FrozenPolicy.act

    def blocked_act(snapshot, features):
        if snapshot.identity == old.identity:
            captured.set()
            assert release.wait(5), "test failed to release old reader"
        return original_act(snapshot, features)

    monkeypatch.setattr(example._FrozenPolicy, "act", blocked_act)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(exchange.infer, FEATURES)
        try:
            assert captured.wait(5)
            exchange.publish(sealed)
            new = exchange.infer(FEATURES)
            assert new.identity == sealed.identity and new.action != old.action
        finally:
            release.set()
        assert future.result(timeout=5) == old


def test_only_control_thread_at_completed_action_boundary_can_publish():
    _, _, exchange, _ = setup()
    _, sealed = trained_candidate(exchange)
    before = exchange.identity
    with exchange.control_step() as snapshot:
        assert snapshot.act(FEATURES).identity == before
        with pytest.raises(RuntimeError, match="boundary"):
            exchange.publish(sealed)
        with pytest.raises(RuntimeError, match="boundary"):
            with exchange.control_step():
                pytest.fail("nested control step")
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="boundary"):
            pool.submit(exchange.publish, sealed).result(timeout=5)
    assert exchange.identity == before
    with pytest.raises(LookupError):
        with exchange.control_step():
            raise LookupError("unit explicit abort")
    exchange.publish(sealed)  # Scope cleanup restored the boundary after the abort.


def test_stale_foreign_and_modified_candidates_fail_without_changing_controller():
    _, controller, exchange, _ = setup()
    _, first = trained_candidate(exchange)
    _, stale = trained_candidate(exchange)
    _, _, foreign_exchange, _ = setup()
    _, foreign = trained_candidate(foreign_exchange)
    with pytest.raises(ValueError, match="foreign"):
        exchange.publish(foreign)
    exchange.publish(first)
    state = controller.state_dict()
    with pytest.raises(ValueError, match="Stale"):
        exchange.publish(stale)
    assert controller.state_dict() == state and exchange.identity == first.identity
    _, modified = trained_candidate(exchange)
    with torch.no_grad():  # Private API violation must not silently retain a wrong content hash.
        modified._policy._student.head.bias.add_(1.)
    with pytest.raises(ValueError, match="mutated"):
        exchange.publish(modified)
    assert controller.state_dict() == state and exchange.identity == first.identity


def test_publication_revokes_evidence_and_requires_new_hash_and_version():
    _, controller, exchange, _ = setup()
    old_identity = exchange.identity
    old_evidence = validation(0, "unit-old")
    exchange.observe_validation(old_identity, old_evidence)
    assert controller.phase == Phase.TRIAL and controller.validations == 1
    _, sealed = trained_candidate(exchange)
    exchange.publish(sealed)
    assert controller.phase == Phase.STARTUP and controller.validations == 0
    assert controller.validation_batches == controller.validation_episodes == []
    with pytest.raises(ValueError, match="version and hash"):
        exchange.observe_validation(old_identity, old_evidence)
    new_evidence = validation(1, "unit-new")
    with pytest.raises(ValueError, match="version and hash"):
        exchange.observe_validation(replace(sealed.identity, sha256="wrong"), new_evidence)
    with pytest.raises(ValueError, match="version and hash"):
        exchange.observe_validation(sealed.identity, old_evidence)
    exchange.observe_validation(sealed.identity, new_evidence)
    assert controller.phase == Phase.TRIAL and controller.validations == 1


def test_binding_includes_contract_and_rejects_existing_controller_evidence():
    student, controller, exchange, contract = setup()
    different = example.SnapshotExchange(
        student, HandoffController(HandoffConfig(), 1.), contract={**contract, "encoder": "other"},
    )
    assert different.identity.sha256 != exchange.identity.sha256
    with pytest.raises(ValueError, match="fresh handoff controller"):
        example.SnapshotExchange(student, controller, contract=contract)


def test_external_version_activation_cannot_reuse_unbound_evidence():
    _, controller, exchange, _ = setup()
    before = exchange.identity
    _, sealed = trained_candidate(exchange)
    controller.activate_policy(sealed.identity.version)
    controller.observe_validation_result(validation(sealed.identity.version, "unit-unbound"))
    with pytest.raises(RuntimeError, match="outside this snapshot exchange"):
        exchange.publish(sealed)
    assert exchange.identity == before


def test_synthetic_demo_uses_real_update_without_any_validation():
    result = example.synthetic_demo()
    assert result["optimizer_steps"] == 1 and result["validation_batches"] == 0
    assert result["handoff_phase"] == "teacher_startup"
    assert result["before"]["version"] == 0 and result["after"]["version"] == 1
    assert result["before"]["sha256"] != result["after"]["sha256"]
    assert result["robotics_evaluation"] is False
