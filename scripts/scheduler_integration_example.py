"""CPU integration example, not a scheduler or evidence of robotics performance.

The caller supplies validated Student weights and the exact encoder/calibration
contract from its checkpoint loader. This example does not verify PEAR provenance,
collect labels, select batches, schedule resources, or authorize robot actions.
Run --synthetic-demo for one explicitly synthetic CPU update, with no qualification.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from uuid import uuid4

import numpy as np
import torch

from ssr_opd.handoff import HandoffConfig, HandoffController, ValidationResult
from ssr_opd.policy import Student
from ssr_opd.replay import Example
from ssr_opd.trainer import DistillationTrainer
from ssr_opd.types import TeacherTarget


@dataclass(frozen=True)
class PolicyIdentity:
    version: int
    sha256: str


@dataclass(frozen=True)
class InferenceResult:
    identity: PolicyIdentity
    action: int | np.ndarray
    uncertainty: float


def _digest(student, contract_json):
    """Content identity, not the serialized checkpoint-file hash or qualification."""
    digest = hashlib.sha256(b"scheduler-example-student-v1\0")
    metadata = json.dumps(dict(spec=student.spec, contract=json.loads(contract_json)),
                          sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    digest.update(len(metadata).to_bytes(8, "big") + metadata)
    for name, tensor in sorted(student.state_dict().items()):
        if tensor.device.type != "cpu":
            raise ValueError("This integration example accepts CPU students only")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError("Cannot publish nonfinite model parameters or buffers")
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode()
        data = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(len(header).to_bytes(8, "big") + header)
        digest.update(len(data).to_bytes(8, "big") + data)
    return digest.hexdigest()


class _FrozenPolicy:
    """Private, detached model; no parameter/state-dict accessor is exposed."""

    def __init__(self, student, contract_json, version):
        if any(tensor.device.type != "cpu" for tensor in student.state_dict().values()):
            raise ValueError("This integration example accepts CPU students only")
        self._student = copy.deepcopy(student).eval().requires_grad_(False)
        self._contract_json = contract_json
        self._identity = PolicyIdentity(version, _digest(self._student, contract_json))

    @property
    def identity(self):
        return self._identity

    def act(self, features):
        # No mutable learner tensor or mode is ever used by inference.
        with torch.inference_mode():
            action, uncertainty = self._student.act(features, deterministic=True)
        return InferenceResult(self.identity, action, uncertainty)


@dataclass(frozen=True)
class SealedCandidate:
    base: PolicyIdentity
    _publisher_id: str
    _policy: _FrozenPolicy

    @property
    def identity(self):
        return self._policy.identity


class LearnerCandidate:
    """One private mutable learner, with serialized complete updates and sealing."""

    def __init__(self, base, publisher_id, learning_rate):
        self._base, self._publisher_id = base, publisher_id
        self._lock = threading.Lock()
        learner = copy.deepcopy(base._student).train().requires_grad_(True)
        self._trainer = DistillationTrainer(learner, learning_rate)

    def update(self, batch):
        # Caller owns batch selection. This is exactly one real optimizer step.
        with self._lock:
            return self._trainer.update(batch)

    def seal(self):
        # A later learner update cannot mutate this independent candidate snapshot.
        with self._lock:
            policy = _FrozenPolicy(self._trainer.student, self._base._contract_json,
                                   self._base.identity.version + 1)
        return SealedCandidate(self._base.identity, self._publisher_id, policy)


class SnapshotExchange:
    """Atomic reference exchange; all controller calls stay on the control thread.

    Hold control_step() from observation/inference through command completion (or
    explicit abort), including any teacher wait. Background infer() calls are only
    read-only predictions; the existing handoff arbiter still owns action dispatch.
    Python privacy is an API convention, not a security boundary against callers
    deliberately accessing underscored internals.
    """

    def __init__(self, student: Student, controller: HandoffController, *, contract: dict,
                 version=0):
        if type(version) is not int or version < 0 or controller.last_version != -1:
            raise ValueError("Use a nonnegative version and a fresh handoff controller")
        contract_json = json.dumps(contract, sort_keys=True, allow_nan=False)
        self._active = _FrozenPolicy(student, contract_json, version)
        self._controller, self._control_thread = controller, threading.get_ident()
        self._lock, self._in_step = threading.Lock(), False
        self._publisher_id = uuid4().hex
        controller.activate_policy(version)

    @property
    def identity(self):
        with self._lock:
            return self._active.identity

    def infer(self, features):
        with self._lock:
            snapshot = self._active
        # Existing readers keep the old snapshot alive across publication.
        return snapshot.act(features)

    def begin_candidate(self, *, learning_rate):
        with self._lock:
            snapshot = self._active
        return LearnerCandidate(snapshot, self._publisher_id, learning_rate)

    def _require_boundary(self):
        if threading.get_ident() != self._control_thread or self._in_step:
            raise RuntimeError("Publication/evidence changes require a control-thread boundary")
        if self._controller.last_version != self._active.identity.version:
            raise RuntimeError("Controller version changed outside this snapshot exchange")

    @contextmanager
    def control_step(self):
        self._require_boundary()
        with self._lock:
            self._in_step, snapshot = True, self._active
        try:
            yield snapshot
        finally:
            with self._lock:
                self._in_step = False

    def publish(self, candidate: SealedCandidate):
        self._require_boundary()
        with self._lock:
            if (candidate._publisher_id != self._publisher_id
                    or candidate.base != self._active.identity
                    or candidate.identity.version != self._active.identity.version + 1):
                raise ValueError("Stale or foreign candidate; rebase on the active snapshot")
            # Fail closed if a caller violated the private snapshot API.
            if _digest(candidate._policy._student, candidate._policy._contract_json) != (
                candidate.identity.sha256
            ):
                raise ValueError("Sealed candidate was mutated")
            self._controller.activate_policy(candidate.identity.version)
            self._active = candidate._policy
        return candidate.identity

    def observe_validation(self, identity: PolicyIdentity, result: ValidationResult):
        """Bind caller-verified held-out evidence; never relabel old-version results."""
        self._require_boundary()
        with self._lock:
            if identity != self._active.identity or result.policy_version != identity.version:
                raise ValueError("Validation must bind the active snapshot version and hash")
            self._controller.observe_validation_result(result)


def synthetic_demo():
    """One synthetic CPU update; no PEAR, validation evidence, or native execution."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        student = Student(3, 2, hidden=8)
    controller = HandoffController(HandoffConfig(), teacher_success=1.)
    exchange = SnapshotExchange(student, controller, contract={"synthetic_unit_features": 3})
    features = np.ones(3, dtype=np.float32)
    before = exchange.infer(features)
    candidate = exchange.begin_candidate(learning_rate=.01)
    target = TeacherTarget("categorical", np.array([.1, .9], dtype=np.float32))
    loss = candidate.update([Example("synthetic-only", features, target, 0, "student", 0)])
    sealed = candidate.seal()
    with exchange.control_step() as snapshot:
        assert snapshot.act(features).identity == before.identity
        # No publication inside this scope, which would include dispatch/teacher wait.
    exchange.publish(sealed)
    after = exchange.infer(features)
    return dict(kind="synthetic-snapshot-integration-example", before=asdict(before.identity),
                after=asdict(after.identity), optimizer_steps=1, synthetic_loss=loss,
                handoff_phase=controller.phase.value, validation_batches=controller.validations,
                robotics_evaluation=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-demo", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(synthetic_demo(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
