"""Synthetic staged plumbing; no assets, teacher, CUDA context or native environment."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_bootstrap_pear_opd import opd

from ssr_opd.policy import Student
from ssr_opd.trainer import DistillationTrainer

SPEC = importlib.util.spec_from_file_location(
    "staged", Path(__file__).parents[1] / "scripts/bootstrap_pear_staged_opd.py"
)
staged = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(staged)


def forbidden(*args, **kwargs):
    raise AssertionError("Online constructor or resource operation forbidden")


def reseal(path):
    (path / "integrity.json").unlink()
    staged.bind(path)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    torch.manual_seed(123)
    student = Student(
        4,
        7,
        kind="samples",
        hidden=8,
        components=4,
        gripper_mode="categorical",
        feature_normalization="standardize",
        covariance_mode="fixed",
        fixed_action_std=[0.25, 0.25, 0.25, 0.001, 0.001, 0.001],
    )
    student.input_normalizer.configure_fixed(torch.zeros(4), torch.ones(4), feature_schema="unit")
    data = dict(
        demonstrations=dict(features=torch.randn(8, 4), actions=torch.zeros(8, 7)),
        corrections=[
            dict(uid=f"prior-{i}", features=torch.randn(4), samples=torch.zeros(2, 7))
            for i in range(21)
        ],
    )
    optimizer = DistillationTrainer(student, 1e-3).optimizer
    opd.state_mean_nll(student, data["demonstrations"], data["corrections"]).backward()
    optimizer.step()
    for item in optimizer.state.values():
        item["step"].fill_(600)
    parent = dict(
        model=copy.deepcopy(student.state_dict()),
        model_spec=student.spec,
        optimizer=copy.deepcopy(optimizer.state_dict()),
        rng_state=torch.get_rng_state(),
        config={"unit": True},
        encoder_manifest={"unit": True},
        input_calibration={"unit": True},
        **staged.PARENT_COUNTS,
        total_labels=29,
        continuation_version=2,
        continuation={"old": True},
    )
    cfg = SimpleNamespace(learning_rate=1e-3)
    receipt = {"continuation_parent": {"round_index": 8, "unit": True}}
    parent_dir = tmp_path / "parent"
    (parent_dir / "archive").mkdir(parents=True)
    (parent_dir / "archive" / "old.bin").write_bytes(b"immutable prior bytes")
    plan = dict(parent_run=str(parent_dir), labels_integrity_sha256="unit-labels")
    newfeatures = torch.randn(2, 4)
    labels = [
        dict(
            descriptor=dict(
                uid=f"new-{i}",
                confirmed_student_action=student.deterministic_action_tensor(x[None])[0]
                .detach()
                .tolist(),
            ),
            context={"unit_before_only": i},
            samples=np.zeros((2, 7), np.float32),
            metadata={"unit": i},
            evidence={"unit": i},
        )
        for i, x in enumerate(newfeatures)
    ]
    labels[0]["samples"][:, -1] = 0.125

    def load(*_):
        clone = Student(**student.spec)
        clone.load_state_dict(parent["model"])
        return (
            opd,
            clone.eval(),
            cfg,
            copy.deepcopy(parent),
            copy.deepcopy(data),
            copy.deepcopy(receipt),
        )

    monkeypatch.setattr(staged, "load_parent", load)
    monkeypatch.setattr(staged, "validate_labels", lambda *a: copy.deepcopy(labels))
    monkeypatch.setattr(staged, "gpu_empty", forbidden)
    for owner, name in (
        (opd, "make_teacher"),
        (opd, "make_environment"),
        (opd.bootstrap, "make_encoder"),
        (opd.bootstrap, "FrozenVLMEncoder"),
        (opd.bootstrap, "online_helpers"),
    ):
        monkeypatch.setattr(owner, name, forbidden)
    saved = {}

    def save(root, uid, observation, target, metadata, **kwargs):
        path = (
            Path(root)
            / "observations"
            / (staged.hashlib.sha256(uid.encode()).hexdigest() + ".json")
        )
        path.parent.mkdir(exist_ok=True)
        record = dict(uid=uid, metadata=metadata)
        record_sha = staged.json_sha(record)
        staged.write(path, dict(**record, record_sha256=record_sha))
        saved[uid] = (observation, target, metadata)
        return dict(record=path, record_sha256=record_sha)

    monkeypatch.setattr(opd, "save_labeled_observation", save)
    monkeypatch.setattr(opd, "load_labeled_observation", lambda root, uid, **kw: saved[uid])
    features = tmp_path / "features"
    features.mkdir()
    torch.save(newfeatures, features / "features.pt")
    proof = dict(
        plan=plan,
        source_sha256=staged.sha(staged.__file__),
        parent_checkpoint_sha256=staged.PARENT_SHA,
        labels_integrity_sha256="unit-labels",
        runtime_proof_sha256=staged.RUNTIME_SHA,
        encoder_manifest=parent["encoder_manifest"],
        original_features_were_recorded=False,
        rng_restored=True,
        qualification_evidence=False,
        optimizer_updates=0,
        new_native_actions=0,
        teacher_queries=0,
        parent_actions_reproduced=[
            dict(
                uid=item["descriptor"]["uid"],
                **staged.action_parity(
                    student, x.numpy(), item["descriptor"]["confirmed_student_action"]
                ),
            )
            for item, x in zip(labels, newfeatures, strict=True)
        ],
    )
    staged.write(features / "proof.json", proof)
    staged.bind(features)
    output = tmp_path / "fit"
    return SimpleNamespace(
        plan=plan,
        parent=parent,
        data=data,
        features=features,
        feature_sha=staged.sha(features / "integrity.json"),
        labels=labels,
        output=output,
        student=student,
        newfeatures=newfeatures,
        deadline=SimpleNamespace(remaining=lambda: 500),
    )


def run_fit(s):
    staged.fit(s.plan, s.features, s.feature_sha, s.output, s.deadline)
    return staged.load_staged_batch(s.output, staged.sha(s.output / "checkpoint.pt"), s.deadline)


def test_real_marginal_fit_preserves_lineage_and_uses_no_online_constructors(synthetic):
    s = synthetic
    student, _, state, data = run_fit(s)
    assert state["updates"] == 700 and state["teacher_queries"] == 27
    assert state["student_executed_actions"] == 54 and state["total_labels"] == 31
    assert not state["qualification_evidence"]
    assert opd._same(data["corrections"][:21], s.data["corrections"])
    assert opd._same(data["demonstrations"], s.data["demonstrations"])
    assert torch.equal(state["rng_state"], s.parent["rng_state"])
    initial = torch.load(s.output / "initial-checkpoint.pt", weights_only=True)
    assert opd._same(initial["optimizer"], s.parent["optimizer"])
    assert opd._same(initial["model"], s.parent["model"])
    assert not opd._same(student.state_dict(), s.parent["model"])
    for name in ("input_normalizer.mean", "input_normalizer.scale", "fixed_action_std"):
        assert torch.equal(state["model"][name], s.parent["model"][name])
    diagnostics = staged.read(s.output / "update-diagnostics.json")
    assert [row["update"] for row in diagnostics] == list(range(601, 701))
    assert all(row["replay_only"] is False for row in diagnostics)
    assert (s.output / "archive/old.bin").read_bytes() == b"immutable prior bytes"


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("summary.json", "completed", False),
        ("summary.json", "teacher_queries", 26),
        ("summary.json", "new_native_actions", 2),
        ("summary.json", "optimizer_updates", 99),
        ("summary.json", "initial_nll", 5),
        ("summary.json", "qualification_evidence", True),
        ("manifest.json", "planned_updates", 200),
        ("manifest.json", "fitting_objective", "aux"),
        ("manifest.json", "actual_new_student_actions", 2),
    ],
)
def test_rehashed_metadata_changes_rejected(synthetic, target, field, value):
    s = synthetic
    run_fit(s)
    document = staged.read(s.output / target)
    document[field] = value
    (s.output / target).write_text(json.dumps(document))
    reseal(s.output)
    with pytest.raises(ValueError):
        staged.load_staged_batch(s.output, staged.sha(s.output / "checkpoint.pt"), s.deadline)


@pytest.mark.parametrize(
    "mutation",
    [
        "prior_feature",
        "prior_sample",
        "uid",
        "new_feature",
        "raw_width",
        "archive",
        "calibration",
        "initial_adam",
    ],
)
def test_rehashed_lineage_tampering_rejected(synthetic, mutation):
    s = synthetic
    run_fit(s)
    if mutation == "archive":
        (s.output / "archive/old.bin").write_bytes(b"rewritten")
    elif mutation in ("calibration", "initial_adam"):
        path = s.output / (
            "checkpoint.pt" if mutation == "calibration" else "initial-checkpoint.pt"
        )
        state = torch.load(path, weights_only=True)
        if mutation == "calibration":
            state["model"]["input_normalizer.scale"][0] += 1
        else:
            state["optimizer"]["state"][0]["exp_avg"].add_(1)
        torch.save(state, path)
    else:
        path = s.output / "data.pt"
        data = torch.load(path, weights_only=True)
        if mutation == "prior_feature":
            data["corrections"][0]["features"][0] += 1
        elif mutation == "prior_sample":
            data["corrections"][0]["samples"][0, 0] += 1
        elif mutation == "uid":
            data["corrections"][-1]["uid"] = data["corrections"][0]["uid"]
        elif mutation == "new_feature":
            data["corrections"][-1]["features"][0] += 1
        else:
            data["corrections"][-2]["samples"][:, -1] = 1
        torch.save(data, path)
    reseal(s.output)
    with pytest.raises(ValueError):
        staged.load_staged_batch(s.output, staged.sha(s.output / "checkpoint.pt"), s.deadline)


@pytest.mark.parametrize("index,delta", [(0, 0.001), (6, 1)])
def test_action_parity_must_pass_before_fit(synthetic, index, delta):
    s = synthetic
    expected = list(s.labels[0]["descriptor"]["confirmed_student_action"])
    expected[index] += delta
    with pytest.raises(ValueError, match="recorded parent action"):
        staged.action_parity(s.student, s.newfeatures[0].numpy(), expected)


def test_duplicate_import_is_rejected_before_output(synthetic):
    s = synthetic
    s.labels[0]["descriptor"]["uid"] = s.data["corrections"][0]["uid"]
    proof = staged.read(s.features / "proof.json")
    proof["parent_actions_reproduced"][0]["uid"] = s.labels[0]["descriptor"]["uid"]
    (s.features / "proof.json").write_text(json.dumps(proof))
    reseal(s.features)
    with pytest.raises(ValueError, match="Duplicate"):
        staged.fit(
            s.plan, s.features, staged.sha(s.features / "integrity.json"), s.output, s.deadline
        )
    assert not s.output.exists()


def test_gripper_support_uses_sign_not_raw_width(synthetic):
    s = synthetic
    action = np.array([0, 0, 0, 0, 0, 0, 1], np.float32)
    s.student.deterministic_action_tensor = lambda x: torch.from_numpy(action)[None].repeat(
        len(x), 1
    )
    diag = staged.fit_diagnostics(
        opd,
        s.student,
        s.data["demonstrations"],
        [dict(features=s.newfeatures[0], samples=torch.tensor([[0, 0, 0, 0, 0, 0, 0.125]]))],
    )
    assert diag["rows"][-1]["gripper_in_sample_support"] is True


def test_cuda_constructor_preserves_visible_device_and_never_uses_cpu_helper(monkeypatch):
    calls = []
    core = SimpleNamespace(
        bootstrap=SimpleNamespace(
            make_encoder=forbidden,
            FrozenVLMEncoder=lambda *args, **kwargs: calls.append((args, kwargs)),
        )
    )
    cfg = SimpleNamespace(vlm_model="unit", vlm_revision="pin", vlm_cache_dir="cache")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    staged.make_cuda_encoder(core, cfg)
    assert calls == [
        (
            ("unit", "pin", "cpu", "cache"),
            dict(
                spatial_side=16,
                state_encoding="continuous",
                history_mode="one_transition",
                action_contract="upstream",
            ),
        )
    ]
    assert __import__("os").environ["CUDA_VISIBLE_DEVICES"] == "0"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="single student GPU"):
        staged.make_cuda_encoder(core, cfg)


def test_expired_deadline_fails_closed(monkeypatch):
    monkeypatch.setattr(staged.time, "monotonic", lambda: 100)
    deadline = staged.Deadline()
    monkeypatch.setattr(staged.time, "monotonic", lambda: 671)
    with pytest.raises(TimeoutError):
        deadline.remaining()


@pytest.mark.parametrize(
    "mutation", ["heldout", "actor", "future", "previous", "unconfirmed", "native", "checkpoint"]
)
def test_source_turn_requires_train_parent_and_causal_confirmed_action(mutation):
    cfg = SimpleNamespace(train_trials=[0, 1, 3], validation_trials=[10], test_trials=[30])
    before, after = dict(native_steps=113), dict(native_steps=125)
    action = [0.0] * 7
    row = dict(
        actor="student",
        action_selection="deterministic",
        execution_status="confirmed",
        requested_action=action,
        executed_action=action,
        before=before,
        after=after,
    )
    previous = dict(after=copy.deepcopy(before))
    descriptor = dict(
        trial_id=3,
        native_step=113,
        confirmed_student_action=action,
        policy_version=600,
        actor_checkpoint_sha256=staged.PARENT_SHA,
        before_context_sha256=staged.json_sha(before),
        after_context_sha256=staged.json_sha(after),
    )
    staged.validate_source_turn(row, previous, descriptor, cfg, None)
    if mutation == "heldout":
        descriptor["trial_id"] = 10
    elif mutation == "actor":
        row["actor"] = "teacher"
    elif mutation == "future":
        descriptor["before_context_sha256"] = descriptor["after_context_sha256"]
    elif mutation == "previous":
        previous["after"]["native_steps"] = 112
    elif mutation == "unconfirmed":
        row["execution_status"] = "submitted"
    elif mutation == "native":
        row["after"]["native_steps"] = 281
    else:
        descriptor["actor_checkpoint_sha256"] = "other"
    with pytest.raises(ValueError):
        staged.validate_source_turn(row, previous, descriptor, cfg, None)


@pytest.mark.parametrize(
    "mutation", [None, "one", "length", "boolean_index", "duplicate_index", "model", "malformed"]
)
def test_fresh_pair_is_never_filtered_or_retried(mutation):
    # Use the official codec rather than assuming the upstream macro schema.
    text = (
        "```json\n"
        + json.dumps(opd.encode_action(np.array([0, 0, 0, 0, 0, 0, 0.125]), clip=False))
        + "\n```"
    )
    body = dict(
        model="unit",
        choices=[dict(index=i, finish_reason="stop", message=dict(content=text)) for i in range(2)],
    )
    if mutation == "one":
        body["choices"].pop()
    elif mutation == "length":
        body["choices"][1]["finish_reason"] = "length"
    elif mutation == "boolean_index":
        body["choices"][0]["index"] = False
    elif mutation == "duplicate_index":
        body["choices"][1]["index"] = 0
    elif mutation == "model":
        body["model"] = "other"
    elif mutation == "malformed":
        body["choices"][1]["message"]["content"] = "not an action"
    if mutation:
        with pytest.raises(ValueError):
            staged.decode_complete_pair(opd, body, "unit")
    else:
        pair = staged.decode_complete_pair(opd, body, "unit")
        assert pair.shape == (2, 7)
        assert pair[:, -1].tolist() == [0.125, 0.125]
