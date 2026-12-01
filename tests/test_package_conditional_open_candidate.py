"""Synthetic packaging tests: no teacher, encoder, native simulator or optimizer."""
import copy
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from ssr_opd.policy import Student
from ssr_opd.trainer import SupportMonitor
from ssr_opd.vlm import (
    SMOLVLM_MODEL,
    SMOLVLM_REVISION,
    FrozenVLMEncoder,
    encoder_preprocessing_manifest,
)

SPEC = importlib.util.spec_from_file_location("package_conditional_open_candidate",
    Path(__file__).parents[1] / "scripts/package_conditional_open_candidate.py")
package = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(package)


def descriptor():
    return dict(kind="pear-independent-conditional-open-v1", architecture="synthetic unit fixture",
                direct_parent_checkpoints=2, shared_unique_training_states=31, K1_states=8,
                K2_states=23, new_optimizer_updates=0, new_teacher_queries=0, new_native_actions=0,
                new_labels=0, ordinary_continuation=False, optimizer_state_present=False,
                deployment_qualified=False, qualification_evidence=False,
                deterministic_rule=package.RULE, formula=package.FORMULA,
                policy_sha256=package.POLICY_SHA, loader_sha256=package.DERIVATIVE_LOADER_SHA,
                base_checkpoint_sha256="1" * 64, open_checkpoint_sha256="2" * 64,
                shared_data_sha256="3" * 64, features43_integrity_sha256="4" * 64,
                inherited_parent_updates={"base": 700, "open": 700},
                retained_acquisition_counters={"teacher_queries": 27, "collection_macros": 54},
                source_pins={"synthetic/unit-fixture.json": "5" * 64})


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    torch.set_num_threads(1)
    contract = dict(encoder_preprocessing_manifest(
        SMOLVLM_MODEL, SMOLVLM_REVISION, 576, 16, "continuous", "one_transition", "upstream"),
        frozen=True, parameters=256000000)
    config = dict(student_encoder="smolvlm", vlm_model=SMOLVLM_MODEL,
                  vlm_revision=SMOLVLM_REVISION, vlm_state_encoding="continuous",
                  vlm_history_mode="one_transition", robot_action_contract="upstream",
                  vlm_spatial_side=16, teacher_api_key="MUST_NOT_EXPORT_CREDENTIAL",
                  pear_root="/home/private/no_export")
    x = torch.stack([torch.sin(torch.arange(contract["feature_dim"]) * .01 + i / 7)
                     for i in range(74)])
    features, recorded = x[:31], x[31:]
    parents, states = {}, {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        for name in ("base", "open"):
            model = Student(contract["feature_dim"], 7, "samples", hidden=8, components=4,
                            gripper_mode="categorical", feature_normalization="standardize",
                            covariance_mode="fixed", separate_gripper_body=(name == "base"),
                            fixed_action_std=[.25, .25, .25, .001, .001, .001])
            model.fit_input_normalizer(features)
            calibration = dict(model.input_normalizer.calibration_metadata,
                               production_calibration_eligible=False, semantic_gain=.05,
                               training_trial_ids=[0], source="/home/private/raw")
            model.input_normalizer.calibration_metadata = calibration
            parents[name] = model.eval()
            states[name] = dict(model_spec=model.spec, model=copy.deepcopy(model.state_dict()),
                                encoder_manifest=contract, input_calibration=calibration,
                                config=config, optimizer={"PRIVATE_OPTIMIZER": True})
    original = package.policy_class()(parents["base"], parents["open"])
    text = json.dumps(descriptor(), indent=2) + "\n"
    source = dict(frozen_loader_verified=True,
                  descriptor_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  shared_data_sha256="3" * 64, recorded_features_integrity_sha256="4" * 64)
    directory = tmp_path_factory.mktemp("conditional")
    out = directory / "candidate"
    with pytest.MonkeyPatch.context() as mp:
        def forbidden(*args, **kwargs):
            pytest.fail("Portable packaging must never initialize an encoder/optimizer")
        mp.setattr(FrozenVLMEncoder, "__init__", forbidden)
        mp.setattr(torch.optim.Adam, "__init__", forbidden)
        package._write_candidate(original, text, states, features, recorded, source, out)
    receipt = dict(training_features_file_sha256="3" * 64, training_trial_ids=[0, 1, 3],
                   split_contract=dict(train=list(range(10)), validation=list(range(10, 30)),
                                       test=list(range(30, 50))),
                   demonstration_states=8, correction_states=23, unique_training_states=31,
                   training_data_verified_by_frozen_loader=True,
                   validation_or_test_features_used=False)
    sidecar = directory / "support"
    package._write_support_sidecar(features, receipt, out, sidecar)
    return dict(original=original, states=states, features=features, recorded=recorded,
                text=text, source=source, candidate=out, support=sidecar, receipt=receipt)


def test_portable_pair_relocation_distribution_and_exact_actions(fixture, tmp_path, monkeypatch):
    directory = tmp_path / "different-owner"
    shutil.copytree(fixture["candidate"], directory)
    before = {name: value.clone() for name, value in fixture["original"].state_dict().items()}
    monkeypatch.setattr(FrozenVLMEncoder, "__init__", lambda *a, **k: pytest.fail("No encoder"))
    monkeypatch.setattr(torch.optim.Adam, "__init__", lambda *a, **k: pytest.fail("No optimizer"))
    restored, metadata = package.load_candidate(directory)
    tensor = package.ConditionalOpenInference(restored.base, restored.open_parent)
    exported = torch.export.load(directory / "student.pt2").module()
    for key in ("features", "recorded"):
        assert package._parity(fixture["original"], restored, tensor, fixture[key], exported) == 0
    assert metadata["new_optimizer_updates"] == 0
    assert metadata["unique_training_states"] == 31
    assert metadata["inherited_parent_updates"] == {"base": 700, "open": 700}
    assert not metadata["deployment_qualified"] and not metadata["handoff_qualified"]
    assert all(torch.equal(before[k], v) for k, v in fixture["original"].state_dict().items())
    assert all(not p.requires_grad for p in restored.parameters())
    for name in ("head.pt", "student.pt2"):
        package.legacy.scan_artifact(directory / name)
    assert "PRIVATE" not in (directory / "metadata.json").read_text()
    assert "source" not in metadata["input_calibration"]


def rebind(directory):
    package.bind(directory, package.KIND, package.HEAD_FILES)


@pytest.mark.parametrize("change", ["parent", "tensor", "calibration", "runtime", "qualification",
                                    "parity", "source", "spec", "extra", "missing", "descriptor"])
def test_rehashed_tampering_rejected(fixture, tmp_path, change):
    out = tmp_path / "candidate"
    shutil.copytree(fixture["candidate"], out)
    payload = torch.load(out / "head.pt", weights_only=True)
    metadata = json.loads((out / "metadata.json").read_text())
    if change == "parent":
        payload["parents"]["open"]["checkpoint_sha256"] = "9" * 64
    elif change == "tensor":
        payload["parents"]["base"]["model"]["head.bias"][0] += 1
    elif change == "calibration":
        payload["parents"]["open"]["model"]["input_normalizer.scale"][0] += 1
        payload["parents"]["open"]["model_tensor_sha256"] = package.tensor_identity(
            payload["parents"]["open"]["model"])
    elif change == "runtime":
        payload["runtime_sources"]["scripts/conditional_open_policy.py"] = "9" * 64
        metadata["runtime_sources"] = payload["runtime_sources"]
    elif change == "qualification":
        metadata["handoff_qualified"] = True
    elif change == "parity":
        del metadata["parity"]
    elif change == "source":
        metadata["source"]["descriptor_sha256"] = "9" * 64
    elif change == "spec":
        metadata["parent_model_specs"]["base"]["hidden"] = 9
    elif change == "descriptor":
        d = json.loads(payload["descriptor_json"])
        d["new_optimizer_updates"] = 1400
        payload["descriptor_json"] = json.dumps(d)
    elif change == "extra":
        (out / "private.txt").write_text("unlisted")
    elif change == "missing":
        payload["optimizer"] = {}
    torch.save(payload, out / "head.pt")
    package.legacy.write_json(out / "metadata.json", metadata)
    rebind(out)
    with pytest.raises((ValueError, RuntimeError)):
        package.load_candidate(out)


def test_policy_exact_source_guard(monkeypatch):
    monkeypatch.setattr(package, "POLICY_SHA", "f" * 64)
    with pytest.raises(ValueError, match="source changed"):
        package.policy_class()


@pytest.mark.parametrize("key,value", [("new_optimizer_updates", True),
                                      ("shared_unique_training_states", 62),
                                      ("loader_sha256", "9" * 64),
                                      ("deterministic_rule", "global joint argmax"),
                                      ("inherited_parent_updates", {"base": 1400, "open": 0})])
def test_descriptor_accounting_and_measured_semantics_are_explicit(key, value):
    d = descriptor()
    d[key] = value
    with pytest.raises(ValueError):
        package.checked_descriptor(json.dumps(d))


def test_support_restores_without_refit_and_counts_states_once(fixture, monkeypatch):
    before = package.legacy.sha(fixture["candidate"] / "head.pt")
    monkeypatch.setattr(SupportMonitor, "fit", lambda *a, **k: pytest.fail("No refit on load"))
    risk = package.load_natural_risk_inputs(fixture["support"], fixture["candidate"])
    x = fixture["features"].numpy()
    np.testing.assert_array_equal(risk.support.low, x.min(0))
    np.testing.assert_array_equal(risk.support.high, x.max(0))
    assert risk.manifest["training"]["unique_training_states"] == 31
    assert not risk.manifest["qualification_evidence"]
    assert package.legacy.sha(fixture["candidate"] / "head.pt") == before


@pytest.mark.parametrize("change", ["candidate", "bounds", "source", "count", "split", "contract"])
def test_support_rejects_rehashed_mismatches(fixture, tmp_path, change):
    out = tmp_path / "support"
    shutil.copytree(fixture["support"], out)
    metadata = json.loads((out / "metadata.json").read_text())
    if change == "candidate":
        metadata["candidate_descriptor_sha256"] = "f" * 64
    elif change == "bounds":
        with np.load(out / "support.npz") as archive:
            low, high = archive["low"], archive["high"]
        low[0] = np.nan
        np.savez(out / "support.npz", low=low, high=high)
        metadata["range_sha256"] = hashlib.sha256(low.tobytes() + high.tobytes()).hexdigest()
    elif change == "source":
        metadata["source_hashes"]["scripts/conditional_open_policy.py"] = "f" * 64
    elif change == "count":
        metadata["training"]["unique_training_states"] = 62
    elif change == "split":
        metadata["training"]["split_contract"]["validation"].append(3)
    elif change == "contract":
        metadata["empty_close_rule"]["gap_max_cm"] = .8
    package.legacy.write_json(out / "metadata.json", metadata)
    package.bind(out, package.SUPPORT_KIND, {"support.npz", "metadata.json"})
    with pytest.raises(ValueError):
        package.load_support_sidecar(out, fixture["candidate"])


def test_support_rejects_changed_or_heldout_features(fixture, tmp_path):
    x = fixture["features"].clone()
    x[0, 0] += 1
    with pytest.raises(ValueError, match="inputs differ"):
        package._write_support_sidecar(
            x, fixture["receipt"], fixture["candidate"], tmp_path / "bad")
    receipt = dict(fixture["receipt"], validation_or_test_features_used=True)
    with pytest.raises(ValueError, match="TRAIN"):
        package._write_support_sidecar(fixture["features"], receipt,
                                       fixture["candidate"], tmp_path / "bad2")


@pytest.mark.parametrize("command", [-1, 0, 1])
def test_export_uses_base_command_and_independent_open_mode_not_joint_argmax(fixture, command):
    base = copy.deepcopy(fixture["original"].base)
    other = copy.deepcopy(fixture["original"].open_parent)
    with torch.no_grad():
        for model in (base, other):
            model.head.weight.zero_()
            model.head.bias.zero_()
            model.head.bias[:4] = torch.tensor([.4, .3, .2, .1]).log()
            model.head.bias[4:28] = torch.arange(24) / 10
        base.gripper_head.weight.zero_()
        # Another component's joint OPEN mass exceeds the selected component's
        # CLOSE/HOLD mass. A generic12-component argmax would change the command.
        base.gripper_head.bias.copy_(torch.tensor([
            [.34, .33, .33], [.001, .001, .998], [.34, .33, .33], [.34, .33, .33]
        ]).log().flatten())
        base.gripper_head.bias[:3] = torch.tensor([.33, .33, .33]).log()
        base.gripper_head.bias[command + 1] = torch.tensor(.34).log()
        other.head.bias[52:64] = torch.tensor([
            [.495, .495, .01], [.495, .495, .01], [.495, .495, .01], [.005, .005, .99]
        ]).log().flatten()
    original = package.policy_class()(base, other)
    wrapper = package.ConditionalOpenInference(base, other)
    x = fixture["features"][:3]
    expected = original.deterministic_action_tensor(x)
    assert torch.equal(expected, wrapper(x))
    assert torch.equal(wrapper.selection_indices(x), torch.tensor([[0, 3]] * 3))
    assert expected[:, 6].tolist() == [command] * 3
    target = (other.distribution(x).arm_loc[:, 3] if command == 1
              else base.distribution(x).arm_loc[:, 0])
    assert torch.equal(expected[:, :6], target)
    if command != 1:
        joint_component = original.distribution(x).mixture_distribution.probs.argmax(-1)
        assert (joint_component >= 8).all()  # Global joint argmax would incorrectly OPEN.
