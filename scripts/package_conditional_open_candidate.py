"""Portable, zero-update conditional-OPEN policy; distinct from ordinary Student exports.

The writer is called only after the experimental two-parent frozen loader verifies
its descriptor and original data. Loading needs these public kernels and the
portable bundle, never private checkpoints, an encoder, or an optimizer.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from ssr_opd import policy as policy_module


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy = _module("_conditional_existing_exporter", Path(__file__).with_name(
    "package_pear_candidate.py"))

KIND = "pear-portable-conditional-open-v1"
SUPPORT_KIND = "pear-portable-conditional-open-support-v1"
POLICY_SHA = "d84bf18b8cac5999ccffba821efc69eadc0ebf3ebee5d4d07371f5beedc96abc"
DERIVATIVE_LOADER_SHA = "825715aa22d93333d68cdad0f6c0b8d1ebe2312175bad5992b3217642d82d755"
POLICY_PATH = Path(__file__).with_name("conditional_open_policy.py")
FORMULA = "p(a,g!=OPEN)=p_base(a,g); p(a,OPEN)=P_base(OPEN)*p_full700(a|OPEN)"
RULE = "separated base component/gripper; full700 OPEN-conditional mode only for predicted OPEN"
HEAD_FILES = {"head.pt", "student.pt2", "metadata.json"}
PAYLOAD_KEYS = {"kind", "descriptor_json", "parents", "encoder_contract",
                "input_calibration", "runtime_sources"}


def require(value, message):
    if not value:
        raise ValueError(message)


def policy_class():
    require(legacy.sha(POLICY_PATH) == POLICY_SHA, "Reviewed conditional policy source changed")
    return _module("_portable_conditional_open", POLICY_PATH).ConditionalOpenPolicy


def runtime_sources():
    return {
        **{f"src/ssr_opd/{name}.py": legacy.sha(
            Path(policy_module.__file__).with_name(name + ".py")) for name in legacy.HEAD_KERNELS},
        "scripts/conditional_open_policy.py": legacy.sha(POLICY_PATH),
        "scripts/package_conditional_open_candidate.py": legacy.sha(__file__),
    }


def tensor_identity(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.items()):
        require(isinstance(value, torch.Tensor) and value.dtype in (torch.float32, torch.bool)
                and torch.isfinite(value).all(), "Invalid parent tensor")
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)],
                                 separators=(",", ":")).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checked_descriptor(text):
    require(isinstance(text, str), "Exact original descriptor JSON is required")
    value = legacy.safe_metadata(json.loads(text))
    expected = dict(kind="pear-independent-conditional-open-v1", direct_parent_checkpoints=2,
                    shared_unique_training_states=31, K1_states=8, K2_states=23,
                    new_optimizer_updates=0, new_teacher_queries=0, new_native_actions=0,
                    new_labels=0, ordinary_continuation=False, optimizer_state_present=False,
                    deployment_qualified=False, qualification_evidence=False,
                    deterministic_rule=RULE, formula=FORMULA, policy_sha256=POLICY_SHA,
                    loader_sha256=DERIVATIVE_LOADER_SHA)
    require(all(type(value.get(k)) is type(v) and value[k] == v for k, v in expected.items()),
            "Conditional descriptor changes the measured composition or accounting")
    for key in ("base_checkpoint_sha256", "open_checkpoint_sha256", "shared_data_sha256",
                "features43_integrity_sha256", "loader_sha256"):
        legacy.checked_sha(value.get(key))
    require(value["base_checkpoint_sha256"] != value["open_checkpoint_sha256"],
            "Distinct direct parents required")
    require(value.get("inherited_parent_updates") == {"base": 700, "open": 700},
            "Parent versions must remain separate, never summed")
    require(value.get("retained_acquisition_counters") == {
        "teacher_queries": 27, "collection_macros": 54}, "Acquisition counters changed")
    require(isinstance(value.get("source_pins"), dict) and value["source_pins"],
            "Frozen ancestor source pins are required")
    for name, digest in value["source_pins"].items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts,
                "Invalid ancestor source name")
        legacy.checked_sha(digest)
    return value, hashlib.sha256(text.encode()).hexdigest()


def validate_parents(parents, descriptor, contract, calibration):
    require(set(parents) == {"base", "open"}, "Two explicitly named parents required")
    require(contract.get("action_contract") == "upstream"
            and contract.get("history_mode") == "one_transition"
            and isinstance(contract.get("feature_schema"), str), "Shared encoder contract missing")
    require(calibration.get("production_calibration_eligible") is False,
            "Export cannot grant production calibration")
    for name, parent in parents.items():
        require(set(parent) == {"checkpoint_sha256", "model_spec", "model",
                                "model_tensor_sha256"}, "Unexpected parent payload")
        require(parent["checkpoint_sha256"] == descriptor[name + "_checkpoint_sha256"],
                "Parent checkpoint identity differs from descriptor")
        spec = parent["model_spec"]
        require(spec.get("feature_dim") == contract["feature_dim"]
                and spec.get("action_dim") == 7 and spec.get("components") == 4
                and spec.get("kind") == "samples" and spec.get("gripper_mode") == "categorical"
                and spec.get("covariance_mode") == "fixed"
                and spec.get("feature_normalization") == "standardize"
                and spec.get("separate_gripper_body", False) is (name == "base"),
                "Parent architecture or feature contract changed")
        require(tensor_identity(parent["model"]) == parent["model_tensor_sha256"],
                "Parent tensor identity changed")
    base, other = parents["base"]["model"], parents["open"]["model"]
    names = {n for n in base if n.startswith("input_normalizer.")} | {"fixed_action_std"}
    require(all(n in other and torch.equal(base[n], other[n]) for n in names),
            "Parent normalizer or covariance differs")


class ConditionalOpenInference(nn.Module):
    """Tensor-only export of the exact reviewed deterministic selection rule."""

    def __init__(self, base, open_parent):
        super().__init__()
        self.base, self.open_parent = base, open_parent

    @staticmethod
    def parts(parent, features):
        k = parent.components
        logits, loc, _, grip = torch.split(parent(features), [k, k * 6, k * 6, k * 3], -1)
        # Match Categorical(logits=...) subtraction exactly; log_softmax is not
        # substituted because even a tiny roundoff change can affect a mode tie.
        logits = logits - logits.logsumexp(-1, keepdim=True)
        grip = grip.reshape(-1, k, 3)
        grip = grip - grip.logsumexp(-1, keepdim=True)
        return logits, loc.reshape(-1, k, 6), grip

    def selection_indices(self, features):
        base, _, _ = self.parts(self.base, features)
        weights, _, grip = self.parts(self.open_parent, features)
        return torch.stack((base.argmax(-1), (weights + grip[..., 2]).argmax(-1)), -1)

    def forward(self, features):
        original = self.base.deterministic_action_tensor(features)
        weights, means, grip = self.parts(self.open_parent, features)
        selected = (weights + grip[..., 2]).argmax(-1)
        arm = means.gather(-2, selected[:, None, None].expand(-1, 1, 6)).squeeze(-2)
        return torch.cat((torch.where((original[:, 6] > 0)[:, None], arm, original[:, :6]),
                          original[:, 6:]), -1)


def verify_inventory(directory, kind, files):
    directory = Path(directory)
    require(not directory.is_symlink(), "Symlink bundle rejected")
    binding = json.loads((directory / "integrity.json").read_text())
    require(set(binding) == {"kind", "files"} and binding["kind"] == kind
            and set(binding["files"]) == files
            and {p.name for p in directory.iterdir()} == files | {"integrity.json"},
            "Unexpected portable bundle inventory")
    for name, digest in binding["files"].items():
        require(not (directory / name).is_symlink()
                and legacy.sha(directory / name) == legacy.checked_sha(digest),
                "Portable artifact checksum mismatch")
    return binding


def bind(directory, kind, files):
    legacy.write_json(Path(directory) / "integrity.json", dict(kind=kind, files={
        name: legacy.sha(Path(directory) / name) for name in sorted(files)}))


def load_candidate(directory):
    """Restore both frozen heads and reviewed policy without encoder or optimizer."""
    directory = Path(directory)
    verify_inventory(directory, KIND, HEAD_FILES)
    payload = torch.load(directory / "head.pt", weights_only=True, map_location="cpu")
    require(set(payload) == PAYLOAD_KEYS and payload["kind"] == KIND,
            "Unexpected conditional head payload")
    metadata = legacy.safe_metadata(json.loads((directory / "metadata.json").read_text()))
    descriptor, identity = checked_descriptor(payload["descriptor_json"])
    contract, calibration = payload["encoder_contract"], payload["input_calibration"]
    sources = runtime_sources()
    require(payload["runtime_sources"] == sources == metadata["runtime_sources"],
            "Installed conditional runtime differs from the bundle")
    expected = dict(kind=KIND, candidate_descriptor_sha256=identity,
                    direct_parent_checkpoints={n: descriptor[n + "_checkpoint_sha256"]
                                               for n in ("base", "open")},
                    descriptor=descriptor, external_encoder=contract,
                    input_calibration=calibration, new_optimizer_updates=0,
                    unique_training_states=31, deployment_qualified=False, handoff_qualified=False,
                    optimizer_state_included=False, encoder_weights_included=False,
                    scheduler_included=False, inherited_parent_updates={"base": 700, "open": 700},
                    dtype="float32", device="cpu",
                    deterministic_rule=RULE, distribution_formula=FORMULA)
    require(all(type(metadata.get(k)) is type(v) and metadata[k] == v
                for k, v in expected.items()), "Conditional identity, contract or scope differs")
    legacy.safe_metadata({key: value for key, value in payload.items() if key != "parents"})
    for item in payload["parents"].values():
        legacy.safe_metadata({key: value for key, value in item.items() if key != "model"})
    validate_parents(payload["parents"], descriptor, contract, calibration)
    require(metadata.get("parent_model_specs") == {
        name: item["model_spec"] for name, item in payload["parents"].items()},
        "Parent model specifications differ")
    source = metadata.get("source", {})
    require(source.get("frozen_loader_verified") is True
            and source.get("descriptor_sha256") == identity
            and source.get("shared_data_sha256") == descriptor["shared_data_sha256"]
            and source.get("recorded_features_integrity_sha256")
            == descriptor["features43_integrity_sha256"], "Original verification receipt differs")
    parity = metadata.get("parity", {})
    expected_parity = dict(unique_training_observations=31, recorded_observations=43,
                          batch_sizes=[1, 3, 31, 43], actions_bitwise=True, branches_exact=True,
                          distribution_bitwise=True, maximum_normalized_arm_error=0.,
                          parents_unchanged=True, parity_is_not_qualification=True)
    require(set(parity) == set(expected_parity) | {
        "features_sha256", "recorded_features_sha256"} and all(
            type(parity.get(k)) is type(v) and parity[k] == v
            for k, v in expected_parity.items()), "Complete exact parity receipt required")
    for name in ("features_sha256", "recorded_features_sha256"):
        legacy.checked_sha(parity[name])
    result = _restore(payload, calibration)
    require(metadata.get("parameter_count") == sum(p.numel() for p in result.parameters()),
            "Parent parameter accounting changed")
    verify_inventory(directory, KIND, HEAD_FILES)
    return result, metadata


def _restore(payload, calibration):
    parents = {}
    for name, item in payload["parents"].items():
        model = policy_module.Student(**item["model_spec"]).cpu()
        model.load_state_dict(item["model"], strict=True)
        model.input_normalizer.calibration_metadata = copy.deepcopy(calibration)
        parents[name] = model.eval()
    return policy_class()(parents["base"], parents["open"]).eval()


def _parity(original, restored, tensor_model, features, exported=None):
    maximum = 0.
    with torch.inference_mode():
        for batch in [*[row[None] for row in features], features[:3], features]:
            expected = original.deterministic_action_tensor(batch)
            branches = original.selection_indices(batch)
            require(torch.equal(branches, restored.selection_indices(batch))
                    and torch.equal(branches, tensor_model.selection_indices(batch)),
                    "Conditional component selection changed")
            outputs = [restored.deterministic_action_tensor(batch), tensor_model(batch)]
            if exported is not None:
                outputs.append(exported(batch))
            for actual in outputs:
                require(torch.equal(expected, actual), "Conditional deterministic action changed")
                maximum = max(maximum, float((expected[:, :6] - actual[:, :6]).abs().max()))
            before, after = original.distribution(batch), restored.distribution(batch)
            for name in ("arm_loc", "arm_scale", "mean", "variance"):
                require(torch.equal(getattr(before, name), getattr(after, name)),
                        "Conditional distribution changed: " + name)
            for name in ("mixture_distribution", "gripper_distribution"):
                require(torch.equal(getattr(before, name).logits, getattr(after, name).logits),
                        "Conditional distribution mass changed")
            require(torch.equal(before.log_prob(expected), after.log_prob(expected)),
                    "Conditional joint log probability changed")
    return maximum


def _write_candidate(original, descriptor_json, parent_states, features, recorded_features,
                     source, output):
    """Internal writer after the exact frozen two-parent validator has passed."""
    descriptor, identity = checked_descriptor(descriptor_json)
    require(set(parent_states) == {"base", "open"}, "Verified parent states are required")
    from ssr_opd.export import external_encoder_metadata

    contracts = {name: external_encoder_metadata(state) for name, state in parent_states.items()}
    require(contracts["base"] == contracts["open"] and contracts["base"] is not None,
            "Parents must use the identical external encoder")
    require(parent_states["base"]["input_calibration"]
            == parent_states["open"]["input_calibration"], "Parent calibration contracts differ")
    calibration = legacy.safe_metadata({key: copy.deepcopy(value)
        for key, value in parent_states["base"]["input_calibration"].items()
        if key in legacy.CALIBRATION_KEYS})
    contract = legacy.safe_metadata(contracts["base"])
    for x, count in ((features, 31), (recorded_features, 43)):
        require(x.dtype == torch.float32 and x.shape == (count, contract["feature_dim"])
                and torch.isfinite(x).all(), "Exact31 TRAIN and43 recorded inputs required")
    source = legacy.safe_metadata(source)
    require(source.get("frozen_loader_verified") is True
            and source.get("descriptor_sha256") == identity
            and source.get("shared_data_sha256") == descriptor["shared_data_sha256"]
            and source.get("recorded_features_integrity_sha256")
            == descriptor["features43_integrity_sha256"], "Missing exact frozen-loader provenance")
    parents = {}
    for name, parent in (("base", original.base), ("open", original.open_parent)):
        state = parent_states[name]
        require(state["model_spec"] == parent.spec, "Parent architecture differs from saved state")
        saved = {n: v.detach().cpu().clone() for n, v in parent.state_dict().items()}
        require(set(saved) == set(state["model"])
                and all(torch.equal(v, state["model"][n]) for n, v in saved.items()),
                "Parent weights differ from the verified checkpoint")
        parents[name] = dict(checkpoint_sha256=descriptor[name + "_checkpoint_sha256"],
                             model_spec=copy.deepcopy(parent.spec), model=saved,
                             model_tensor_sha256=tensor_identity(saved))
    validate_parents(parents, descriptor, contract, calibration)
    output = Path(output)
    output.mkdir(exist_ok=False)
    payload = dict(kind=KIND, descriptor_json=descriptor_json, parents=parents,
                   encoder_contract=contract, input_calibration=calibration,
                   runtime_sources=runtime_sources())
    torch.save(payload, output / "head.pt")
    tensor_model = ConditionalOpenInference(original.base, original.open_parent).eval()
    with torch.no_grad():
        program = torch.export.export(tensor_model, (features[:2],), dynamic_shapes={
            "features": {0: torch.export.Dim("batch", min=1, max=256)}})
    legacy.strip_export_debug(program)
    torch.export.save(program, output / "student.pt2")
    for name in ("head.pt", "student.pt2"):
        legacy.scan_artifact(output / name)
    metadata = legacy.safe_metadata(dict(
        kind=KIND, status="unqualified_conditional_integration_reference",
        candidate_descriptor_sha256=identity, descriptor=descriptor,
        direct_parent_checkpoints={n: descriptor[n + "_checkpoint_sha256"] for n in parents},
        external_encoder=contract, input_calibration=calibration, runtime_sources=runtime_sources(),
        source=source, new_optimizer_updates=0, unique_training_states=31,
        inherited_parent_updates={"base": 700, "open": 700},
        deployment_qualified=False, handoff_qualified=False, optimizer_state_included=False,
        encoder_weights_included=False, scheduler_included=False,
        deterministic_rule=RULE, distribution_formula=FORMULA,
        parameter_count=sum(p.numel() for p in original.parameters()),
        parent_model_specs={n: parents[n]["model_spec"] for n in parents},
        input="raw shared external encoder features; fixed normalization included in both heads",
        output="unclipped normalized XYZ/RPY and exact categorical gripper -1/0/+1",
        raw_load="load_candidate returns the reviewed frozen two-parent conditional policy",
        inference_load="torch.export.load(student.pt2).module() returns deterministic actions",
        torch_version=str(torch.__version__), dtype="float32", device="cpu"))
    legacy.write_json(output / "metadata.json", metadata)
    bind(output, KIND, HEAD_FILES)
    restored = _restore(torch.load(output / "head.pt", weights_only=True), calibration)
    exported = torch.export.load(output / "student.pt2").module()
    train_error = _parity(original, restored, tensor_model, features, exported)
    recorded_error = _parity(original, restored, tensor_model, recorded_features, exported)
    require(all(tensor_identity(model.state_dict()) == parents[name]["model_tensor_sha256"]
                for name, model in (("base", original.base), ("open", original.open_parent))),
            "Packaging changed parent weights")
    metadata["parity"] = dict(
        unique_training_observations=31, recorded_observations=43,
        features_sha256=hashlib.sha256(features.cpu().contiguous().numpy().tobytes()).hexdigest(),
        recorded_features_sha256=hashlib.sha256(
            recorded_features.cpu().contiguous().numpy().tobytes()).hexdigest(),
        batch_sizes=[1, 3, 31, 43], actions_bitwise=True, branches_exact=True,
        distribution_bitwise=True, maximum_normalized_arm_error=max(train_error, recorded_error),
        parents_unchanged=True, parity_is_not_qualification=True)
    legacy.write_json(output / "metadata.json", metadata)
    bind(output, KIND, HEAD_FILES)
    load_candidate(output)
    return metadata


def support_sources():
    return {**legacy.support_source_hashes(), **runtime_sources()}


def _training_receipt(receipt, candidate):
    expected = dict(training_features_file_sha256=candidate["descriptor"]["shared_data_sha256"],
                    demonstration_states=8, correction_states=23, unique_training_states=31,
                    training_data_verified_by_frozen_loader=True,
                    validation_or_test_features_used=False)
    require(set(receipt) == set(expected) | {"training_trial_ids", "split_contract"}
            and all(type(receipt.get(k)) is type(v) and receipt[k] == v
                    for k, v in expected.items()),
            "Support must count the same 31 TRAIN states once")
    trials = receipt["training_trial_ids"]
    require(trials == [0, 1, 3] and legacy._valid_support_splits(receipt["split_contract"], trials),
            "Verified TRAIN-only support split differs")


def _support_expected(candidate_directory, candidate):
    return dict(kind=SUPPORT_KIND, version=legacy.RISK_VERSION,
                candidate_integrity_sha256=legacy.sha(Path(candidate_directory) / "integrity.json"),
                candidate_descriptor_sha256=candidate["candidate_descriptor_sha256"],
                direct_parent_checkpoints=candidate["direct_parent_checkpoints"],
                feature_dim=candidate["external_encoder"]["feature_dim"],
                external_encoder=candidate["external_encoder"],
                support_rule=legacy.SUPPORT_RULE, empty_close_rule=legacy.EMPTY_CLOSE_RULE,
                source_hashes=support_sources(), calibration_refitted=False,
                threshold_fitted=False, deployment_qualified=False, handoff_qualified=False,
                qualification_evidence=False)


def load_support_sidecar(directory, candidate_directory):
    """Restore low/high ranges only, after exact candidate and source validation."""
    directory, candidate_directory = Path(directory), Path(candidate_directory)
    binding = verify_inventory(directory, SUPPORT_KIND, {"support.npz", "metadata.json"})
    _, candidate = load_candidate(candidate_directory)
    expected = _support_expected(candidate_directory, candidate)
    metadata = legacy.safe_metadata(json.loads((directory / "metadata.json").read_text()))
    require(set(metadata) == set(expected) | {"training", "range_sha256", "parity"}
            and all(type(metadata.get(k)) is type(v) and metadata[k] == v
                    for k, v in expected.items()), "Support identity, source or contract differs")
    _training_receipt(metadata["training"], candidate)
    require(metadata["parity"] == dict(features_sha256=candidate["parity"]["features_sha256"],
                                      observations=31, exact_saved_feature_decisions=True,
                                      exact_bounds=True), "Support saved-feature proof differs")
    with np.load(directory / "support.npz", allow_pickle=False) as archive:
        require(set(archive.files) == {"low", "high"} and len(archive.files) == 2,
                "Only low/high support bounds are portable")
        low, high = archive["low"].copy(), archive["high"].copy()
    require(all(x.dtype == np.float32 and x.shape == (expected["feature_dim"],)
                and np.isfinite(x).all() for x in (low, high)) and not np.any(low > high)
            and hashlib.sha256(low.tobytes() + high.tobytes()).hexdigest()
            == legacy.checked_sha(metadata["range_sha256"]), "Invalid or changed support bounds")
    require(verify_inventory(directory, SUPPORT_KIND, {"support.npz", "metadata.json"}) == binding
            and legacy.sha(candidate_directory / "integrity.json")
            == expected["candidate_integrity_sha256"], "Bundle changed while loading support")
    return low, high, metadata


def load_natural_risk_inputs(directory, candidate_directory):
    """Restore the existing risk adapter without fit, threshold changes or admission."""
    from ssr_opd.trainer import SupportMonitor

    low, high, metadata = load_support_sidecar(directory, candidate_directory)
    handoff = _module("_conditional_existing_handoff", Path(__file__).with_name(
        "bootstrap_pear_handoff.py"))
    require(metadata["version"] == handoff.NATURAL_RISK_VERSION
            and metadata["empty_close_rule"]["gap_max_cm"] == handoff.EMPTY_CLOSE_GAP_CM,
            "Installed natural-risk semantics differ")
    result = handoff.NaturalRiskInputs.__new__(handoff.NaturalRiskInputs)
    result.support = SupportMonitor()
    result.support.low, result.support.high = low.copy(), high.copy()
    result.manifest = metadata
    return result


def _write_support_sidecar(features, receipt, candidate_directory, output):
    """Write ranges from the same unique31 TRAIN inputs after frozen verification."""
    from ssr_opd.trainer import SupportMonitor

    _, candidate = load_candidate(candidate_directory)
    receipt = legacy.safe_metadata(receipt)
    _training_receipt(receipt, candidate)
    dimension = candidate["external_encoder"]["feature_dim"]
    require(features.dtype == torch.float32 and features.shape == (31, dimension)
            and torch.isfinite(features).all(), "Support requires unchanged31 finite TRAIN inputs")
    values = features.detach().cpu().contiguous().numpy()
    require(hashlib.sha256(values.tobytes()).hexdigest() == candidate["parity"]["features_sha256"],
            "Support inputs differ from verified candidate inputs")
    monitor = SupportMonitor()
    monitor.fit(SimpleNamespace(items=[SimpleNamespace(features=row) for row in values]))
    metadata = legacy.safe_metadata(dict(
        **_support_expected(candidate_directory, candidate), training=receipt,
        range_sha256=hashlib.sha256(monitor.low.tobytes() + monitor.high.tobytes()).hexdigest(),
        parity=dict(features_sha256=candidate["parity"]["features_sha256"], observations=31,
                    exact_saved_feature_decisions=True, exact_bounds=True)))
    output = Path(output)
    output.mkdir(exist_ok=False)
    np.savez(output / "support.npz", low=monitor.low, high=monitor.high)
    legacy.write_json(output / "metadata.json", metadata)
    bind(output, SUPPORT_KIND, {"support.npz", "metadata.json"})
    restored = load_natural_risk_inputs(output, candidate_directory)
    require(np.array_equal(restored.support.low, monitor.low)
            and np.array_equal(restored.support.high, monitor.high)
            and all(restored.support.unfamiliar(row) == monitor.unfamiliar(row) for row in values),
            "Support serialization changed ranges or decisions")
    return metadata
