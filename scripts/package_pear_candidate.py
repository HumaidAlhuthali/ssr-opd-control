"""Package a verified PEAR action-head candidate, never promote or train it.

The CLI validates under the checkpoint's own frozen source in an isolated CPU
process. The portable bundle requires the public ssr_opd runtime and separately
obtained pinned SmolVLM encoder; private training ancestry is not needed to load
it. No encoder weights, observations, teacher configuration or optimizer state
are included. A verified validation batch is evidence, not deployment approval.
Optional --support-sidecar-output writes a separate sibling range-only bundle.
NaturalRiskInputs.from_sidecar restores it against the exact candidate without
fitting; support statistics never grant admission or handoff qualification.
Recipients need the delivery's pinned packaging/handoff runtime commit, whose
script hashes the sidecar verifies. The older training-source commit in the
head metadata can predate these portable APIs and is not that runtime pin.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

KIND = "portable-pear-action-head-candidate-v1"
SUPPORT_KIND = "portable-pear-natural-risk-support-v1"
RISK_VERSION = "pear-support-confirmed-empty-close-v1"
SUPPORT_RULE = dict(range="per-dimension min/max of unique raw TRAIN features",
                    minimum_span=0.1, margin_multiplier=0.2,
                    outside_fraction_threshold=0.05, comparison="strictly_greater")
EMPTY_CLOSE_RULE = dict(previous_confirmed_raw_width="negative", native_command=-1,
                        gap_min_cm=0.0, gap_max_cm=0.5,
                        history="exact confirmed previous transition and execution history",
                        persistent_latch=False)
HEAD_KERNELS = ("policy", "feature_normalization", "hybrid_distribution")
CALIBRATION_KEYS = frozenset((
    "kind", "observations", "unique_observations", "min_scale", "rules", "feature_schema",
    "semantic_dim", "spatial_side", "history_mode", "observation_feature_dim",
    "calibration_frames", "unique_frames", "shared_observation_transform", "action_contract",
    "training_trial_ids", "unique_training_trials", "production_calibration_eligible",
    "semantic_gain", "semantic_gain_transform", "proprio_gain", "proprio_gain_transform",
))
PAYLOAD_KEYS = {"kind", "model_spec", "model", "input_calibration", "encoder_contract",
                "source_hashes", "evaluation_hashes"}
PRIVATE_TEXT = re.compile(r"(?:/Users/|/home/|/tmp/|/private/|https?://|"
                          r"\b(?:sk-|hf_)[A-Za-z0-9]{12,}|\b(?:\d{1,3}\.){3}\d{1,3}\b)")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def checked_sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("An explicit SHA256 pin is required")
    return value


def snapshot_commit(snapshot):
    """Accept the two existing pinned manifest schemas without rewriting either."""
    values = [snapshot[key] for key in ("source_base_commit", "commit") if key in snapshot]
    if (not values or any(not isinstance(value, str)
                          or not re.fullmatch(r"[0-9a-f]{40}", value) for value in values)
            or len(set(values)) != 1):
        raise ValueError("Frozen snapshot requires one unambiguous full commit SHA")
    return values[0]


def safe_metadata(value):
    """Reject unexpected free-form private strings; never silently redact a contract."""
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, str) and not PRIVATE_TEXT.search(value):
        return value
    if isinstance(value, list):
        return [safe_metadata(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {safe_metadata(key): safe_metadata(item) for key, item in value.items()}
    raise ValueError("Nonportable or private candidate metadata")


def verified_snapshot(root, expected):
    root = Path(root).resolve()
    if sha(root / "snapshot-manifest.json") != checked_sha(expected):
        raise ValueError("Frozen source snapshot differs from its explicit pin")
    snapshot = json.loads((root / "snapshot-manifest.json").read_text())
    for name, digest in snapshot["files"].items():
        path = root / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink()
                or not path.resolve().is_relative_to(root) or sha(path) != checked_sha(digest)):
            raise ValueError("Frozen source checksum/path mismatch")
    return snapshot


def import_script(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def checkpoint_path(run, kind, checkpoint):
    if kind == "bootstrap" and checkpoint == "final":
        return Path(run) / "checkpoint.pt"
    if kind == "opd" and (checkpoint in ("initial", "interrupted", "replay-000")
                          or re.fullmatch(r"batch-\d+", checkpoint)):
        return Path(run) / checkpoint / "checkpoint.pt"
    raise ValueError("Choose a final bootstrap or an explicitly named OPD checkpoint")


def frozen_load(args):
    """Called only in the isolated worker, before any ssr_opd module is imported."""
    import torch

    root, run = args.code_root.resolve(), args.run.resolve()
    snapshot = verified_snapshot(root, args.source_sha256)
    path = checkpoint_path(run, args.kind, args.checkpoint)
    if sha(path) != checked_sha(args.checkpoint_sha256):
        raise ValueError("Checkpoint differs from its explicit SHA256 pin")
    sys.path.insert(0, str(root / "src"))
    name = "bootstrap_pear_student.py" if args.kind == "bootstrap" else "bootstrap_pear_opd.py"
    if "scripts/" + name not in snapshot["files"]:
        raise ValueError("Loader is not part of the verified source snapshot")
    module = import_script(root / "scripts" / name, "_candidate_frozen_loader")
    if args.kind == "bootstrap":
        student, config, state, digest = module.load_run(run)
        data = torch.load(run / "training-data.pt", map_location="cpu", weights_only=True)
        features = data["features"]
        data_path = run / "training-data.pt"
    else:
        student, config, state, digest = module.load_batch(
            run, args.checkpoint, module.Deadline(180))
        data_path = run / args.checkpoint / "data.pt"
        data = torch.load(data_path, map_location="cpu", weights_only=True)
        features = torch.cat((data["demonstrations"]["features"], *[
            row["features"].reshape(1, -1) for row in data["corrections"]]), dim=0)
    if digest != args.checkpoint_sha256 or sha(path) != digest:
        raise ValueError("Frozen loader/checkpoint identity mismatch")
    if (config.student_encoder != "smolvlm" or config.robot_action_contract != "upstream"
            or state.get("qualification_evidence") is not False
            or state["input_calibration"].get("production_calibration_eligible") is not False):
        raise ValueError("This exporter only accepts the unqualified PEAR vision lineage")
    verified_snapshot(root, args.source_sha256)
    return student, state, features, snapshot, data_path


def verify_validation(args, path):
    """Use the actual checkpoint-bound native-log consumer, under its pinned source."""
    if not args.validation:
        return {"verified": False}
    command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--validation-worker",
               "--validation", str(args.validation.resolve()),
               "--code-root", str(args.validation_code_root.resolve()),
               "--source-sha256", args.validation_source_sha256,
               "--checkpoint-file", str(path), "--checkpoint-sha256", args.checkpoint_sha256]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    return safe_metadata(json.loads(result.stdout))


def validation_worker(args):
    import torch

    root = args.code_root.resolve()
    snapshot = verified_snapshot(root, args.source_sha256)
    if sha(args.checkpoint_file) != checked_sha(args.checkpoint_sha256):
        raise ValueError("Validation checkpoint pin mismatch")
    sys.path.insert(0, str(root / "src"))
    name = "scripts/bootstrap_pear_handoff.py"
    if name not in snapshot["files"]:
        raise ValueError("Validation consumer must be part of its frozen snapshot")
    helper = import_script(root / name, "_candidate_validation")
    state = torch.load(args.checkpoint_file, weights_only=True, map_location="cpu")
    from ssr_opd.config import Config

    results, proof = helper.validation_results(
        args.validation, args.checkpoint_sha256, Config(**state["config"]))
    manifest = proof["manifest"]
    if manifest.get("error") is not None or manifest.get("cleanup_error") is not None:
        raise ValueError("Validation reports an error or cleanup failure")
    sources = manifest["source_sha256"]
    if any(snapshot["files"].get(name) != value for name, value in sources.items()):
        raise ValueError("Validation sources differ from the pinned evaluation snapshot")
    verified_snapshot(root, args.source_sha256)
    if sha(args.checkpoint_file) != args.checkpoint_sha256:
        raise ValueError("Checkpoint changed while validating evaluation evidence")
    return dict(verified=True, checkpoint_sha256=args.checkpoint_sha256,
                integrity_sha256=proof["integrity_sha256"],
                manifest_sha256=sha(args.validation / "manifest.json"),
                source_snapshot_sha256=args.source_sha256,
                consumer_sha256=snapshot["files"][name],
                episodes=sum(len(row.episode_ids) for row in results),
                successes=sum(row.successes for row in results),
                batches=len(results), split="validation", teacher_queries=0,
                optimizer_updates=0, deployment_qualified=False)


def strip_export_debug(program):
    # torch.export serializes these fields, including absolute Python stack paths.
    for module in program.graph_module.modules():
        if hasattr(module, "graph"):
            for node in module.graph.nodes:
                for key in ("stack_trace", "nn_module_stack", "source_fn_stack", "torch_fn",
                            "custom", "from_node"):
                    node.meta.pop(key, None)
        if hasattr(module, "meta"):
            module.meta.clear()


def scan_artifact(path):
    """Inspect decompressed serialization members, not just the outer ZIP bytes."""
    def scan(data):
        if PRIVATE_TEXT.search(data.decode("utf-8", errors="ignore")):
            raise ValueError("Private metadata remains in the serialized candidate")

    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            data = archive.read(name)
            if zipfile.is_zipfile(io.BytesIO(data)):
                with zipfile.ZipFile(io.BytesIO(data)) as nested:
                    for inner in nested.namelist():
                        scan(nested.read(inner))
            else:
                scan(data)


def load_candidate(directory):
    """Portable trainable Student; requires matching public runtime kernels only."""
    import torch

    from ssr_opd import policy

    directory = Path(directory)
    binding = json.loads((directory / "integrity.json").read_text())
    if (binding.get("kind") != KIND or set(binding["files"]) != {
            "head.pt", "student.pt2", "metadata.json"}
            or {p.name for p in directory.iterdir()} != set(binding["files"]) | {"integrity.json"}):
        raise ValueError("Unexpected portable candidate inventory")
    for name, digest in binding["files"].items():
        if (directory / name).is_symlink() or sha(directory / name) != digest:
            raise ValueError("Candidate artifact checksum mismatch")
    payload = torch.load(directory / "head.pt", weights_only=True, map_location="cpu")
    if set(payload) != PAYLOAD_KEYS or payload["kind"] != KIND:
        raise ValueError("Unexpected fields in portable head")
    metadata = json.loads((directory / "metadata.json").read_text())
    if (metadata.get("deployment_qualified") is not False
            or metadata.get("handoff_qualified") is not False):
        raise ValueError("Candidate export cannot grant deployment or handoff qualification")
    if (metadata.get("model_spec") != payload["model_spec"]
            or metadata.get("external_encoder") != payload["encoder_contract"]
            or metadata.get("input_calibration") != payload["input_calibration"]
            or metadata["source"]["runtime_source_hashes"] != payload["source_hashes"]
            or {key: value for key, value in metadata["validation"].items()
                if key.endswith("sha256")} != payload["evaluation_hashes"]):
        raise ValueError("Candidate head and metadata contracts disagree")
    for name in HEAD_KERNELS:
        key = f"src/ssr_opd/{name}.py"
        if sha(Path(policy.__file__).with_name(name + ".py")) != payload["source_hashes"][key]:
            raise ValueError("Installed head kernel differs from the candidate contract")
    safe_metadata({key: value for key, value in payload.items() if key != "model"})
    student = policy.Student(**payload["model_spec"]).cpu()
    student.load_state_dict(payload["model"], strict=True)
    student.input_normalizer.calibration_metadata = copy.deepcopy(payload["input_calibration"])
    if any(not torch.isfinite(value).all() for value in student.state_dict().values()):
        raise ValueError("Nonfinite candidate model")
    return student.eval(), metadata


def support_source_hashes():
    from ssr_opd import execution_history, trainer, transition_history

    return {"src/ssr_opd/trainer.py": sha(trainer.__file__),
            "src/ssr_opd/execution_history.py": sha(execution_history.__file__),
            "src/ssr_opd/transition_history.py": sha(transition_history.__file__),
            "scripts/bootstrap_pear_handoff.py": sha(
                Path(__file__).with_name("bootstrap_pear_handoff.py")),
            "scripts/package_pear_candidate.py": sha(__file__)}


def support_training_receipt(state, data_path, kind, features):
    """Additional unique-state accounting after the checkpoint's frozen loader."""
    import torch

    if kind not in ("bootstrap", "opd"):
        raise ValueError("Unknown verified checkpoint kind")
    digest = sha(data_path)
    data = torch.load(data_path, map_location="cpu", weights_only=True)
    demos = data if kind == "bootstrap" else data["demonstrations"]
    rows = [] if kind == "bootstrap" else data["corrections"]
    provenance = demos["demonstration_provenance"]
    splits = {name: state["config"][name + "_trials"] for name in ("train", "validation", "test")}
    trials = provenance["selected_trial_ids"] + [row["metadata"]["trial_id"] for row in rows]
    if (provenance["split"] != "train" or provenance["selected_trial_ids"] != [0]
            or any(type(trial) is not int for trial in trials)
            or not _valid_support_splits(splits, trials)):
        raise ValueError("Support requires exclusively verified TRAIN states")
    ids = [row["uid"] for row in demos["records"]] + [row["uid"] for row in rows]
    saved = torch.cat((demos["features"], *[
        row["features"].reshape(1, -1) for row in rows]), dim=0)
    if (len(demos["records"]) != len(demos["features"])
            or any(not isinstance(uid, str) or not uid for uid in ids)
            or len(set(ids)) != len(ids) or len(ids) != state["total_labels"]
            or not torch.equal(saved, features) or sha(data_path) != digest):
        raise ValueError("Support must use each unchanged verified TRAIN state exactly once")
    return dict(training_features_file_sha256=digest, training_trial_ids=sorted(set(trials)),
                split_contract=copy.deepcopy(splits),
                demonstration_states=len(demos["features"]), correction_states=len(rows),
                unique_training_states=len(ids), training_data_verified_by_frozen_loader=True,
                validation_or_test_features_used=False)


def _valid_support_splits(splits, trials):
    return bool(isinstance(splits, dict) and set(splits) == {"train", "validation", "test"}
            and all(isinstance(values, list) and values
                    and all(type(t) is int and 0 <= t < 50 for t in values)
                    and len(set(values)) == len(values) for values in splits.values())
            and not set(splits["train"]).intersection(splits["validation"] + splits["test"])
            and not set(splits["validation"]).intersection(splits["test"])
            and set(trials) <= set(splits["train"]))


def _support_dimension(candidate):
    dimension = candidate["model_spec"]["feature_dim"]
    contract = candidate["external_encoder"]
    if (type(dimension) is not int or dimension <= 0 or contract["feature_dim"] != dimension
            or not isinstance(contract.get("feature_schema"), str)
            or not contract["feature_schema"]):
        raise ValueError("Support requires the candidate's exact feature dimension and schema")
    return dimension


def load_support_sidecar(directory, candidate_directory):
    """Load portable bounds without fit; require the exact four-file head bundle."""
    import numpy as np

    directory, candidate_directory = Path(directory), Path(candidate_directory)
    if directory.is_symlink() or any(path.is_symlink() for path in directory.iterdir()):
        raise ValueError("Support sidecar cannot contain symlinks")
    binding = json.loads((directory / "integrity.json").read_text())
    if (set(binding) != {"kind", "files"} or binding["kind"] != SUPPORT_KIND
            or set(binding["files"]) != {"support.npz", "metadata.json"}
            or {p.name for p in directory.iterdir()} != {
                "support.npz", "metadata.json", "integrity.json"}):
        raise ValueError("Unexpected support sidecar inventory")
    for name, digest in binding["files"].items():
        if sha(directory / name) != checked_sha(digest):
            raise ValueError("Support sidecar checksum mismatch")
    head_binding = sha(candidate_directory / "integrity.json")
    _, candidate = load_candidate(candidate_directory)
    metadata = safe_metadata(json.loads((directory / "metadata.json").read_text()))
    dimension = _support_dimension(candidate)
    expected = dict(kind=SUPPORT_KIND, version=RISK_VERSION,
                    candidate_integrity_sha256=head_binding,
                    checkpoint_sha256=candidate["source"]["checkpoint_sha256"],
                    feature_dim=dimension, external_encoder=candidate["external_encoder"],
                    support_rule=SUPPORT_RULE, empty_close_rule=EMPTY_CLOSE_RULE,
                    source_hashes=support_source_hashes(), calibration_refitted=False,
                    threshold_fitted=False, deployment_qualified=False, handoff_qualified=False)
    if (set(metadata) != set(expected) | {"training", "range_sha256", "parity"}
            or any(type(metadata.get(key)) is not type(value) or metadata[key] != value
                   for key, value in expected.items())):
        raise ValueError("Support candidate, source or risk contract differs")
    training = metadata["training"]
    count = candidate["parity"]["observations"]
    if (set(training) != {"training_features_file_sha256", "training_trial_ids",
                          "split_contract",
                          "demonstration_states", "correction_states", "unique_training_states",
                          "training_data_verified_by_frozen_loader",
                          "validation_or_test_features_used"}
            or training["training_features_file_sha256"] != candidate["source"][
                "training_features_file_sha256"]
            or training["training_data_verified_by_frozen_loader"] is not True
            or training["validation_or_test_features_used"] is not False
            or type(training["unique_training_states"]) is not int
            or training["unique_training_states"] != count
            or any(type(training[key]) is not int or training[key] < 0
                   for key in ("demonstration_states", "correction_states"))
            or training["demonstration_states"] + training["correction_states"] != count
            or not isinstance(training["training_trial_ids"], list)
            or not training["training_trial_ids"]
            or any(type(t) is not int or t < 0 for t in training["training_trial_ids"])
            or sorted(set(training["training_trial_ids"])) != training["training_trial_ids"]):
        raise ValueError("Support TRAIN provenance differs from the candidate")
    splits = training["split_contract"]
    if not _valid_support_splits(splits, training["training_trial_ids"]):
        raise ValueError("Support TRAIN split contract is invalid")
    if metadata["parity"] != dict(
            features_sha256=candidate["parity"]["features_sha256"],
            observations=count, exact_saved_feature_decisions=True, exact_bounds=True):
        raise ValueError("Support saved-feature parity differs from the candidate")
    with np.load(directory / "support.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"low", "high"} or len(archive.files) != 2:
            raise ValueError("Support archive must contain only low/high bounds")
        low, high = archive["low"].copy(), archive["high"].copy()
    if (any(array.dtype != np.float32 or array.shape != (dimension,)
            or not np.isfinite(array).all() for array in (low, high))
            or np.any(low > high)
            or hashlib.sha256(low.tobytes() + high.tobytes()).hexdigest()
            != checked_sha(metadata["range_sha256"])):
        raise ValueError("Support bounds are nonfinite, malformed or changed")
    if (sha(candidate_directory / "integrity.json") != head_binding
            or any(sha(directory / name) != digest for name, digest in binding["files"].items())):
        raise ValueError("Candidate or sidecar changed during loading")
    return low, high, metadata


def _write_support_sidecar(features, receipt, candidate_directory, output):
    """Export only verified TRAIN ranges, never examples or admission evidence."""
    import numpy as np
    import torch

    from ssr_opd.trainer import SupportMonitor

    _, candidate = load_candidate(candidate_directory)
    dimension = _support_dimension(candidate)
    if (features.dtype != torch.float32 or features.ndim != 2
            or features.shape != (candidate["parity"]["observations"], dimension)
            or not torch.isfinite(features).all()):
        raise ValueError("Support requires finite candidate TRAIN features")
    values = features.detach().cpu().contiguous().numpy()
    if hashlib.sha256(values.tobytes()).hexdigest() != candidate["parity"]["features_sha256"]:
        raise ValueError("Support features differ from the candidate's saved parity inputs")
    monitor = SupportMonitor()
    monitor.fit(SimpleNamespace(items=[SimpleNamespace(features=row) for row in values]))
    metadata = safe_metadata(dict(
        kind=SUPPORT_KIND, version=RISK_VERSION,
        candidate_integrity_sha256=sha(Path(candidate_directory) / "integrity.json"),
        checkpoint_sha256=candidate["source"]["checkpoint_sha256"],
        feature_dim=dimension, external_encoder=candidate["external_encoder"],
        support_rule=SUPPORT_RULE, empty_close_rule=EMPTY_CLOSE_RULE,
        source_hashes=support_source_hashes(), training=receipt,
        range_sha256=hashlib.sha256(monitor.low.tobytes() + monitor.high.tobytes()).hexdigest(),
        calibration_refitted=False, threshold_fitted=False,
        deployment_qualified=False, handoff_qualified=False,
        parity=dict(features_sha256=candidate["parity"]["features_sha256"],
                    observations=len(values), exact_saved_feature_decisions=True,
                    exact_bounds=True)))
    output = Path(output)
    output.mkdir(exist_ok=False)
    np.savez(output / "support.npz", low=monitor.low, high=monitor.high)
    write_json(output / "metadata.json", metadata)
    write_json(output / "integrity.json", dict(kind=SUPPORT_KIND, files={
        name: sha(output / name) for name in ("support.npz", "metadata.json")}))
    low, high, _ = load_support_sidecar(output, candidate_directory)
    restored = SupportMonitor()
    restored.low, restored.high = low, high
    if (not np.array_equal(low, monitor.low) or not np.array_equal(high, monitor.high)
            or any(restored.unfamiliar(row) != monitor.unfamiliar(row) for row in values)):
        raise ValueError("Support serialization changed bounds or saved-feature decisions")
    return metadata


def _write_candidate(student, state, features, source, validation, output):
    """Only the frozen worker calls this after complete lineage validation."""
    import torch

    from ssr_opd.export import InferencePolicy, external_encoder_metadata

    if (features.dtype != torch.float32 or features.ndim != 2 or not 3 <= len(features) <= 72
            or features.shape[1] != student.spec["feature_dim"]
            or not torch.isfinite(features).all()):
        raise ValueError("Export parity requires finite actual saved training features")
    before = {name: value.detach().cpu().clone() for name, value in student.state_dict().items()}
    calibration = safe_metadata({key: copy.deepcopy(value)
                                 for key, value in state["input_calibration"].items()
                                 if key in CALIBRATION_KEYS})
    contract = safe_metadata(external_encoder_metadata(state))
    if contract is None or contract.get("action_contract") != "upstream":
        raise ValueError("Candidate requires its complete external vision/history contract")
    payload = dict(kind=KIND, model_spec=copy.deepcopy(student.spec), model=before,
                   input_calibration=calibration, encoder_contract=contract,
                   source_hashes=source["runtime_source_hashes"],
                   evaluation_hashes={key: value for key, value in validation.items()
                                      if key.endswith("sha256")})
    safe_metadata({key: value for key, value in payload.items() if key != "model"})
    output = Path(output)
    output.mkdir(exist_ok=False)
    torch.save(payload, output / "head.pt")
    model = InferencePolicy(student).eval()
    with torch.no_grad():
        program = torch.export.export(model, (features[:2],), dynamic_shapes={
            "features": {0: torch.export.Dim("batch", min=1, max=256)}})
    strip_export_debug(program)
    torch.export.save(program, output / "student.pt2")
    for name in ("head.pt", "student.pt2"):
        scan_artifact(output / name)
    metadata = safe_metadata(dict(
        kind=KIND, status="unqualified_candidate", deployment_qualified=False,
        handoff_qualified=False, artifact_scope="action_head_with_external_frozen_encoder",
        encoder_weights_included=False, optimizer_state_included=False,
        scheduler_included=False, source=source, validation=validation,
        external_encoder=contract, input_calibration=calibration, model_spec=student.spec,
        head_parameter_count=sum(p.numel() for p in student.parameters()),
        torch_version=str(torch.__version__), dtype="float32", device="cpu",
        input="Raw encoder features [batch, feature_dim]; fixed normalization is inside the head",
        action_selection="highest mixture-logit component, then its categorical gripper argmax",
        output="Unclipped normalized XYZ/RPY and exact gripper {-1 close,0 hold,+1 open}",
        macro_units=dict(xyz_cm_per_unit=20, rpy_radians_per_unit=math.pi,
                         gripper_width_command_cm_per_unit=8,
                         gripper_sign="close/hold/open; upstream HOLD preserves actuator command"),
        raw_head_load="torch.load(head.pt, weights_only=True) plus matching public Student kernels",
        inference_load="torch.export.load(student.pt2).module()",
        qualification_note="Saved-feature parity is not native task, handoff or latency evidence",
    ))
    write_json(output / "metadata.json", metadata)

    def bind():
        write_json(output / "integrity.json", dict(kind=KIND, files={
            name: sha(output / name) for name in ("head.pt", "student.pt2", "metadata.json")}))

    bind()
    restored, _ = load_candidate(output)
    exported = torch.export.load(output / "student.pt2").module()
    maximum = 0.
    batches = [features[i:i + 1] for i in range(len(features))] + [features[:3], features]
    with torch.no_grad():
        for batch in batches:
            expected = student.deterministic_action_tensor(batch)
            for actual in (restored.deterministic_action_tensor(batch), exported(batch)):
                if (not torch.equal(actual[:, 6], expected[:, 6])
                        or not torch.allclose(actual[:, :6], expected[:, :6], rtol=0, atol=1e-6)):
                    raise ValueError("Reloaded candidate changed an actual saved-feature action")
                maximum = max(maximum, float((actual[:, :6] - expected[:, :6]).abs().max()))
    if any(not torch.equal(value, student.state_dict()[name]) for name, value in before.items()):
        raise ValueError("Packaging mutated the source actor")
    metadata["parity"] = dict(
        source="all actual saved TRAIN features; no generated parity inputs",
        observations=len(features), features_sha256=hashlib.sha256(
            features.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
        batch_sizes=sorted({len(row) for row in batches}), exact_gripper_match=True,
        arm_atol_normalized=1e-6, maximum_arm_error_normalized=maximum,
        maximum_xyz_tolerance_cm=2e-5, reloaded_artifacts=["head.pt", "student.pt2"],
        source_actor_unchanged=True)
    metadata["artifact_bytes"] = {name: (output / name).stat().st_size
                                  for name in ("head.pt", "student.pt2")}
    write_json(output / "metadata.json", metadata)
    bind()
    return metadata


def worker(args):
    import torch

    torch.set_num_threads(1)
    student, state, features, snapshot, data_path = frozen_load(args)
    path = checkpoint_path(args.run, args.kind, args.checkpoint)
    data_sha = sha(data_path)
    validation = verify_validation(args, path)
    sources = state.get("source_sha256", state.get("provenance", {}).get("source_sha256"))
    if not sources or any(snapshot["files"].get(key) != value for key, value in sources.items()):
        raise ValueError("Checkpoint sources differ from frozen source inventory")
    source = safe_metadata(dict(
        checkpoint_sha256=args.checkpoint_sha256, source_snapshot_sha256=args.source_sha256,
        source_base_commit=snapshot_commit(snapshot), training_features_file_sha256=data_sha,
        export_api_sha256=snapshot["files"]["src/ssr_opd/export.py"],
        exporter_sha256=sha(__file__), runtime_source_hashes=sources))
    output = args.output.resolve()
    support_output = getattr(args, "support_sidecar_output", None)
    if support_output is not None:
        support_output = support_output.resolve()
        if (support_output == output or support_output.parent != output.parent
                or support_output.exists()):
            raise ValueError("Support requires a new separate sibling destination")
    if output.exists():
        raise FileExistsError("Choose a new candidate destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pear-candidate-", dir=output.parent) as temporary:
        staged = Path(temporary) / "candidate"
        metadata = _write_candidate(student, state, features, source, validation, staged)
        if support_output is not None:
            if any(snapshot["files"].get(name) != digest
                   for name, digest in support_source_hashes().items() if name.startswith("src/")):
                raise ValueError("Support kernels are not in the verified frozen snapshot")
            receipt = support_training_receipt(state, data_path, args.kind, features)
            _write_support_sidecar(features, receipt, staged, Path(temporary) / "support")
        verified_snapshot(args.code_root, args.source_sha256)
        if sha(path) != args.checkpoint_sha256 or sha(data_path) != data_sha:
            raise ValueError("Source checkpoint/features changed during packaging")
        staged.rename(output)
        if support_output is not None:
            (Path(temporary) / "support").rename(support_output)
    return metadata


def supervise(argv, seconds):
    """Keep the CPU worker and any nested validators inside one killable group."""
    def interrupted(signum, _frame):
        raise InterruptedError(f"Candidate supervisor received signal {signum}")

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    process = None
    try:
        for sig in previous:
            signal.signal(sig, interrupted)
        process = subprocess.Popen(argv, start_new_session=True)
        return process.wait(timeout=seconds)
    finally:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("bootstrap", "opd"))
    for name in ("run", "code-root", "output", "validation", "validation-code-root",
                 "checkpoint-file", "support-sidecar-output"):
        parser.add_argument("--" + name, type=Path)
    for name in ("checkpoint", "checkpoint-sha256", "source-sha256",
                 "validation-source-sha256"):
        parser.add_argument("--" + name)
    parser.add_argument("--wall-seconds", type=int, default=600)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--validation-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    if args.validation_worker:
        print(json.dumps(validation_worker(args), allow_nan=False))
        return
    if any(getattr(args, key) is None for key in (
            "kind", "run", "code_root", "output", "checkpoint", "checkpoint_sha256",
            "source_sha256")):
        parser.error("Explicit source, run, checkpoint, both SHA256 pins and fresh output required")
    if not 1 <= args.wall_seconds <= 600:
        parser.error("Candidate packaging permits a 1--600 second CPU-only wall budget")
    optional = [args.validation, args.validation_code_root, args.validation_source_sha256]
    if any(value is not None for value in optional) and any(value is None for value in optional):
        parser.error("Validation requires its evidence directory and exact frozen source pin")
    if args.worker:
        print(json.dumps(worker(args), allow_nan=False))
        return
    try:
        raise SystemExit(supervise(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
             *sys.argv[1:], "--worker"], args.wall_seconds))
    except (subprocess.TimeoutExpired, KeyboardInterrupt, InterruptedError):
        raise SystemExit("Candidate packaging stopped; no model promotion authorized")


if __name__ == "__main__":
    main()
