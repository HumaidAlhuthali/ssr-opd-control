"""Strict continuation records for bounded diagnostic segments, never a scheduler."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from .observation_archive import load_labeled_observation
from .policy import Student
from .replay import Example
from .trainer import DistillationTrainer
from .types import TeacherTarget

VERSION = 2
COUNTERS = (
    "teacher_queries",
    "labels",
    "student_executed_actions",
    "teacher_executed_actions",
    "optimizer_updates",
)
MAX_LABELS, MAX_UPDATES = 64, 6400
RESTART_KIND = "pear-bf16-diagnostic-restart-v1"
# Canonical JSON digest of the reviewed BF16 launch/weight/tokenizer manifest.
# A restart may change its endpoint and discovery timestamps, never its serving setup.
PINNED_SERVER_MANIFEST_SHA256 = "92fbf7ca4c5e593e956baf9ab61de3f7ec5df3df3013fef95ca745305e9f505c"
RESTART_SOURCE_PURPOSES = {
    "diagnostic": "teacher_control_upstream_contract",
    "student_diagnostic": "teacher_restart_binding_and_batch_fit_metrics",
    "diagnostic_continuation": "audited_restart_continuation",
}


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def load_restart_receipt(path, expected_sha256):
    """An explicit digest pins a reviewed receipt; this is never an automatic bypass."""
    if path is None and expected_sha256 is None:
        return None
    if path is None or not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("Restart requires both a receipt and its reviewed SHA256")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Restart receipt differs from its reviewed SHA256")
    receipt = json.loads(raw)
    if not isinstance(receipt, dict):
        raise ValueError("Restart receipt must be an object")
    return dict(receipt=receipt, sha256=expected_sha256)


def stable_discovery(manifest):
    """Remove only documented per-process timestamps and permission identifiers."""
    if not isinstance(manifest, dict) or not all(
        key in manifest for key in ("id", "root", "max_model_len", "created", "permission")
    ):
        raise ValueError("Restart requires complete teacher model discovery metadata")
    result = copy.deepcopy(manifest)
    if type(result.pop("created")) is not int or not isinstance(result["permission"], list):
        raise ValueError("Invalid teacher discovery timestamps/permissions")
    for permission in result["permission"]:
        if (not isinstance(permission, dict) or not isinstance(permission.get("id"), str)
                or type(permission.get("created")) is not int):
            raise ValueError("Invalid teacher discovery permission metadata")
        permission.pop("id")
        permission.pop("created")
    return result


def validate_restart_migration(migration, parent, config, sources, discovery=None):
    """Allow one audited transport/code transition while preserving scientific semantics.

    The receipt is review evidence, not remote attestation. The live discovery
    response must additionally equal its recorded new response before any labels.
    Source pairs are exact and limited to three diagnostic plumbing files; model,
    loss, encoder, controller, prompt and teacher protocol changes are prohibited.
    """
    receipt = migration["receipt"]
    required = {
        "schema_version", "kind", "parent_checkpoint_sha256", "old_teacher_url",
        "new_teacher_url", "old_model_discovery", "new_model_discovery",
        "old_server_manifest", "new_server_manifest", "source_before", "source_after",
        "reviewed_changes", "review", "long_run_authorized",
    }
    if (set(receipt) != required or receipt["schema_version"] != 1
            or receipt["kind"] != RESTART_KIND or receipt["long_run_authorized"] is not False
            or receipt["parent_checkpoint_sha256"] != parent["checkpoint_sha256"]):
        raise ValueError("Invalid restart receipt schema or parent checkpoint binding")
    review = receipt["review"]
    if (not isinstance(review, dict) or set(review) != {"reviewer", "reason"}
            or any(not isinstance(v, str) or not v.strip() for v in review.values())):
        raise ValueError("Restart requires an explicit source-change review")
    saved = parent["state"]
    expected_config = copy.deepcopy(saved["config"])
    if receipt["old_teacher_url"] != expected_config["teacher_url"]:
        raise ValueError("Restart old endpoint differs from parent")
    if not isinstance(receipt["new_teacher_url"], str) or not receipt["new_teacher_url"].startswith(
        ("http://", "https://")
    ):
        raise ValueError("Restart new endpoint must be an HTTP(S) URL")
    expected_config["teacher_url"] = receipt["new_teacher_url"]
    if config != expected_config:
        raise ValueError("Restart may change only teacher_url in the config")
    if receipt["source_before"] != saved["source_sha256"] or receipt["source_after"] != sources:
        raise ValueError("Restart source hash maps differ from reviewed exact sources")
    if set(sources) != set(saved["source_sha256"]):
        raise ValueError("Restart cannot add/remove source bindings")
    changed = {name for name in sources if sources[name] != saved["source_sha256"][name]}
    if not changed <= RESTART_SOURCE_PURPOSES.keys():
        raise ValueError("Restart source changes extend beyond diagnostic plumbing")
    expected_changes = {
        name: dict(before=saved["source_sha256"][name], after=sources[name],
                   purpose=RESTART_SOURCE_PURPOSES[name]) for name in changed
    }
    if receipt["reviewed_changes"] != expected_changes:
        raise ValueError("Restart needs an exact reviewed hash pair for every changed source")
    old_discovery = json.loads((parent["directory"] / "teacher-model.json").read_text())
    if receipt["old_model_discovery"] != old_discovery:
        raise ValueError("Restart old discovery differs from the bound parent")
    new_discovery = receipt["new_model_discovery"]
    if stable_discovery(old_discovery) != stable_discovery(new_discovery):
        raise ValueError("Restart changed non-ephemeral model discovery fields")
    for key in ("old_server_manifest", "new_server_manifest"):
        server = receipt[key]
        if canonical_sha256(server) != PINNED_SERVER_MANIFEST_SHA256:
            raise ValueError("Restart serving/weight manifest differs from pinned BF16 evidence")
        if (new_discovery["id"] != server["settings"]["served_model_name"]
                or new_discovery["id"] != config["teacher_model"]
                or new_discovery["root"] != server["model_id"]
                or new_discovery["max_model_len"] != server["max_model_len"]):
            raise ValueError("Restart discovery differs from pinned server identity")
    if discovery is not None and discovery != new_discovery:
        raise ValueError("Live teacher discovery differs from the reviewed restart receipt")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def zero_counts():
    return dict.fromkeys(COUNTERS, 0)


def add_counts(previous, segment):
    return {key: previous[key] + segment[key] for key in COUNTERS}


def capture_rng(rng, device):
    state = {
        "torch_cpu": torch.get_rng_state().clone(),
        "numpy_generator": copy.deepcopy(rng.bit_generator.state),
        "python": random.getstate(),
        "device": str(device),
    }
    if str(device).startswith("cuda"):
        state["torch_cuda"] = [x.clone() for x in torch.cuda.get_rng_state_all()]
    elif str(device).startswith("mps"):
        state["torch_mps"] = torch.mps.get_rng_state().clone()
    return state


def restore_rng(state, rng, device):
    if state["device"] != str(device):
        raise ValueError("Continuation RNG device mismatch")
    torch.set_rng_state(state["torch_cpu"])
    rng.bit_generator.state = copy.deepcopy(state["numpy_generator"])
    random.setstate(state["python"])
    if str(device).startswith("cuda"):
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("Continuation CUDA RNG topology mismatch")
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    elif str(device).startswith("mps"):
        torch.mps.set_rng_state(state["torch_mps"])


def validate_rng(state, device):
    """Validate portable RNG payload without changing the live streams or using a GPU."""
    if state.get("device") != str(device):
        raise ValueError("Continuation RNG device mismatch")
    torch.Generator(device="cpu").set_state(state["torch_cpu"])
    test_rng = np.random.default_rng()
    test_rng.bit_generator.state = copy.deepcopy(state["numpy_generator"])
    random.Random().setstate(state["python"])
    if str(device).startswith("cuda"):
        if not isinstance(state.get("torch_cuda"), list) or not state["torch_cuda"]:
            raise ValueError("Missing CUDA RNG state")
    elif str(device).startswith("mps") and not isinstance(state.get("torch_mps"), torch.Tensor):
        raise ValueError("Missing MPS RNG state")


def check_counts(counts):
    if set(counts) != set(COUNTERS) or any(type(v) is not int or v < 0 for v in counts.values()):
        raise ValueError("Invalid diagnostic counts")
    if counts["teacher_executed_actions"] != 0 or not (
        counts["labels"] == counts["teacher_queries"] == counts["student_executed_actions"]
    ):
        raise ValueError("Completed continuation source must have one confirmed action/query/label")


def check_caps(previous, labels, updates, ceiling):
    if ceiling != 1600 or not 0 <= labels <= 16 or not 0 <= updates <= 1600:
        raise ValueError("Continuation permits at most 16 new labels and 1600 new updates")
    if (
        previous["labels"] + labels > MAX_LABELS
        or previous["optimizer_updates"] + updates > MAX_UPDATES
    ):
        raise ValueError("Continuation lineage cap is 64 labels and 6400 updates")


def bind_finished_run(directory, ready):
    """A completed segment binds its checkpoint, raw trace, and public accounting."""
    directory = Path(directory)
    required = (
        "checkpoint.pt",
        "manifest.json",
        "config.json",
        "trace.json",
        "summary.json",
        "initialization.json",
        "encoder-manifest.json",
        "collection-segments.json",
        "initial-checkpoint.pt",
        "update-diagnostics.json",
    )
    files = {name: sha256(directory / name) for name in required if (directory / name).exists()}
    if (directory / "teacher-model.json").exists():
        files["teacher-model.json"] = sha256(directory / "teacher-model.json")
    for name in ("restart-receipt.json", "batch-fit-diagnostics.json"):
        if (directory / name).exists():
            files[name] = sha256(directory / name)
    binding = {
        "schema_version": VERSION,
        "ready_for_explicit_continuation": bool(ready),
        "files": files,
    }
    target = directory / "continuation-integrity.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(binding, indent=2) + "\n")
    temporary.replace(target)


def validate_batch_fit(state, manifest, traces):
    """Bind optional per-round fit measurements to the exact new rows and update counts."""
    if "batch_fit_diagnostics" not in state:
        return  # Existing immutable v2 sources predate this optional audit.
    rows, budget = state["batch_fit_diagnostics"], manifest["budget"]
    count = (budget["labels"] + budget["label_batch"] - 1) // budget["label_batch"]
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("Batch fit diagnostics do not cover the completed collection batches")
    prior_updates = state["updates"] - state["segment_counters"]["optimizer_updates"]
    replay_size = state["total_labels"] - state["segment_counters"]["labels"]
    for index, row in enumerate(rows):
        batch_traces = [trace for trace in traces if trace["batch"] == index]
        policy_version = prior_updates + index * budget["updates_per_batch"]
        replay_size += len(batch_traces)
        if (row.get("batch") != index or row.get("collection_policy_version") != policy_version
                or row.get("after_policy_version") != policy_version + budget["updates_per_batch"]
                or row.get("replay_size") != replay_size
                or row.get("fresh_uids") != [trace["uid"] for trace in batch_traces]
                or row.get("qualification_evidence") is not False
                or any(trace["policy_version"] != policy_version for trace in batch_traces)):
            raise ValueError("Batch fit diagnostic row/policy-version accounting mismatch")
        for phase in ("before", "after"):
            measurement = row[phase]
            values = np.asarray(measurement["nll_each_row_sample"], dtype=np.float64)
            if (values.shape != (len(batch_traces), state["teacher_request_parameters"]["n"])
                    or not np.isfinite(values).all()
                    or not np.isclose(measurement["mean_sample_nll"], values.mean(),
                                      rtol=1e-6, atol=1e-6)):
                raise ValueError("Batch fit diagnostic likelihood accounting mismatch")


def _load_segment(directory, expected_checkpoint=None, *, require_teacher_evidence=False):
    directory = Path(directory).resolve()
    integrity_path = directory / "continuation-integrity.json"
    binding = json.loads(integrity_path.read_text())
    if binding.get("schema_version") not in (1, VERSION) or not binding.get(
        "ready_for_explicit_continuation"
    ):
        raise ValueError("Source segment is not a completed continuation-ready diagnostic")
    required = {
        "checkpoint.pt",
        "manifest.json",
        "config.json",
        "trace.json",
        "summary.json",
        "initialization.json",
        "encoder-manifest.json",
        "collection-segments.json",
    }
    if not required <= binding["files"].keys():
        raise ValueError("Continuation binding is incomplete")
    if binding["schema_version"] >= 2 and not {
        "initial-checkpoint.pt", "update-diagnostics.json",
    } <= binding["files"].keys():
        raise ValueError("Continuation lacks initial model or update diagnostic binding")
    for name, expected in binding["files"].items():
        path = directory / name
        if Path(name).name != name or path.is_symlink() or sha256(path) != expected:
            raise ValueError(f"Continuation file checksum mismatch: {name}")
    checkpoint_sha = binding["files"]["checkpoint.pt"]
    if expected_checkpoint is not None and checkpoint_sha != expected_checkpoint:
        raise ValueError("Ancestor checkpoint changed since its child was saved")
    state = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
    if state.get("continuation_version") != binding["schema_version"]:
        raise ValueError("Checkpoint predates exact bounded continuation metadata")
    if require_teacher_evidence and state["continuation_version"] != VERSION:
        raise ValueError("Legacy continuation lacks verified PEAR HTTP provenance")
    summary = json.loads((directory / "summary.json").read_text())
    if (
        summary["error"] is not None
        or summary["cleanup_errors"]
        or not summary["source_unchanged"]
        or summary["execution_uncertain"]
        or not summary["label_budget_completed"]
        or not summary["optimizer_budget_completed"]
    ):
        raise ValueError("Faulted or incomplete source segment cannot continue")
    for key in ("segment_counters", "cumulative_counters", "run_id", "lineage"):
        if summary.get(key) != state.get(key):
            raise ValueError(f"Checkpoint/summary continuation metadata mismatch: {key}")
    for counts in (state["segment_counters"], state["cumulative_counters"]):
        check_counts(counts)
    if state["segment_counters"]["labels"] and "teacher-model.json" not in binding["files"]:
        raise ValueError("Labeled source segment lacks its teacher server binding")
    if state["updates"] != state["cumulative_counters"]["optimizer_updates"]:
        raise ValueError("Checkpoint optimizer count mismatch")
    if state["total_labels"] != state["cumulative_counters"]["labels"]:
        raise ValueError("Checkpoint label count mismatch")
    for name in COUNTERS:
        if summary[name] != state["segment_counters"][name]:
            raise ValueError("Public counters must describe only the new segment")
    manifest = json.loads((directory / "manifest.json").read_text())
    migration = state.get("restart_migration")
    if migration is not None:
        if (manifest.get("restart_migration") != migration
                or summary.get("restart_migration") != migration
                or binding["files"].get("restart-receipt.json") != migration.get("sha256")
                or json.loads((directory / "restart-receipt.json").read_text())
                != migration.get("receipt")):
            raise ValueError("Restart receipt archive/checkpoint binding mismatch")
    elif (manifest.get("restart_migration") is not None
          or summary.get("restart_migration") is not None):
        raise ValueError("Unexpected restart migration metadata")
    if "batch_fit_diagnostics" in state:
        if ("batch-fit-diagnostics.json" not in binding["files"]
                or json.loads((directory / "batch-fit-diagnostics.json").read_text())
                != state["batch_fit_diagnostics"]
                or summary.get("batch_fit_diagnostics") != state["batch_fit_diagnostics"]):
            raise ValueError("Batch fit diagnostic binding mismatch")
    if state["continuation_version"] >= 2:
        initial_sha = binding["files"]["initial-checkpoint.pt"]
        if (manifest.get("initial_checkpoint_sha256") != initial_sha
                or state.get("initial_checkpoint_sha256") != initial_sha
                or summary.get("initial_checkpoint_sha256") != initial_sha):
            raise ValueError("Initial checkpoint provenance mismatch")
        updates = json.loads((directory / "update-diagnostics.json").read_text())
        if (updates != state.get("update_diagnostics")
                or updates != summary.get("update_diagnostics")
                or len(updates) != state["segment_counters"]["optimizer_updates"]
                or [row.get("update") for row in updates] != list(range(
                    state["updates"] - len(updates) + 1, state["updates"] + 1,
                ))):
            raise ValueError("Update diagnostic accounting mismatch")
    if manifest["run_id"] != state["run_id"] or manifest["lineage"] != state["lineage"]:
        raise ValueError("Run identity/lineage mismatch")
    if (
        manifest["config"] != state["config"]
        or json.loads((directory / "config.json").read_text()) != state["config"]
    ):
        raise ValueError("Checkpoint config binding mismatch")
    if state["encoder_manifest"] != json.loads((directory / "encoder-manifest.json").read_text()):
        raise ValueError("Encoder binding mismatch")
    traces = json.loads((directory / "trace.json").read_text())
    if len(traces) != state["segment_counters"]["labels"]:
        raise ValueError("Trace count differs from claimed new labels")
    validate_batch_fit(state, manifest, traces)
    budget = manifest["budget"]
    if (
        state["segment_counters"]["labels"] != budget["labels"]
        or state["segment_counters"]["optimizer_updates"] != manifest["planned_updates"]
    ):
        raise ValueError("Finished segment differs from planned budget")
    if state["cumulative_counters"]["labels"] > MAX_LABELS or state["updates"] > MAX_UPDATES:
        raise ValueError("Source already exceeds lineage bounds")
    return {
        "directory": directory,
        "state": state,
        "summary": summary,
        "manifest": manifest,
        "traces": traces,
        "checkpoint_sha256": checkpoint_sha,
    }


def _exact_array(tensor, array, name):
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
        raise ValueError(f"Replay {name} must be a saved CPU tensor")
    actual = tensor.numpy()
    if (
        actual.dtype != array.dtype
        or actual.shape != array.shape
        or not np.array_equal(actual, array)
    ):
        raise ValueError(f"Replay {name} differs from verified raw archive")


def _verify_replay(node, owners, request_samples):
    state = node["state"]
    replay = state["replay"]
    if len(replay) != state["total_labels"] or len({e["uid"] for e in replay}) != len(replay):
        raise ValueError("Replay count or UID uniqueness mismatch")
    if set(state["replay_origins"]) != {e["uid"] for e in replay}:
        raise ValueError("Replay origin mapping mismatch")
    output, raw_records = [], {}
    for example in replay:
        uid = example["uid"]
        owner_id = state["replay_origins"][uid]
        if owner_id not in owners or not uid.startswith(owner_id + "-episode-"):
            raise ValueError("Unknown/misnamespaced replay origin")
        owner = owners[owner_id]
        matches = [trace for trace in owner["traces"] if trace["uid"] == uid]
        if len(matches) != 1:
            raise ValueError("Replay label lacks exactly one owning trace")
        trace = matches[0]
        if (
            trace["execution_status"] != "confirmed"
            or not trace["teacher_query_started"]
            or not trace.get("label_validated")
            or trace["teacher_executed"]
            or trace["actor"] != "student"
        ):
            raise ValueError("Replay provenance is not confirmed pure student OPD")
        root = owner["directory"] / "archive"
        observation, target, metadata = load_labeled_observation(
            root, uid, require_teacher_evidence=owner["state"]["continuation_version"] >= 2,
        )
        if state["config"].get("teacher_context_mode", "legacy") == "one_transition":
            from .teacher_protocol import protocol_sha256

            contract = owner["state"].get("teacher_context_manifest")
            if (not isinstance(contract, dict)
                    or metadata.get("teacher_context_mode") != "one_transition"
                    or metadata.get("teacher_context_sha256") != protocol_sha256(contract)):
                raise ValueError("Replay teacher context differs from its owning checkpoint")
        record_path = owner["directory"] / trace["archive_record"]
        if not record_path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Raw archive trace points outside its run")
        record = json.loads(record_path.read_text())
        if record["uid"] != uid or record["record_sha256"] != trace["record_sha256"]:
            raise ValueError("Trace/archive record binding mismatch")
        if owner["state"]["continuation_version"] >= 2:
            proof = record["teacher_evidence"]
            if (proof["protocol"] != owner["state"]["teacher_context_manifest"]
                    or proof["parameters"] != owner["state"]["teacher_request_parameters"]
                    or proof["diagnostic_settings"]
                    != owner["state"]["teacher_diagnostic_settings"]):
                raise ValueError("PEAR HTTP evidence differs from its owning request protocol")
        _exact_array(example["features"], observation.features, "features")
        _exact_array(example["values"], target.values, "target")
        if (
            target.kind != "samples"
            or example["kind"] != target.kind
            or target.values.shape != (request_samples, 7)
            or observation.features.shape != (state["model_spec"]["feature_dim"],)
        ):
            raise ValueError("Replay distribution shape/representation mismatch")
        for field in ("policy_version", "behavior", "iteration", "episode_id", "trial_id", "step"):
            if example[field] != metadata[field]:
                raise ValueError(f"Replay metadata mismatch: {field}")
        if (
            example["behavior"] != "student"
            or trace["policy_version"] != example["policy_version"]
            or trace["batch"] != example["iteration"]
            or metadata["trial_id"] != trace["trial_id"]
            or metadata["executed_action"] != trace["executed_normalized"]
            or metadata["episode_id"] != trace["episode_id"]
            or metadata["step"] != trace["episode_step"]
            or metadata["feature_schema"] != state["encoder_manifest"]["feature_schema"]
        ):
            raise ValueError("Replay trace/episode/encoder provenance mismatch")
        output.append(
            Example(
                uid,
                observation.features.copy(),
                TeacherTarget(target.kind, target.values),
                example["policy_version"],
                example["behavior"],
                example["iteration"],
            )
        )
        raw_records[uid] = {"observation": observation, "target": target, "metadata": metadata}
    return output, raw_records


def validate_optimizer(student, saved, updates, learning_rate):
    """Check Adam hyperparameters and every parameter's moments before simulator work."""
    trainer = DistillationTrainer(student, learning_rate)
    reference = trainer.optimizer.state_dict()
    if not isinstance(saved, dict) or len(saved.get("param_groups", [])) != 1:
        raise ValueError("Missing or incompatible Adam optimizer")
    group = saved["param_groups"][0]
    template = reference["param_groups"][0]
    if {k: v for k, v in group.items() if k != "params"} != {
        k: v for k, v in template.items() if k != "params"
    }:
        raise ValueError("Continuation optimizer hyperparameters differ")
    parameters = list(student.parameters())
    ids = group["params"]
    if ids != template["params"] or len(ids) != len(parameters):
        raise ValueError("Continuation optimizer parameter mapping mismatch")
    if set(saved["state"]) != (set(ids) if updates else set()):
        raise ValueError("Continuation optimizer state count mismatch")
    for identifier, parameter in zip(ids, parameters, strict=True):
        if not updates:
            continue
        entry = saved["state"][identifier]
        if set(entry) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("Unexpected Adam state fields")
        if entry["step"].numel() != 1 or entry["step"].item() != updates:
            raise ValueError("Adam step differs from cumulative update count")
        for name in ("exp_avg", "exp_avg_sq"):
            value = entry[name]
            if (
                value.shape != parameter.shape
                or value.dtype != parameter.dtype
                or not torch.isfinite(value).all()
                or (name == "exp_avg_sq" and (value < 0).any())
            ):
                raise ValueError("Invalid Adam moments")
    trainer.optimizer.load_state_dict(saved)
    trainer.updates = updates
    return trainer


def load_verified_replay_chain(directory, *, require_teacher_evidence=False):
    """Read-only raw replay verification; no model construction or current-code requirement."""
    terminal = _load_segment(directory, require_teacher_evidence=require_teacher_evidence)
    state = terminal["state"]
    lineage = state["lineage"]
    if (
        not isinstance(lineage, list)
        or len({n["run_id"] for n in lineage}) != len(lineage)
        or state["run_id"] in {n["run_id"] for n in lineage}
    ):
        raise ValueError("Invalid continuation lineage")
    nodes = []
    for index, entry in enumerate(lineage):
        node = _load_segment(entry["directory"], entry["checkpoint_sha256"],
                             require_teacher_evidence=require_teacher_evidence)
        if (
            node["state"]["run_id"] != entry["run_id"]
            or node["state"]["lineage"] != lineage[:index]
        ):
            raise ValueError("Ancestor lineage differs from child binding")
        nodes.append(node)
    nodes.append(terminal)
    owners, previous = {}, zero_counts()
    settings = state["teacher_diagnostic_settings"]
    parameters = state["teacher_request_parameters"]
    anneal = terminal["manifest"]["anneal_covariance"]
    previous_node = None
    for node in nodes:
        saved, manifest = node["state"], node["manifest"]
        if (saved.get("teacher_context_manifest") != state.get("teacher_context_manifest")
                or saved.get("teacher_context_manifest")
                != manifest.get("teacher_context_manifest")):
            raise ValueError("Teacher observation context changed within continuation lineage")
        own_sources = {name: entry["sha256"] for name, entry in manifest["source_hashes"].items()}
        if saved["source_sha256"] != own_sources:
            raise ValueError("Continuation source code mismatch")
        migration = saved.get("restart_migration")
        if migration is not None:
            if previous_node is None:
                raise ValueError("Restart migration requires a bound parent segment")
            validate_restart_migration(
                migration, previous_node, saved["config"], own_sources,
                json.loads((node["directory"] / "teacher-model.json").read_text()),
            )
        elif previous_node is not None:
            if saved["config"] != previous_node["state"]["config"]:
                raise ValueError("Continuation requires exactly the same config")
            if own_sources != previous_node["state"]["source_sha256"]:
                raise ValueError("Continuation source code mismatch")
        if (
            saved["teacher_diagnostic_settings"] != settings
            or saved["teacher_request_parameters"] != parameters
            or manifest["settings"] != settings
            or manifest["teacher_request_parameters"] != parameters
            or manifest["anneal_covariance"] != anneal
        ):
            raise ValueError("Continuation teacher/covariance protocol mismatch")
        if saved["cumulative_counters"] != add_counts(previous, saved["segment_counters"]):
            raise ValueError("Cumulative counts do not equal the parent plus new segment")
        if (
            saved["encoder_manifest"] != state["encoder_manifest"]
            or saved["input_calibration"] != state["input_calibration"]
            or saved["model_spec"] != state["model_spec"]
        ):
            raise ValueError("Encoder/calibration/model schema changed within lineage")
        for key in ("input_normalizer.mean", "input_normalizer.scale", "input_normalizer.fitted"):
            if not torch.equal(saved["model"][key], state["model"][key]):
                raise ValueError("Normalizer changed within continuation lineage")
        owners[saved["run_id"]] = node
        verified, raw_records = _verify_replay(node, owners, parameters["n"])
        previous = saved["cumulative_counters"]
        previous_node = node
    return {
        "http_response_derivation_verified": all(
            node["state"]["continuation_version"] >= 2 for node in nodes
        ),
        "nodes": nodes,
        "terminal": terminal,
        "state": state,
        "replay": verified,
        "raw_records": raw_records,
        "prior_counts": previous,
        "lineage": lineage
        + [
            {
                "run_id": state["run_id"],
                "directory": str(terminal["directory"]),
                "checkpoint_sha256": terminal["checkpoint_sha256"],
            }
        ],
        "checkpoint": terminal["directory"] / "checkpoint.pt",
        "teacher_manifest": (
            json.loads((terminal["directory"] / "teacher-model.json").read_text())
            if (terminal["directory"] / "teacher-model.json").exists()
            else None
        ),
    }


def load_continuation(directory, config, settings, parameters, sources, budget, anneal,
                      restart_migration=None):
    """Validate the entire immutable chain before loading an encoder or simulator."""
    verified = load_verified_replay_chain(directory, require_teacher_evidence=True)
    state = verified["state"]
    if config.teacher_context_mode == "one_transition":
        from .teacher_protocol import configured_manifest, verify_protocol

        verify_protocol(state.get("teacher_context_manifest"),
                        configured_manifest(config, require_explicit=True))
    current_sources = {name: value["sha256"] for name, value in sources.items()}
    if restart_migration is not None:
        validate_restart_migration(
            restart_migration, verified["terminal"], config.to_dict(), current_sources,
        )
    elif state["config"] != config.to_dict():
        raise ValueError("Continuation requires exactly the same config")
    if (
        state["teacher_diagnostic_settings"] != settings
        or state["teacher_request_parameters"] != parameters
        or verified["terminal"]["manifest"]["anneal_covariance"] != anneal
    ):
        raise ValueError("Continuation teacher/covariance protocol mismatch")
    if restart_migration is None and state["source_sha256"] != current_sources:
        raise ValueError("Continuation source code mismatch")
    check_caps(
        verified["prior_counts"], budget.labels, budget.planned_updates, budget.max_total_updates
    )
    validate_rng(state["rng_state"], config.device)
    student = Student(**state["model_spec"])
    student.load_state_dict(state["model"], strict=True)
    if any(not torch.isfinite(t).all() for t in student.state_dict().values()):
        raise ValueError("Nonfinite continuation model")
    validate_optimizer(student, state["optimizer"], state["updates"], config.learning_rate)
    return verified
