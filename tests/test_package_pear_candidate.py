"""Synthetic export plumbing only; no real teacher, robot, optimizer or encoder."""

import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ssr_opd import policy
from ssr_opd.vlm import (
    SMOLVLM_MODEL,
    SMOLVLM_REVISION,
    FrozenVLMEncoder,
    encoder_preprocessing_manifest,
)

SPEC = importlib.util.spec_from_file_location(
    "package_pear_candidate", Path(__file__).parents[1] / "scripts/package_pear_candidate.py")
package = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(package)


@pytest.fixture
def candidate(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Packaging must never load an encoder or optimizer")

    monkeypatch.setattr(FrozenVLMEncoder, "__init__", forbidden)
    monkeypatch.setattr(torch.optim.Adam, "__init__", forbidden)
    contract = dict(encoder_preprocessing_manifest(
        SMOLVLM_MODEL, SMOLVLM_REVISION, 576, 16, "continuous", "one_transition", "upstream"),
        frozen=True, parameters=256000000)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6)
        model = policy.Student(contract["feature_dim"], 7, "samples", hidden=8, components=4,
                               gripper_mode="categorical", feature_normalization="standardize",
                               covariance_mode="fixed",
                               fixed_action_std=[.25, .25, .25, .001, .001, .001])
    # Saved finite fixture inputs deliberately differ from zeros/random parity inputs.
    features = torch.stack([torch.sin(torch.arange(contract["feature_dim"]) * .01 + i)
                            for i in range(8)])
    model.fit_input_normalizer(features)
    model.input_normalizer.scale[:576].div_(.05)
    model.input_normalizer.scale[2123:2699].div_(.05)
    model.input_normalizer.scale[2112:2123].div_(10.)
    model.input_normalizer.scale[4235:4246].div_(10.)
    calibration = dict(model.input_normalizer.calibration_metadata,
                       semantic_gain=.05, training_trial_ids=[0],
                       production_calibration_eligible=False,
                       proprio_gain=10., proprio_gain_transform=dict(
                           kind="fixed-bootstrap-proprio-gain-v1",
                           blocks_start_stop=[[2112, 2123], [4235, 4246]],
                           fields=contract["proprio_fields"],
                           rule="proprio fitted scale divided by gain; fitted mean unchanged",
                           estimated_from_data=False, fixed_before_optimization=True),
                       source="/home/private-owner/secret-run",
                       demonstration_uids=["/Users/private-owner/raw-reasoning"])
    model.input_normalizer.calibration_metadata = calibration
    config = dict(student_encoder="smolvlm", vlm_model=SMOLVLM_MODEL,
                  vlm_revision=SMOLVLM_REVISION, vlm_state_encoding="continuous",
                  vlm_history_mode="one_transition", robot_action_contract="upstream",
                  vlm_spatial_side=16, teacher_url="http://10.0.0.1/private",
                  teacher_api_key="sk-privatecredential123456", pear_root="/home/private/pear")
    state = dict(model_spec=model.spec, model=model.state_dict(), config=config,
                 input_calibration=calibration, encoder_manifest=contract,
                 optimizer={"private": "NEVER_EXPORT_OPTIMIZER"},
                 teacher_reasoning="NEVER_EXPORT_REASONING")
    sources = {f"src/ssr_opd/{name}.py": package.sha(Path(policy.__file__).with_name(name + ".py"))
               for name in package.HEAD_KERNELS}
    source = dict(checkpoint_sha256="1" * 64, source_snapshot_sha256="2" * 64,
                  runtime_source_hashes=sources, source_base_commit="3" * 40)
    return model.eval(), state, features, source


def test_roundtrip_actual_saved_features_and_relocation_without_private_ancestry(
    candidate, tmp_path,
):
    student, state, features, source = candidate
    before = {name: value.clone() for name, value in student.state_dict().items()}
    output = tmp_path / "export"
    metadata = package._write_candidate(
        student, state, features, source, {"verified": False}, output)
    relocated = tmp_path / "different-owner-machine"
    shutil.move(output, relocated)
    restored, contract = package.load_candidate(relocated)
    exported = torch.export.load(relocated / "student.pt2").module()
    for size in (1, 3, 8):
        expected = student.deterministic_action_tensor(features[:size])
        for model in (restored.deterministic_action_tensor, exported):
            actual = model(features[:size])
            torch.testing.assert_close(actual[:, :6], expected[:, :6], rtol=0, atol=1e-6)
            assert torch.equal(actual[:, 6], expected[:, 6])
    assert all(torch.equal(value, student.state_dict()[name]) for name, value in before.items())
    assert torch.equal(restored.input_normalizer.scale, student.input_normalizer.scale)
    assert contract == metadata
    assert contract["parity"]["observations"] == 8
    assert contract["parity"]["batch_sizes"] == [1, 3, 8]
    assert contract["parity"]["features_sha256"] == hashlib.sha256(
        features.numpy().tobytes()).hexdigest()
    assert not contract["deployment_qualified"] and not contract["handoff_qualified"]
    assert not contract["encoder_weights_included"] and not contract["scheduler_included"]
    assert contract["input_calibration"]["semantic_gain"] == .05
    assert contract["input_calibration"]["proprio_gain"] == 10.
    assert contract["input_calibration"]["proprio_gain_transform"] == state["input_calibration"][
        "proprio_gain_transform"]
    raw = torch.load(relocated / "head.pt", weights_only=True)
    assert set(raw) == package.PAYLOAD_KEYS
    assert "source" not in raw["input_calibration"]
    assert "demonstration_uids" not in raw["input_calibration"]
    for path in relocated.iterdir():
        if path.suffix in (".pt", ".pt2"):
            package.scan_artifact(path)
        else:
            text = path.read_text()
            assert not package.PRIVATE_TEXT.search(text)
            assert "NEVER_EXPORT" not in text


@pytest.mark.parametrize("failure", ["weights", "metadata", "extra_file", "kernel"])
def test_portable_load_rejects_tampering_and_unreviewed_runtime(candidate, tmp_path, failure):
    model, state, features, source = candidate
    out = tmp_path / "candidate"
    package._write_candidate(model, state, features, source, {"verified": False}, out)
    if failure == "weights":
        with (out / "head.pt").open("ab") as stream:
            stream.write(b"modified")
    elif failure == "extra_file":
        (out / "private.txt").write_text("not permitted")
    else:
        metadata = json.loads((out / "metadata.json").read_text())
        if failure == "metadata":
            metadata["deployment_qualified"] = True
            package.write_json(out / "metadata.json", metadata)
        else:
            payload = torch.load(out / "head.pt", weights_only=True)
            payload["source_hashes"]["src/ssr_opd/policy.py"] = "9" * 64
            metadata["source"]["runtime_source_hashes"] = payload["source_hashes"]
            package.write_json(out / "metadata.json", metadata)
            torch.save(payload, out / "head.pt")
        binding = json.loads((out / "integrity.json").read_text())
        binding["files"] = {name: package.sha(out / name) for name in binding["files"]}
        package.write_json(out / "integrity.json", binding)
    with pytest.raises(ValueError):
        package.load_candidate(out)


def test_parity_failure_blocks_candidate_completion(candidate, tmp_path, monkeypatch):
    model, state, features, source = candidate
    original = package.load_candidate

    def changed(path):
        loaded, metadata = original(path)
        with torch.no_grad():
            loaded.head.bias[4:28].add_(.01)
        return loaded, metadata

    monkeypatch.setattr(package, "load_candidate", changed)
    with pytest.raises(ValueError, match="changed an actual saved-feature action"):
        package._write_candidate(
            model, state, features, source, {"verified": False}, tmp_path / "bad")


def test_private_metadata_and_serialized_debug_paths_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="private"):
        package.safe_metadata({"source": "/home/owner/secret"})
    path = tmp_path / "leaking.pt"
    torch.save({"debug": "/Users/owner/project/file.py"}, path)
    with pytest.raises(ValueError, match="Private metadata"):
        package.scan_artifact(path)


def frozen_fixture(tmp_path, state, features, kind):
    root, run = tmp_path / "code", tmp_path / "run"
    (root / "scripts").mkdir(parents=True)
    run.mkdir()
    script = "bootstrap_pear_student.py" if kind == "bootstrap" else "bootstrap_pear_opd.py"
    (root / "scripts" / script).write_text("# Synthetic frozen-loader fixture\n")
    package.write_json(root / "snapshot-manifest.json", dict(files={
        "scripts/" + script: package.sha(root / "scripts" / script)}))
    checkpoint = "final" if kind == "bootstrap" else "interrupted"
    path = package.checkpoint_path(run, kind, checkpoint)
    path.parent.mkdir(exist_ok=True)
    torch.save(state, path)
    if kind == "bootstrap":
        torch.save({"features": features}, run / "training-data.pt")
    else:
        torch.save(dict(demonstrations={"features": features[:4]}, corrections=[
            {"features": row} for row in features[4:]]), path.parent / "data.pt")
    return SimpleNamespace(code_root=root, run=run, kind=kind, checkpoint=checkpoint,
                           checkpoint_sha256=package.sha(path),
                           source_sha256=package.sha(root / "snapshot-manifest.json"))


@pytest.mark.parametrize("kind", ["bootstrap", "opd"])
def test_frozen_loader_owns_feature_provenance_and_pin_checks(
    candidate, tmp_path, monkeypatch, kind,
):
    model, original, features, _ = candidate
    state = dict(original, qualification_evidence=False)
    args = frozen_fixture(tmp_path, state, features, kind)
    cfg = SimpleNamespace(student_encoder="smolvlm", robot_action_contract="upstream")
    calls = []

    def load(*values):
        calls.append(values)
        return model, cfg, state, args.checkpoint_sha256

    loader = SimpleNamespace(load_run=load, load_batch=load, Deadline=lambda value: value)
    monkeypatch.setattr(package, "import_script", lambda *a: loader)
    _, _, loaded_features, _, _ = package.frozen_load(args)
    assert torch.equal(loaded_features, features)
    assert len(calls) == 1
    assert len(calls[0]) == (1 if kind == "bootstrap" else 3)
    args.checkpoint_sha256 = "0" * 64
    with pytest.raises(ValueError, match="explicit SHA256"):
        package.frozen_load(args)
    assert len(calls) == 1  # Wrong pin fails before any loader/export.


def test_frozen_source_tampering_rejected_before_loader(candidate, tmp_path, monkeypatch):
    _, state, features, _ = candidate
    args = frozen_fixture(tmp_path, state, features, "bootstrap")
    (args.code_root / "scripts/bootstrap_pear_student.py").write_text("# changed")
    monkeypatch.setattr(package, "import_script",
                        lambda *a: pytest.fail("Must reject before import"))
    with pytest.raises(ValueError, match="checksum"):
        package.frozen_load(args)


@pytest.mark.parametrize("failure", [None, "checkpoint", "teacher", "truncated", "cleanup",
                                    "source"])
def test_optional_validation_uses_real_consumer_without_qualification(
    tmp_path, monkeypatch, failure,
):
    from test_bootstrap_pear_handoff import bind_evidence, evidence_bundle, handoff

    evidence = tmp_path / "validation"
    evidence.mkdir()
    cfg = evidence_bundle(evidence)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"config": cfg.to_dict()}, checkpoint)
    digest = package.sha(checkpoint)
    root = tmp_path / "validation-code"
    (root / "scripts").mkdir(parents=True)
    consumer = root / "scripts/bootstrap_pear_handoff.py"
    consumer.write_text("# Unit-only consumer binding; actual consumer injected below\n")
    sources = {"scripts/bootstrap_pear_handoff.py": package.sha(consumer)}
    package.write_json(root / "snapshot-manifest.json", {"files": sources})
    manifest = json.loads((evidence / "manifest.json").read_text())
    manifest.update(checkpoint_sha256="0" * 64 if failure == "checkpoint" else digest,
                    source_sha256=sources, error=None, cleanup_error=None)
    if failure == "cleanup":
        manifest["cleanup_error"] = {"message": "unit failure"}
    elif failure == "source":
        manifest["source_sha256"] = {"scripts/bootstrap_pear_handoff.py": "0" * 64}
    elif failure in ("teacher", "truncated"):
        result = evidence / "evaluation-deterministic-trial-10/result.json"
        record = json.loads(result.read_text())
        record["teacher_queries" if failure == "teacher" else "truncated"] = 1
        package.write_json(result, record)
    package.write_json(evidence / "manifest.json", manifest)
    bind_evidence(evidence)
    args = SimpleNamespace(code_root=root, source_sha256=package.sha(
        root / "snapshot-manifest.json"), checkpoint_file=checkpoint,
        checkpoint_sha256=digest, validation=evidence)
    monkeypatch.setattr(package, "import_script", lambda *a: handoff)
    if failure:
        with pytest.raises(ValueError):
            package.validation_worker(args)
    else:
        result = package.validation_worker(args)
        assert result["verified"] and result["episodes"] == result["successes"] == 20
        assert result["checkpoint_sha256"] == digest
        assert result["teacher_queries"] == result["optimizer_updates"] == 0
        assert not result["deployment_qualified"]
        package.safe_metadata(result)


def test_supervisor_sigterm_kills_worker_process_group(tmp_path):
    pidfile = tmp_path / "child.pid"
    child = "import os,time,pathlib;pathlib.Path(%r).write_text(str(os.getpid()));time.sleep(30)"
    wrapper = """
import importlib.util,sys
spec=importlib.util.spec_from_file_location('candidate',sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
try:
    m.supervise([sys.executable,'-c',sys.argv[2]],30)
except InterruptedError:
    pass
"""
    process = subprocess.Popen([sys.executable, "-I", "-B", "-c", wrapper,
                                str(Path(package.__file__).resolve()), child % str(pidfile)])
    child_pid = None
    try:
        end = time.monotonic() + 5
        while not pidfile.exists() and time.monotonic() < end:
            time.sleep(.01)
        assert pidfile.exists()
        child_pid = int(pidfile.read_text())
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=5) == 0
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if child_pid is not None:
            try:
                os.killpg(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("field", ["source_base_commit", "commit"])
def test_worker_packages_both_existing_verified_commit_manifest_schemas(
    candidate, tmp_path, monkeypatch, field,
):
    """Synthetic OPD fixture exercises the exact metadata path that failed for v7."""
    model, original, features, source = candidate
    state = dict(original, provenance={"source_sha256": source["runtime_source_hashes"]})
    args = frozen_fixture(tmp_path, state, features, "opd")
    snapshot_path = args.code_root / "snapshot-manifest.json"
    snapshot = json.loads(snapshot_path.read_text())
    for name in (*source["runtime_source_hashes"], "src/ssr_opd/export.py"):
        path = args.code_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Path(policy.__file__).with_name(Path(name).name).read_bytes())
        snapshot["files"][name] = package.sha(path)
    snapshot[field] = "a" * 40
    package.write_json(snapshot_path, snapshot)
    manifest_bytes = snapshot_path.read_bytes()
    args.source_sha256 = package.sha(snapshot_path)
    args.output, args.validation = tmp_path / "portable", None
    data_path = args.run / "interrupted/data.pt"
    monkeypatch.setattr(package, "frozen_load", lambda values: (
        model, state, features, snapshot, data_path))
    metadata = package.worker(args)
    assert metadata["source"]["source_base_commit"] == "a" * 40
    assert metadata["source"]["source_snapshot_sha256"] == args.source_sha256
    assert metadata["parity"]["observations"] == 8
    assert metadata["validation"] == {"verified": False}
    assert not metadata["deployment_qualified"] and not metadata["handoff_qualified"]
    assert snapshot_path.read_bytes() == manifest_bytes


@pytest.mark.parametrize("snapshot", [
    {}, {"commit": None}, {"commit": True}, {"commit": "abc123"},
    {"commit": "g" * 40}, {"source_base_commit": "A" * 40},
    {"source_base_commit": "a" * 40, "commit": "b" * 40},
    {"source_base_commit": "a" * 40, "commit": None},
])
def test_snapshot_commit_rejects_missing_malformed_or_conflicting_identity(snapshot):
    with pytest.raises(ValueError, match="unambiguous full commit SHA"):
        package.snapshot_commit(snapshot)


def test_matching_commit_aliases_are_unambiguous():
    assert package.snapshot_commit({"source_base_commit": "a" * 40,
                                    "commit": "a" * 40}) == "a" * 40
