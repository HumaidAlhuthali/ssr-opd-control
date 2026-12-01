"""Unit-fake native evidence: runtime binding never borrows CPU/GPU success."""

import copy
import hashlib
import json

import pytest
from test_bootstrap_pear_validation import Env, validation
from test_bootstrap_pear_validation import setup as setup

handoff = validation.handoff


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def reseal(output, kind):
    files = {
        str(p.relative_to(output)): handoff.bootstrap.sha256(p)
        for p in output.rglob("*")
        if p.is_file() and p.name != "integrity.json"
    }
    (output / "integrity.json").write_text(json.dumps(dict(kind=kind, files=files)))


@pytest.fixture
def cpu_evidence(setup, monkeypatch, tmp_path):
    cfg, _ = setup
    monkeypatch.setattr(
        validation.opd, "make_environment", lambda *args: Env(failures={27, 28, 29})
    )
    output = validation.run(tmp_path / "unit-evidence", parent="unit", parent_source_root="unit")
    return cfg, output


def cuda_fixture(output):
    """Retag only synthetic unit outcomes; never used for real-runtime evidence."""
    manifest = json.loads((output / "manifest.json").read_text())
    encoder = {"unit-fake": True}
    runtime = dict(
        kind=handoff.INFERENCE_RUNTIME_KIND,
        encoder_device="cuda:0",
        head_device="cpu",
        dtype="float32",
        tf32=False,
        sdpa_backend="math",
        action_selection="deterministic",
        runtime_proof_sha256="a" * 64,
        source_snapshot_sha256="b" * 64,
        encoder_contract_sha256=canonical(encoder),
    )
    manifest.update(
        kind=handoff.CUDA_VALIDATION_KIND,
        encoder_contract=encoder,
        source_snapshot_sha256=runtime["source_snapshot_sha256"],
        runtime_contract=runtime,
        runtime_contract_sha256=handoff.inference_runtime_sha256(runtime),
        runtime_override={
            k: runtime[k]
            for k in (
                "encoder_device",
                "head_device",
                "dtype",
                "tf32",
                "sdpa_backend",
                "runtime_proof_sha256",
            )
        },
    )
    (output / "manifest.json").write_text(json.dumps(manifest))
    reseal(output, handoff.CUDA_VALIDATION_KIND)
    return runtime


def test_existing_cpu_proof_and_gate_are_unchanged(cpu_evidence):
    cfg, output = cpu_evidence
    results, _ = handoff.validation_results(output, "unit-sha", cfg)
    assert results[0].successes == 17 and len(results[0].episode_ids) == 20
    controller = handoff.make_controller(cfg, results)
    assert controller.phase.value == "student_trial"


def test_explicit_cuda_runtime_passes_same_gate_and_legacy_cpu_rejects(cpu_evidence):
    cfg, output = cpu_evidence
    runtime = cuda_fixture(output)
    with pytest.raises(ValueError):
        handoff.validation_results(output, "unit-sha", cfg)
    results, receipt = handoff.validation_results(output, "unit-sha", cfg, expected_runtime=runtime)
    assert receipt["manifest"]["runtime_contract"] == runtime
    assert handoff.make_controller(cfg, results).phase.value == "student_trial"
    assert handoff.make_controller(cfg, results).phase.value != "student_primary"


@pytest.mark.parametrize(
    "field,value",
    [
        ("dtype", "bfloat16"),
        ("encoder_device", "cpu"),
        ("tf32", True),
        ("runtime_proof_sha256", "c" * 64),
        ("source_snapshot_sha256", "d" * 64),
        ("encoder_contract_sha256", "e" * 64),
        ("extra", True),
    ],
)
def test_expected_executor_change_cannot_borrow_cuda_evidence(cpu_evidence, field, value):
    cfg, output = cpu_evidence
    runtime = cuda_fixture(output)
    runtime = dict(runtime, **{field: value})
    with pytest.raises(ValueError):
        handoff.validation_results(output, "unit-sha", cfg, expected_runtime=runtime)


@pytest.mark.parametrize(
    "fault", ["source", "encoder", "runtime_hash", "override", "missing", "legacy"]
)
def test_rehashed_cuda_runtime_metadata_tampering_is_rejected(cpu_evidence, fault):
    cfg, output = cpu_evidence
    runtime = cuda_fixture(output)
    manifest = json.loads((output / "manifest.json").read_text())
    if fault == "source":
        manifest["source_snapshot_sha256"] = "c" * 64
    elif fault == "encoder":
        manifest["encoder_contract"]["unit-fake"] = False
    elif fault == "runtime_hash":
        manifest["runtime_contract_sha256"] = "c" * 64
    elif fault == "override":
        manifest["runtime_override"]["tf32"] = True
    elif fault == "missing":
        del manifest["runtime_contract"]
    else:
        manifest["kind"] = handoff.VALIDATION_KIND
    (output / "manifest.json").write_text(json.dumps(manifest))
    reseal(output, handoff.CUDA_VALIDATION_KIND)
    with pytest.raises(ValueError):
        handoff.validation_results(output, "unit-sha", cfg, expected_runtime=runtime)


def test_legacy_schema_cannot_hide_runtime_override(cpu_evidence):
    cfg, output = cpu_evidence
    manifest = json.loads((output / "manifest.json").read_text())
    manifest["runtime_override"] = {"encoder_device": "cuda:0"}
    (output / "manifest.json").write_text(json.dumps(manifest))
    reseal(output, handoff.VALIDATION_KIND)
    with pytest.raises(ValueError, match="Legacy CPU"):
        handoff.validation_results(output, "unit-sha", cfg)


def test_cpu_evidence_cannot_qualify_explicit_cuda_executor(cpu_evidence):
    cfg, output = cpu_evidence
    cuda_output = output.parent / "cuda-unit"
    import shutil

    shutil.copytree(output, cuda_output)
    runtime = cuda_fixture(cuda_output)
    with pytest.raises(ValueError):
        handoff.validation_results(output, "unit-sha", cfg, expected_runtime=runtime)


def test_cuda_runtime_does_not_relax_failed_batch_threshold(cpu_evidence):
    cfg, output = cpu_evidence
    runtime = cuda_fixture(output)
    results, _ = handoff.validation_results(output, "unit-sha", cfg, expected_runtime=runtime)
    from dataclasses import replace

    result = replace(results[0], successes=16)
    assert handoff.make_controller(cfg, [result]).phase.value == "teacher_startup"
    changed = copy.deepcopy(runtime)
    changed["tf32"] = 0
    with pytest.raises(ValueError):
        handoff.validate_inference_runtime(changed)
