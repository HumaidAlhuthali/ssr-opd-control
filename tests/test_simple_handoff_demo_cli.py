"""Synthetic artifact checks; the simulator and demo runner are never executed."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/demo_simple_libero_handoff.py"
spec = importlib.util.spec_from_file_location("simple_demo_cli", SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    tools = cli._checkpoint_tools()
    payload = b"synthetic test checkpoint; mocked loader, never torch.load"
    teacher = SimpleNamespace(manifest={"test_only": True})
    monkeypatch.setattr(tools, "load_candidate", lambda *args: (
        torch.nn.Linear(1, 1), teacher, dict(labels=128, updates=600, model_spec={}), payload, {},
    ))
    monkeypatch.setattr(cli, "_checkpoint_tools", lambda: tools)
    monkeypatch.setattr(cli, "qualified_controller", lambda *args, **kwargs: object())
    monkeypatch.setattr(cli, "SimpleLibero", lambda *a, **k: pytest.fail("No simulator allowed"))
    pear = tmp_path / "pear"
    paths = {str(p.relative_to(cli.ROOT)): p
             for p in (cli.ROOT / "src/ssr_opd").glob("*.py")}
    paths["scripts/evaluate_simple_libero.py"] = cli.ROOT / "scripts/evaluate_simple_libero.py"
    for name in ("pear/envs/libero/env.py", "pear/envs/libero/controller.py",
                 "pear/agent_loop/protocol.py"):
        path = pear / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic source fixture")
        paths["upstream/" + name] = path
    hashes = {name: tools.digest(path.read_bytes()) for name, path in paths.items()}
    report = dict(backend="native_libero", native_robotics_evidence=True,
                  checkpoint_sha256=tools.digest(payload), task_id="reach_cream_cheese",
                  evaluated_student_sha256="a" * 64)
    metadata = dict(checkpoint_sha256=tools.digest(payload), task="reach_cream_cheese",
                    teacher_manifest=teacher.manifest, evaluation_source_sha256=hashes,
                    pear_root=str(pear), simulator_python="not-executed")
    qualification = tmp_path / "qualification"
    qualification.mkdir()

    def write():
        tools.write_json(qualification / "evaluation.json", report)
        tools.write_json(qualification / "metadata.json", metadata)
        tools.write_json(qualification / "source_hashes.json", hashes)

    write()
    args = SimpleNamespace(checkpoint=tmp_path / "unused.pt",
                           qualification=qualification / "evaluation.json",
                           task="reach_cream_cheese", output=tmp_path / "demo",
                           max_macros=300, record_video=False, check_only=True)
    return SimpleNamespace(args=args, report=report, metadata=metadata, hashes=hashes,
                           write=write, payload=payload)


def test_check_only_preserves_qualification_and_never_creates_environment(bundle, monkeypatch):
    monkeypatch.setattr(cli, "run_injected_risk_demo", lambda *a, **k: pytest.fail("No episode"))
    original = bundle.args.qualification.read_bytes()
    result = cli.run(bundle.args)
    assert result["trial_id"] == 0 and result["injected_risk_macro"] == 2
    assert result["heldout_starts_used"] == result["additional_training_updates"] == 0
    assert not bundle.args.output.exists()
    assert bundle.args.qualification.read_bytes() == original


def test_demo_output_copies_exact_inputs_and_records_no_training(bundle, monkeypatch):
    def fake_run(factory, student, teacher, report, **kwargs):
        assert kwargs["checkpoint_sha256"] == hashlib.sha256(bundle.payload).hexdigest()
        return dict(exercise_status="not_exercised", success=True)

    monkeypatch.setattr(cli, "run_injected_risk_demo", fake_run)
    bundle.args.check_only = False
    original = bundle.args.qualification.read_bytes()
    cli.run(bundle.args)
    output = bundle.args.output
    assert (output / "qualified_evidence/evaluation.json").read_bytes() == original
    assert (output / "evaluated_checkpoint.pt").read_bytes() == bundle.payload
    manifest = json.loads((output / "manifest.json").read_text())
    for name, digest in manifest["source_sha256"].items():
        saved = (output / "source_snapshot" / name).read_bytes()
        assert hashlib.sha256(saved).hexdigest() == digest
    assert manifest["additional_training_updates"] == manifest["heldout_starts_used"] == 0


@pytest.mark.parametrize("change", ["source", "missing_source", "teacher", "unit_backend",
                                    "source_path", "model_spec", "parameter_count"])
def test_mismatched_qualification_provenance_fails_before_execution(bundle, change):
    if change == "source":
        bundle.hashes["src/ssr_opd/handoff.py"] = "0" * 64
    elif change == "missing_source":
        bundle.hashes.pop("src/ssr_opd/types.py")
    elif change == "teacher":
        bundle.metadata["teacher_manifest"] = {"different_teacher": True}
    elif change == "unit_backend":
        bundle.report["backend"] = "unit_test"
    elif change == "model_spec":
        bundle.metadata["model_spec"] = {"separate_gripper_body": True}
    elif change == "parameter_count":
        bundle.metadata["parameter_count"] = 999
    else:
        bundle.hashes["../outside.py"] = "0" * 64
    bundle.write()
    with pytest.raises(ValueError):
        cli.run(bundle.args)
    assert not bundle.args.output.exists()


def test_concurrent_qualification_mutation_aborts_publication(bundle, monkeypatch):
    def fake_run(*args, **kwargs):
        bundle.args.qualification.write_text("{}")
        return dict(exercise_status="not_exercised", success=True)

    monkeypatch.setattr(cli, "run_injected_risk_demo", fake_run)
    bundle.args.check_only = False
    with pytest.raises(ValueError, match="changed during the demo"):
        cli.run(bundle.args)
    assert not (bundle.args.output / "demo.json").exists()
    assert json.loads((bundle.args.output / "progress.json").read_text())["stage"] == "failed"


def test_new_gripper_branch_requires_explicit_qualified_architecture_metadata(bundle, monkeypatch):
    tools = cli._checkpoint_tools()
    model_spec = {"separate_gripper_body": True}
    teacher = SimpleNamespace(manifest=bundle.metadata["teacher_manifest"])
    monkeypatch.setattr(tools, "load_candidate", lambda *args: (
        torch.nn.Linear(1, 1), teacher,
        dict(labels=128, updates=600, model_spec=model_spec), bundle.payload, {},
    ))
    with pytest.raises(ValueError, match="model specification or parameter count"):
        cli.run(bundle.args)
    bundle.metadata["model_spec"] = model_spec
    bundle.write()
    with pytest.raises(ValueError, match="model specification or parameter count"):
        cli.run(bundle.args)
    bundle.metadata["parameter_count"] = 2
    bundle.write()
    manifest = cli.run(bundle.args)
    assert manifest["model_spec"] == model_spec and manifest["parameter_count"] == 2
