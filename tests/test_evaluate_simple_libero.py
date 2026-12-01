"""Checkpoint/source validation for the evaluation CLI; no simulator execution."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ssr_opd.policy import Student
from ssr_opd.simple_libero import FEATURE_FIELDS, FEATURE_SCHEMA, TASKS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_simple_libero.py"
spec = importlib.util.spec_from_file_location("evaluate_simple_libero_cli", SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.fixture
def candidate(tmp_path):
    std = [.01, .01, .01, .002, .002, .002]
    model = Student(len(FEATURE_FIELDS), 7, "samples", hidden=8, components=1,
                    gripper_mode="categorical", mean_initialization="zero",
                    feature_normalization="standardize", covariance_mode="fixed",
                    fixed_action_std=std)
    scales = np.array([.1 if "_minus_" in name or name.startswith("sin_") else 1.
                       for name in FEATURE_FIELDS], dtype=np.float32)
    model.input_normalizer.configure_fixed(
        np.zeros(len(FEATURE_FIELDS), np.float32), scales, feature_schema=FEATURE_SCHEMA,
    )
    state = dict(
        kind="controlled_privileged_state_libero_opd", model_spec=model.spec,
        model=model.state_dict(), input_calibration=model.input_normalizer.calibration_metadata,
        labels=128, updates=600, student_executed_training_moves=128,
        teacher_executed_training_moves=0,
        config=dict(feature_schema=FEATURE_SCHEMA, tasks=["reach_cream_cheese"],
                    task_contracts={"reach_cream_cheese": TASKS["reach_cream_cheese"]},
                    hidden=8, action_std=std, training_trials=list(range(10)),
                    validation_trials=list(range(10, 40)), test_trials=list(range(40, 50)), seed=7),
    )
    path = tmp_path / "checkpoint.pt"
    torch.save(state, path)
    hashes = {relative: cli.digest((cli.ROOT / relative).read_bytes())
              for relative in cli.TRAINING_SOURCES}
    (tmp_path / "source_hashes.json").write_text(json.dumps(hashes))
    return path, state


def test_checkpoint_load_is_exact_and_does_not_train_or_refit(candidate):
    path, saved = candidate
    student, teacher, state, payload, _ = cli.load_candidate(path, "reach_cream_cheese")
    assert payload == path.read_bytes() and state["updates"] == 600
    assert not student.training
    assert "separate_gripper_body" not in saved["model_spec"]
    assert "separate_gripper_body" not in saved["config"]
    assert student.separate_gripper_body is False
    assert all(torch.equal(value, saved["model"][key])
               for key, value in student.state_dict().items())
    assert teacher.manifest["arm_std"] == np.asarray(saved["config"]["action_std"],
                                                   dtype=np.float32).tolist()


def test_matching_separate_gripper_architecture_loads_exactly(candidate):
    path, saved = candidate
    model = Student(**saved["model_spec"], separate_gripper_body=True)
    model.input_normalizer.load_state_dict({
        key.removeprefix("input_normalizer."): value
        for key, value in saved["model"].items() if key.startswith("input_normalizer.")
    })
    saved["config"]["separate_gripper_body"] = True
    saved.update(model_spec=model.spec, model=model.state_dict())
    torch.save(saved, path)
    student, _, _, _, _ = cli.load_candidate(path, "reach_cream_cheese")
    assert student.separate_gripper_body is True
    assert all(torch.equal(value, saved["model"][key])
               for key, value in student.state_dict().items())
    metadata = cli.run(SimpleNamespace(
        checkpoint=path, task="reach_cream_cheese", output=path.parent / "not-created",
        max_macros=300, check_only=True, pear_root=None, simulator_python=None,
    ))
    assert metadata["model_spec"] == saved["model_spec"]
    assert metadata["model_spec"]["separate_gripper_body"] is True
    assert metadata["parameter_count"] == sum(p.numel() for p in student.parameters())


@pytest.mark.parametrize("config_flag,spec_flag", [
    (True, "missing"), ("missing", True), (False, True), (True, False),
    (1, True), (False, 0), (None, False),
])
def test_architecture_flag_mismatch_or_nonboolean_is_rejected(candidate, config_flag, spec_flag):
    path, saved = candidate
    for target, flag in ((saved["config"], config_flag), (saved["model_spec"], spec_flag)):
        if flag != "missing":
            target["separate_gripper_body"] = flag
    torch.save(saved, path)
    with pytest.raises(ValueError, match="separate_gripper_body model/config mismatch"):
        cli.load_candidate(path, "reach_cream_cheese")


@pytest.mark.parametrize("change", ["task", "feature_schema", "split", "teacher_moves",
                                    "label_count", "calibration", "unfitted", "nonfinite"])
def test_incompatible_candidate_rejected_before_simulator(candidate, change):
    path, state = candidate
    if change == "task":
        state["config"]["task_contracts"]["reach_cream_cheese"] = {}
    elif change == "feature_schema":
        state["config"]["feature_schema"] = "old-schema"
    elif change == "split":
        state["config"]["training_trials"].append(40)
    elif change == "teacher_moves":
        state["teacher_executed_training_moves"] = 1
    elif change == "label_count":
        state["labels"] = 129
    elif change == "calibration":
        state["model"]["input_normalizer.scale"][0] = .001
    elif change == "unfitted":
        state["model"]["input_normalizer.fitted"].fill_(False)
    else:
        state["model"]["input_normalizer.mean"][0] = float("nan")
    torch.save(state, path)
    with pytest.raises(ValueError):
        cli.load_candidate(path, "reach_cream_cheese")


def test_changed_environment_or_teacher_source_rejected(candidate):
    path, _ = candidate
    manifest = path.parent / "source_hashes.json"
    hashes = json.loads(manifest.read_text())
    hashes["src/ssr_opd/simple_libero.py"] = "0" * 64
    manifest.write_text(json.dumps(hashes))
    with pytest.raises(ValueError, match="Training source changed.*simple_libero"):
        cli.load_candidate(path, "reach_cream_cheese")


def test_check_only_cannot_create_output_or_environment(candidate, monkeypatch, tmp_path):
    path, state = candidate
    monkeypatch.setattr(cli, "SimpleLibero", lambda *a, **k: pytest.fail("No simulator allowed"))
    output = tmp_path / "not-created"
    metadata = cli.run(SimpleNamespace(
        checkpoint=path, task="reach_cream_cheese", output=output, max_macros=220,
        check_only=True, pear_root=None, simulator_python=None,
    ))
    assert metadata["additional_training_updates"] == metadata["additional_training_labels"] == 0
    assert metadata["native_libero_task_score"] is False
    assert metadata["model_spec"] == state["model_spec"]
    assert metadata["parameter_count"] == sum(
        parameter.numel() for parameter in Student(**state["model_spec"]).parameters()
    )
    assert not output.exists()


def test_run_preserves_checkpoint_sources_and_latest_test_guard(candidate, monkeypatch, tmp_path):
    path, _ = candidate
    pear = tmp_path / "pear"
    for relative in ("pear/envs/libero/env.py", "pear/envs/libero/controller.py",
                     "pear/agent_loop/protocol.py"):
        source = pear / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("unit-test source fixture\n")

    def evaluate(factory, student, teacher, **kwargs):
        assert kwargs["config"].evaluate_tests_when_unqualified is False
        assert kwargs["checkpoint_sha256"] == cli.digest(path.read_bytes())
        return dict(qualification=dict(student_primary=False), test_evaluation_performed=False,
                    nominal=None, challenge=None)

    monkeypatch.setattr(cli, "evaluate_simple_handoff", evaluate)
    monkeypatch.setattr(cli, "SimpleLibero", lambda *a, **k: pytest.fail("No simulator allowed"))
    output = tmp_path / "evaluation"
    result = cli.run(SimpleNamespace(
        checkpoint=path, task="reach_cream_cheese", output=output, max_macros=220,
        check_only=False, pear_root=pear, simulator_python="not-executed",
    ))
    assert result["test_evaluation_performed"] is False
    assert (output / "evaluated_checkpoint.pt").read_bytes() == path.read_bytes()
    hashes = json.loads((output / "source_hashes.json").read_text())
    assert hashes == {relative: cli.digest((output / "source_snapshot" / relative).read_bytes())
                      for relative in hashes}
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["inherited_updates"] == 600 and metadata["additional_training_updates"] == 0
    assert json.loads((output / "progress.json").read_text())["stage"] == "complete"
