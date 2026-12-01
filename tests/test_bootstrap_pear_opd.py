"""Synthetic correction-loop checks; no live teacher, model assets, or simulator."""

import copy
import importlib.util
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch
from test_bootstrap_pear_student import FakeEncoder, bootstrap
from test_bootstrap_pear_student import setup as setup
from test_transition_history import Counter
from test_transition_history import robot as robot

from ssr_opd.execution_history import ExecutionLedger
from ssr_opd.observation_archive import load_labeled_observation
from ssr_opd.pear import PearTeacher, encode_action
from ssr_opd.teacher_protocol import context_kwargs, sampling_kwargs

SPEC = importlib.util.spec_from_file_location(
    "bootstrap_pear_opd", Path(__file__).parents[1] / "scripts/bootstrap_pear_opd.py",
)
opd = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(opd)


@pytest.fixture
def plumbing(setup, robot, monkeypatch, tmp_path):
    cfg, _, calls, cache = setup
    parent = bootstrap.train(cache, tmp_path / "parent", updates=2, semantic_gain=.05)
    events, requests, faults = [], [], {}

    def parent_loader(parent_path, frozen_root, timeout=120):
        student, config, state, digest = bootstrap.load_run(parent_path)
        data = torch.load(parent / "training-data.pt", weights_only=True)
        provenance = dict(source_model_id="unit-pear", source_revision="unit-revision",
                          source_precision="BF16")
        state["demonstration_provenance"].update(provenance)
        data["demonstration_provenance"].update(provenance)
        return student, config, state, data, dict(
            parent=str(parent), parent_source_root=str(tmp_path / "frozen"),
            parent_snapshot_sha256="unit-snapshot",
            parent_binding=json.loads((parent / "integrity.json").read_text()),
            source_sha256=opd.source_hashes(), parent_configured_teacher_protocol={"unit": "old"},
        )

    monkeypatch.setattr(opd, "load_parent", parent_loader)
    monkeypatch.setattr(opd.bootstrap, "make_encoder", lambda config: FakeEncoder(calls))
    robot.action_contract = "upstream"
    robot._execution_history = ExecutionLedger(allow_unbounded_actions=True)
    original_rpc = robot._rpc

    def rpc(request):
        if request["command"] == "step":
            events.append("student_step")
            if faults.get("step"):
                raise RuntimeError("unconfirmed native execution")
        return original_rpc(request)

    robot._rpc = rpc
    robot.close = lambda: events.append("env_closed")
    monkeypatch.setattr(opd, "make_environment", lambda config, encoder, output:
                        opd.bootstrap.online_helpers().DiagnosticEnvironment(
                            robot, encoder, output / "videos"))
    counter = Counter()
    counter.manifest = dict(counter.manifest, model_id="unit-pear", revision="unit-revision")

    def request_handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [dict(
                id=cfg.teacher_model, root="unit-pear", max_model_len=65536,
            )]})
        events.append("teacher_query")
        payload = json.loads(request.content)
        requests.append(payload)
        choices = []
        for index in range(payload["n"]):
            action = np.asarray([.15 + .05 * index, 0, 0, 0, 0, 0, -1.], dtype=np.float32)
            text = "<think>unit reasoning</think>```json\n" + json.dumps(
                encode_action(action, clip=False)) + "\n```"
            if faults.get("parse") and index == 1:
                text = "no valid action"
            choices.append(dict(index=index,
                                finish_reason="length" if faults.get("truncated") else "stop",
                                message=dict(content=text)))
        if faults.get("count"):
            choices.pop()
        return httpx.Response(200, json=dict(id=f"unit-{len(requests)}", model=cfg.teacher_model,
                                            choices=choices))

    def teacher_factory(config):
        args = context_kwargs(config)
        args["prompt_budget"] = counter
        return PearTeacher(
            config.teacher_url, config.teacher_model, config.pear_root, samples=2,
            temperature=config.teacher_temperature, max_tokens=config.teacher_max_tokens,
            reasoning_effort=config.teacher_reasoning_effort,
            control_contract=config.teacher_control_contract,
            transport=httpx.MockTransport(request_handler), **sampling_kwargs(config), **args,
        )

    monkeypatch.setattr(opd, "make_teacher", teacher_factory)
    return parent, cfg, events, requests, faults, parent_loader


def test_unique_state_objective_does_not_duplicate_demonstrations():
    class Distribution:
        def log_prob(self, value):
            return -value[..., 0]

    class Student:
        def distribution(self, features):
            return Distribution()

    data = dict(features=torch.zeros(8, 2), actions=torch.zeros(8, 7))
    data["actions"][:, 0] = 1
    samples = torch.zeros(2, 7)
    samples[:, 0] = torch.tensor([2., 6.])
    rows = [dict(features=torch.zeros(2), samples=samples)]
    # Eight demo states each contribute 1, one K2 state contributes mean(2,6)=4.
    assert opd.state_mean_nll(Student(), data, rows).item() == pytest.approx(12 / 9)


def test_real_mixture_objective_matches_explicit_per_state_gradient(plumbing):
    parent, _, _, _, _, loader = plumbing
    student, _, _, data, _ = loader(parent, "unused")
    rows = [dict(features=data["features"][i].clone(), samples=torch.stack(
        [data["actions"][i], data["actions"][i] + torch.tensor([.1, 0, 0, 0, 0, 0, 0])],
    )) for i in range(3)]
    measured = opd.state_mean_nll(student, data, rows)
    reference = [-student.distribution(data["features"][i:i+1]).log_prob(
        data["actions"][i:i+1]).squeeze(0)
                 for i in range(8)]
    reference += [-student.distribution(row["features"].unsqueeze(0)).log_prob(
        row["samples"].unsqueeze(1)).mean()
                  for row in rows]
    expected = torch.stack(reference).mean()
    assert measured.item() == pytest.approx(expected.item(), abs=1e-5)
    actual_gradient = torch.autograd.grad(measured, tuple(student.parameters()), retain_graph=True)
    expected_gradient = torch.autograd.grad(expected, tuple(student.parameters()))
    for actual, wanted in zip(actual_gradient, expected_gradient, strict=True):
        torch.testing.assert_close(actual, wanted, rtol=1e-4, atol=1e-5)


def test_student_executes_before_query_and_updates_only_between_batches(plumbing, tmp_path):
    parent, _, events, requests, _, _ = plumbing
    output = opd.run(parent, "unused", tmp_path / "opd", labels=5, updates_per_batch=2)
    summary = json.loads((output / "summary.json").read_text())
    trace = json.loads((output / "trace.json").read_text())
    assert events[:-1] == ["student_step", "teacher_query"] * 5
    assert summary["completed"] and summary["updates"] == 4
    assert summary["new_labels"] == summary["teacher_queries"] == 5
    assert summary["total_unique_labels"] == 13
    assert summary["validated_teacher_sample_actions"] == 10
    assert summary["teacher_executed_actions"] == 0
    assert [row["policy_version"] for row in trace] == [0, 0, 0, 0, 2]
    assert all(row["action_selection"] == "deterministic" for row in trace)
    assert all(request["n"] == 2 for request in requests)
    initial = torch.load(output / "initial/checkpoint.pt", weights_only=True)
    before = torch.load(parent / "checkpoint.pt", weights_only=True)
    final = torch.load(output / "batch-002/checkpoint.pt", weights_only=True)
    assert initial["optimizer"]["state"] == {}
    assert initial["semantic_gain"] == final["semantic_gain"] == .05
    assert initial["input_calibration"] == final["input_calibration"] == before["input_calibration"]
    for key, value in before["model"].items():
        assert torch.equal(initial["model"][key], value)
    for key in ("input_normalizer.mean", "input_normalizer.scale", "fixed_action_std"):
        assert torch.equal(final["model"][key], before["model"][key])
    for index, row in enumerate(trace):
        observation, target, metadata = load_labeled_observation(
            output / "archive", row["uid"], require_teacher_evidence=True,
        )
        assert target.values.shape == (2, 7)
        assert not np.array_equal(target.values[0], target.values[1])
        assert metadata["behavior"] == "student" and metadata["teacher_samples"] == 2
        assert observation.context["native_steps"] == index * 7
    student, _, loaded, _ = opd.load_batch(output, "batch-002", opd.Deadline(120))
    assert loaded["updates"] == 4
    assert student.input_normalizer.calibration_metadata["production_calibration_eligible"] is False


@pytest.mark.parametrize("fault,match", [("parse", "fenced JSON"), ("count", "sample count"),
                                       ("truncated", "truncated")])
def test_any_bad_sample_stops_without_retry_and_preserves_response(plumbing, tmp_path,
                                                                 fault, match):
    parent, _, events, requests, faults, _ = plumbing
    faults[fault] = True
    output = tmp_path / "broken"
    with pytest.raises(ValueError, match=match):
        opd.run(parent, "unused", output, labels=4, updates_per_batch=2)
    assert events == ["student_step", "teacher_query", "env_closed"]
    assert len(requests) == 1
    assert (output / "label-000/response.txt").is_file()
    assert (output / "label-000/features.pt").is_file()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["teacher_queries"] == summary["student_executed_actions"] == 1
    assert summary["new_labels"] == summary["updates"] == 0
    assert not summary["completed"]
    assert opd.verify_binding(output / "interrupted")


def test_unconfirmed_execution_never_queries_teacher(plumbing, tmp_path):
    parent, _, events, requests, faults, _ = plumbing
    faults["step"] = True
    with pytest.raises(RuntimeError, match="unconfirmed"):
        opd.run(parent, "unused", tmp_path / "broken", labels=1, updates_per_batch=1)
    assert requests == [] and events == ["student_step", "env_closed"]
    trace = json.loads((tmp_path / "broken/trace.json").read_text())
    assert trace[0]["execution_status"] == "submitted_awaiting_confirmation"


def test_frozen_evaluation_does_not_call_teacher_or_update_weights(plumbing, monkeypatch, tmp_path):
    parent, _, _, requests, _, _ = plumbing
    run = opd.run(parent, "unused", tmp_path / "opd", labels=1, updates_per_batch=1)
    monkeypatch.setattr(opd, "make_teacher", lambda config: pytest.fail("No teacher at evaluation"))
    before = copy.deepcopy(requests)
    output = opd.evaluate(run, "batch-001", tmp_path / "evaluation", max_actions=1)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["new_teacher_queries"] == summary["optimizer_updates"] == 0
    assert summary["weights_unchanged"] and summary["source_unchanged"]
    assert summary["episodes"][0]["truncated"] and requests == before
    assert not summary["qualification_evidence"]


@pytest.mark.parametrize("field,value", [("labels", 17), ("labels", True),
                                         ("updates_per_batch", 101), ("wall_seconds", 1201)])
def test_limits_reject_before_parent_loading(monkeypatch, tmp_path, field, value):
    monkeypatch.setattr(opd, "load_parent", lambda *a, **k: pytest.fail("No parent load"))
    with pytest.raises(ValueError):
        opd.run("none", "none", tmp_path / "none", **{field: value})
    assert not (tmp_path / "none").exists()


@pytest.mark.parametrize("field,value", [("student_covariance_mode", "learned"),
                                         ("train_trials", [0, 10]), ("teacher_samples", 8)])
def test_override_allowlist_cannot_change_student_or_training_scope(setup, field, value):
    cfg, *_ = setup
    with pytest.raises(ValueError, match="Only reviewed teacher"):
        opd.live_config(cfg, {field: value})


def test_frozen_source_and_kernel_migration_checks(monkeypatch, tmp_path):
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    kernel, allowed = "src/ssr_opd/policy.py", "src/ssr_opd/teacher_protocol.py"
    old = {}
    for name in (kernel, allowed):
        path = frozen / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original")
        old[name] = bootstrap.sha256(path)
    (frozen / "snapshot-manifest.json").write_text(json.dumps(dict(files=old)))
    current = {**old, allowed: "new-protocol", "scripts/bootstrap_pear_opd.py": "new-runner"}
    monkeypatch.setattr(opd, "source_hashes", lambda: current)
    result = opd.verify_source_migration(frozen)
    assert set(result["changed_files"]) == {allowed}
    current[kernel] = "changed-model"
    with pytest.raises(ValueError, match="Unreviewed runtime/kernel"):
        opd.verify_source_migration(frozen)
    current[kernel] = old[kernel]
    (frozen / kernel).write_text("tampered frozen model")
    with pytest.raises(ValueError, match="Frozen parent source checksum"):
        opd.verify_source_migration(frozen)


def test_parent_artifact_tamper_rejected_before_frozen_validator(setup, monkeypatch, tmp_path):
    *_, cache = setup
    parent = bootstrap.train(cache, tmp_path / "parent", updates=1)
    with (parent / "checkpoint.pt").open("ab") as stream:
        stream.write(b"tampered")
    monkeypatch.setattr(opd, "verify_source_migration", lambda root: {})
    monkeypatch.setattr(opd, "frozen_parent_validation",
                        lambda *args: pytest.fail("Do not run invalid parent"))
    with pytest.raises(ValueError, match="artifact checksum"):
        opd.load_parent(parent, "none")


def test_batch_normalizer_tamper_rejected_even_when_rebound(plumbing, tmp_path):
    parent, *_ = plumbing
    output = opd.run(parent, "unused", tmp_path / "opd", labels=1, updates_per_batch=1)
    directory = output / "batch-001"
    state = torch.load(directory / "checkpoint.pt", weights_only=True)
    state["model"]["input_normalizer.scale"][0] += 1
    torch.save(state, directory / "checkpoint.pt")
    (directory / "integrity.json").unlink()
    opd.bind_files(directory)
    with pytest.raises(ValueError, match="calibration/gain/covariance"):
        opd.load_batch(output, "batch-001", opd.Deadline(120))


def test_deadline_before_query_keeps_executed_state_without_retry(plumbing, monkeypatch, tmp_path):
    parent, _, events, requests, _, _ = plumbing

    def remaining(self):
        if "student_step" in events:
            raise TimeoutError("unit deadline reached")
        return 100

    monkeypatch.setattr(opd.Deadline, "remaining", remaining)
    with pytest.raises(TimeoutError, match="deadline"):
        opd.run(parent, "unused", tmp_path / "timeout", labels=4, updates_per_batch=2)
    summary = json.loads((tmp_path / "timeout/summary.json").read_text())
    assert summary["student_executed_actions"] == 1
    assert summary["teacher_queries"] == summary["new_labels"] == summary["updates"] == 0
    assert requests == []
    assert opd.verify_binding(tmp_path / "timeout/interrupted")


def test_completed_batch_survives_interruption_during_next_collection(plumbing, monkeypatch,
                                                                     tmp_path):
    parent, _, _, _, _, _ = plumbing
    original = opd.make_teacher

    def make_teacher(config):
        teacher = original(config)
        build = teacher.build_payload
        calls = 0

        def payload(observation, samples):
            nonlocal calls
            calls += 1
            if calls == 5:
                raise RuntimeError("interrupted next batch")
            return build(observation, samples)

        teacher.build_payload = payload
        return teacher

    monkeypatch.setattr(opd, "make_teacher", make_teacher)
    output = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="next batch"):
        opd.run(parent, "unused", output, labels=8, updates_per_batch=2)
    assert opd.verify_binding(output / "batch-001")
    _, _, state, _ = opd.load_batch(output, "batch-001", opd.Deadline(120))
    assert state["updates"] == 2 and state["new_labels"] == 4
    assert opd.verify_binding(output / "interrupted")


def test_frozen_validator_uses_isolated_cpu_environment_and_original_sources(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "src/ssr_opd").mkdir(parents=True)
    (tmp_path / "src/ssr_opd/__init__.py").write_text("")
    (tmp_path / "src/ssr_opd/teacher_protocol.py").write_text(
        "def configured_manifest(config, require_explicit):\n"
        "    assert require_explicit\n    return {'frozen_protocol': True}\n",
    )
    (tmp_path / "scripts/bootstrap_pear_student.py").write_text(
        "import os\ndef load_run(path):\n"
        "    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
        "    assert os.environ['HF_HUB_OFFLINE'] == '1'\n"
        "    assert path == 'unit-parent'\n"
        "    return None, None, dict(source_sha256={}, input_calibration={'gain':.05}, "
        "model_spec={}), 'unit-hash'\n",
    )
    result = opd.frozen_parent_validation("unit-parent", tmp_path, timeout=10)
    assert result["checkpoint_sha256"] == "unit-hash"
    assert result["input_calibration"]["gain"] == .05
    assert result["parent_configured_teacher_protocol"] == {"frozen_protocol": True}


def test_cli_watchdog_kills_entire_worker_group(monkeypatch, tmp_path):
    class Worker:
        pid = 12345

        def wait(self, timeout=None):
            if timeout:
                raise opd.subprocess.TimeoutExpired("unit worker", timeout)
            return -9

    output = tmp_path / "output"
    output.mkdir()
    commands, killed = [], []

    def spawn(command, **kwargs):
        commands.append((command, kwargs))
        return Worker()

    monkeypatch.setattr(opd.subprocess, "Popen", spawn)
    monkeypatch.setattr(opd.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(opd.sys, "argv", ["bootstrap_pear_opd.py", "train", "--parent", "x",
                                       "--parent-source-root", "x", "--output", str(output),
                                       "--parent-checkpoint-sha256", "0" * 64,
                                       "--wall-seconds", "30"])
    with pytest.raises(SystemExit, match="Hard wall deadline"):
        opd.main()
    assert commands[0][1]["start_new_session"] is True
    assert commands[0][0][-1] == "--worker"
    assert killed == [(12345, opd.signal.SIGKILL)]
    assert json.loads((output / "watchdog-timeout.json").read_text())["process_group_killed"]


@pytest.mark.parametrize("trials", [(10,), (40,), (0, 10), (), (0, 0), (0, 1, 2, 3), (True,)])
def test_collection_rejects_non_training_or_ambiguous_start_plan(plumbing, monkeypatch,
                                                                tmp_path, trials):
    parent, *_ = plumbing
    monkeypatch.setattr(opd.bootstrap, "make_encoder", lambda _: pytest.fail("No encoder load"))
    with pytest.raises(ValueError, match="distinct TRAIN starts"):
        opd.run(parent, "unused", tmp_path / "forbidden", trial_ids=trials)
    assert not (tmp_path / "forbidden").exists()


def test_collection_cycles_actual_training_starts_and_preserves_calibration(plumbing, robot,
                                                                          tmp_path):
    parent, _, _, _, _, _ = plumbing
    original = robot._rpc

    def shorter_episode(request):
        result = original(request)
        result["native_step_limit"] = 14
        result["done"] = result["native_steps"] >= 14
        return result

    robot._rpc = shorter_episode
    output = opd.run(parent, "unused", tmp_path / "train12", labels=5, updates_per_batch=1,
                     trial_ids=(1, 2))
    reset_trials = [request["trial_id"] for request in robot.requests
                    if request["command"] == "reset"]
    assert reset_trials == [1, 2, 1]
    trace = json.loads((output / "trace.json").read_text())
    assert [row["trial_id"] for row in trace] == [1, 1, 2, 2, 1]
    student, _, state, _ = opd.load_batch(output, "batch-002", opd.Deadline(120))
    assert state["provenance"]["planned_trial_ids"] == [1, 2]
    assert state["input_calibration"]["training_trial_ids"] == [0]
    assert student.input_normalizer.calibration_metadata["production_calibration_eligible"] is False
    for trial, row in zip([1, 1, 2, 2, 1], trace, strict=True):
        _, _, metadata = load_labeled_observation(output / "archive", row["uid"],
                                                  require_teacher_evidence=True)
        assert metadata["trial_id"] == trial and metadata["behavior"] == "student"
    assert state["new_labels"] == 5 and state["updates"] == 2


def test_batch_rejects_rebound_plan_that_disagrees_with_collected_trial(plumbing, tmp_path):
    parent, *_ = plumbing
    output = opd.run(parent, "unused", tmp_path / "train1", labels=1, updates_per_batch=1,
                     trial_ids=(1,))
    directory = output / "batch-001"
    state = torch.load(directory / "checkpoint.pt", weights_only=True)
    state["provenance"]["planned_trial_ids"] = [0]
    state["provenance"]["training_trial_ids"] = [0]
    torch.save(state, directory / "checkpoint.pt")
    (directory / "integrity.json").unlink()
    opd.bind_files(directory)
    with pytest.raises(ValueError, match="student-owned HTTP archive"):
        opd.load_batch(output, "batch-001", opd.Deadline(120))


def test_legacy_missing_trial_plan_defaults_to_train0(plumbing, tmp_path):
    parent, *_ = plumbing
    output = opd.run(parent, "unused", tmp_path / "legacy", labels=1, updates_per_batch=1)
    directory = output / "batch-001"
    state = torch.load(directory / "checkpoint.pt", weights_only=True)
    del state["provenance"]["planned_trial_ids"]
    torch.save(state, directory / "checkpoint.pt")
    (directory / "integrity.json").unlink()
    opd.bind_files(directory)
    _, _, loaded, _ = opd.load_batch(output, "batch-001", opd.Deadline(120))
    assert loaded["new_labels"] == 1
    assert loaded["input_calibration"]["training_trial_ids"] == [0]


@pytest.mark.parametrize("trials", [(10,), (40,), (0, 0), (0, 1, 2, 3)])
def test_frozen_evaluation_rejects_validation_test_and_invalid_plans(plumbing, monkeypatch,
                                                                   tmp_path, trials):
    parent, *_ = plumbing
    output = opd.run(parent, "unused", tmp_path / "opd", labels=1, updates_per_batch=1)
    monkeypatch.setattr(opd.bootstrap, "make_encoder", lambda _: pytest.fail("No encoder load"))
    with pytest.raises(ValueError, match="distinct TRAIN starts"):
        opd.evaluate(output, "batch-001", tmp_path / "forbidden", trial_ids=trials)
    assert not (tmp_path / "forbidden").exists()


def test_separate_frozen_evaluation_uses_requested_training_controls(plumbing, robot,
                                                                  monkeypatch, tmp_path):
    parent, _, _, requests, _, _ = plumbing
    output = opd.run(parent, "unused", tmp_path / "train1", labels=1, updates_per_batch=1,
                     trial_ids=(1,))
    robot.requests.clear()
    monkeypatch.setattr(opd, "make_teacher", lambda _: pytest.fail("Evaluation has no teacher"))
    evaluation = opd.evaluate(output, "batch-001", tmp_path / "controls", max_actions=1,
                              trial_ids=(0, 1, 2))
    summary = json.loads((evaluation / "summary.json").read_text())
    assert summary["requested_episodes"] == 3
    assert [row["trial_id"] for row in summary["episodes"]] == [0, 1, 2]
    assert [r["trial_id"] for r in robot.requests if r["command"] == "reset"] == [0, 1, 2]
    assert len(requests) == 1 and summary["new_teacher_queries"] == 0
    assert summary["weights_unchanged"] and summary["optimizer_updates"] == 0
