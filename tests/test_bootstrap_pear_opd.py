"""Synthetic correction-loop checks; no live teacher, model assets, or simulator."""

import copy
import importlib.util
import json
import shutil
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
                id=cfg.teacher_model, root="unit-pear", max_model_len=65536, created=1,
                object="model", parent=None, owned_by="unit",
                permission=[dict(id="unit-permission", created=1, allow_sampling=True)],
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
            if faults.get("reasoning") and index == 0:
                choices[-1]["message"] = dict(content=None, reasoning=text)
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


@pytest.fixture
def continuation_plumbing(plumbing, monkeypatch, tmp_path):
    parent, *_ = plumbing
    run = opd.run(parent, "unused", tmp_path / "round1", labels=4, updates_per_batch=2)
    frozen = tmp_path / "opd-frozen"
    sources = opd.source_hashes()
    for name in sources:
        target = frozen / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(opd.ROOT / name, target)
    bootstrap.write_json(frozen / "snapshot-manifest.json", dict(files=sources))

    def frozen_validator(run_dir, checkpoint, frozen_root, timeout):
        # In-process unit seam only: real isolated dispatch is separately tested below.
        _, cfg, state, digest = opd.load_batch(run_dir, checkpoint, opd.Deadline(120))
        return dict(checkpoint_sha256=digest, config=cfg.to_dict(),
                    source_sha256=state["provenance"]["source_sha256"],
                    model_spec=state["model_spec"], encoder_manifest=state["encoder_manifest"],
                    input_calibration=state["input_calibration"])

    monkeypatch.setattr(opd, "frozen_opd_validation", frozen_validator)
    return run, frozen


def continue_unit(run, frozen, output, checkpoint="batch-001", **kwargs):
    return opd.run(
        None, None, output, labels=kwargs.pop("labels", 4),
        updates_per_batch=kwargs.pop("updates_per_batch", 2),
        continue_run=run, continue_checkpoint=checkpoint, continue_source_root=frozen,
        continue_checkpoint_sha256=bootstrap.sha256(run / checkpoint / "checkpoint.pt"), **kwargs,
    )


def test_continuation_preserves_replay_optimizer_rng_and_starts_fresh_training(
    continuation_plumbing, robot, monkeypatch, tmp_path,
):
    parent, frozen = continuation_plumbing
    original = torch.load(parent / "batch-001/checkpoint.pt", weights_only=True)
    prior_replay = torch.load(parent / "batch-001/data.pt", weights_only=True)
    monkeypatch.setattr(opd.bootstrap, "fit_student", lambda *a, **k: pytest.fail(
        "An existing actor must never be refitted through fresh warmstart gain helpers"))
    robot.requests.clear()
    output = continue_unit(parent, frozen, tmp_path / "round2", labels=5, trial_ids=(1,))
    initial = torch.load(output / "initial/checkpoint.pt", weights_only=True)
    final = torch.load(output / "batch-002/checkpoint.pt", weights_only=True)
    replay = torch.load(output / "batch-002/data.pt", weights_only=True)
    assert opd._same(initial["model"], original["model"])
    assert initial["input_calibration"] == original["input_calibration"]
    assert opd._same(initial["optimizer"], original["optimizer"])
    assert torch.equal(initial["rng_state"], original["rng_state"])
    assert opd._same(replay["demonstrations"], prior_replay["demonstrations"])
    assert opd._same(replay["corrections"][:4], prior_replay["corrections"])
    assert final["new_labels"] == 9 and final["total_labels"] == 17 and final["updates"] == 6
    assert final["continuation"]["round_counters"] == dict(
        new_labels=5, teacher_queries=5, student_executed_actions=5, updates=4)
    assert final["continuation"]["round_index"] == 2
    assert all(row["step"].item() == 6 for row in final["optimizer"]["state"].values())
    assert [r["trial_id"] for r in robot.requests if r["command"] == "reset"] == [1]
    trace = json.loads((output / "trace.json").read_text())
    assert [row["policy_version"] for row in trace] == [2, 2, 2, 2, 4]
    assert not set(row["uid"] for row in trace).intersection(
        row["uid"] for row in prior_replay["corrections"])
    _, _, loaded, _ = opd.load_batch(output, "batch-002", opd.Deadline(120))
    assert loaded["updates"] == 6
    _, _, loaded_initial, _ = opd.load_batch(output, "initial", opd.Deadline(120))
    assert loaded_initial["updates"] == 2
    summary = json.loads((output / "summary.json").read_text())
    assert summary["inherited_unique_labels"] == 12 and summary["total_unique_labels"] == 17


@pytest.mark.parametrize("fault", ["count", "uid", "optimizer", "teacher", "reset"])
def test_continuation_rebound_semantic_corruption_is_rejected(
    continuation_plumbing, tmp_path, fault,
):
    parent, frozen = continuation_plumbing
    output = continue_unit(parent, frozen, tmp_path / "round2")
    directory = output / "batch-001"
    state = torch.load(directory / "checkpoint.pt", weights_only=True)
    replay = torch.load(directory / "data.pt", weights_only=True)
    if fault == "count":
        state["continuation"]["lineage_counters"]["new_labels"] += 1
    elif fault == "uid":
        replay["corrections"][-1]["uid"] = replay["corrections"][0]["uid"]
    elif fault == "optimizer":
        next(iter(state["optimizer"]["state"].values()))["step"] += 1
    elif fault == "teacher":
        state["provenance"]["new_teacher_protocol"]["unit_wrong_protocol"] = True
    else:
        trace = json.loads((output / "trace.json").read_text())
        trace[0]["done"] = True
        (output / "trace.json").write_text(json.dumps(trace))
    torch.save(state, directory / "checkpoint.pt")
    torch.save(replay, directory / "data.pt")
    (directory / "integrity.json").unlink()
    opd.bind_files(directory)
    (output / "integrity.json").unlink()
    opd.bind_files(output)
    with pytest.raises(ValueError):
        opd.load_batch(output, "batch-001", opd.Deadline(120))


@pytest.mark.parametrize("fault", ["old_source", "old_archive", "new_kernel", "teacher_config"])
def test_continuation_rejects_source_archive_or_protocol_changes_before_collection(
    continuation_plumbing, plumbing, monkeypatch, tmp_path, fault,
):
    parent, frozen = continuation_plumbing
    _, _, _, requests, *_ = plumbing
    before = len(requests)
    kwargs = {}
    if fault == "old_source":
        (frozen / "src/ssr_opd/policy.py").write_text("changed")
    elif fault == "old_archive":
        next((parent / "archive/observations").glob("*.json")).write_text("changed")
    elif fault == "new_kernel":
        sources = opd.source_hashes()
        sources["src/ssr_opd/policy.py"] = "changed"
        monkeypatch.setattr(opd, "source_hashes", lambda: sources)
    else:
        kwargs["overrides"] = dict(teacher_temperature=.123)
    with pytest.raises(ValueError):
        continue_unit(parent, frozen, tmp_path / "forbidden", **kwargs)
    assert len(requests) == before and not (tmp_path / "forbidden").exists()


def test_continuation_twelve_invocation_ceiling_is_not_a_loop(
    continuation_plumbing, monkeypatch, tmp_path,
):
    parent, frozen = continuation_plumbing
    assert opd.MAX_ROUNDS == 12
    original = opd.load_opd_parent
    prior_round = 11

    def at_attempt_boundary(*args):
        values = original(*args)
        values[-1]["continuation_parent"]["round_index"] = prior_round
        return values

    monkeypatch.setattr(opd, "load_opd_parent", at_attempt_boundary)
    output = continue_unit(parent, frozen, tmp_path / "round12", labels=1, updates_per_batch=1)
    state = torch.load(output / "batch-001/checkpoint.pt", weights_only=True)
    assert state["continuation"]["round_index"] == 12
    assert state["continuation"]["round_counters"]["updates"] == 1
    prior_round = 12
    with pytest.raises(ValueError, match="twelve invocations"):
        continue_unit(parent, frozen, tmp_path / "round13", labels=1, updates_per_batch=1)
    assert not (tmp_path / "round13").exists()


@pytest.mark.parametrize("counter,value", [("new_labels", 56), ("updates", 1600)])
def test_more_attempts_do_not_relax_total_state_or_update_budgets(
    continuation_plumbing, monkeypatch, tmp_path, counter, value,
):
    parent, frozen = continuation_plumbing
    original = opd.load_opd_parent

    def bound_parent(*args):
        values = original(*args)
        values[-1]["continuation_parent"]["lineage_counters"][counter] = value
        return values

    monkeypatch.setattr(opd, "load_opd_parent", bound_parent)
    monkeypatch.setattr(opd, "make_teacher", lambda *a: pytest.fail("No teacher request"))
    output = tmp_path / "over-total-budget"
    with pytest.raises(ValueError, match="64 total states / 1600 updates"):
        continue_unit(parent, frozen, output, labels=1, updates_per_batch=1)
    assert not output.exists()


def test_frozen_opd_validator_executes_its_own_isolated_cpu_loader(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "scripts/bootstrap_pear_opd.py").write_text(
        "import os\n"
        "class Config:\n    def to_dict(self): return {'frozen_config':True}\n"
        "def Deadline(seconds): return seconds\n"
        "def load_batch(path, checkpoint, deadline):\n"
        "    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
        "    assert os.environ['HF_HUB_OFFLINE'] == '1'\n"
        "    assert path == 'unit-prior' and checkpoint == 'batch-001'\n"
        "    return None,Config(),dict(provenance={'source_sha256':{}},model_spec={},"
        "encoder_manifest={},input_calibration={'gain':.05}),'unit-hash'\n",
    )
    result = opd.frozen_opd_validation("unit-prior", "batch-001", tmp_path, 10)
    assert result["checkpoint_sha256"] == "unit-hash"
    assert result["config"] == {"frozen_config": True}


def test_interrupted_pending_replay_is_fitted_before_fixed_student_prefix(
    continuation_plumbing, plumbing, robot, monkeypatch, tmp_path,
):
    _, frozen = continuation_plumbing
    warmstart, *_ = plumbing
    control = opd.bootstrap.online_helpers().control
    original = control.request_actions
    calls = 0

    def timeout_eighth(*args):
        nonlocal calls
        calls += 1
        result = original(*args)
        if calls == 8:
            raise TimeoutError("unit response arrived after work deadline")
        return result

    interrupted = tmp_path / "seven-state-parent"
    with monkeypatch.context() as patch:
        patch.setattr(control, "request_actions", timeout_eighth)
        with pytest.raises(TimeoutError):
            opd.run(warmstart, "unused", interrupted, labels=8, updates_per_batch=2)
    old = torch.load(interrupted / "interrupted/checkpoint.pt", weights_only=True)
    old_replay = torch.load(interrupted / "interrupted/data.pt", weights_only=True)
    assert old["new_labels"] == 7 and old["updates"] == 2 and old["teacher_queries"] == 8
    robot.requests.clear()
    output = continue_unit(interrupted, frozen, tmp_path / "recovered", checkpoint="interrupted",
                           labels=4, replay_updates=2, label_start_action=3, trial_ids=(1,))
    fitted = torch.load(output / "replay-000/checkpoint.pt", weights_only=True)
    final = torch.load(output / "batch-001/checkpoint.pt", weights_only=True)
    replay = torch.load(output / "batch-001/data.pt", weights_only=True)
    assert fitted["updates"] == 4 and fitted["new_labels"] == 7
    assert not opd._same(fitted["model"], old["model"])
    assert opd._same(replay["corrections"][:7], old_replay["corrections"])
    assert final["new_labels"] == 11 and final["total_labels"] == 19 and final["updates"] == 6
    assert final["continuation"]["round_counters"] == dict(
        new_labels=4, teacher_queries=4, student_executed_actions=7, updates=4)
    prefix = json.loads((output / "prefix-trace.json").read_text())
    labels = json.loads((output / "trace.json").read_text())
    assert len(prefix) == 3 and all(not row["teacher_query_started"] for row in prefix)
    assert [row["uid"].rsplit(":step-", 1)[1] for row in labels] == ["3", "4", "5", "6"]
    assert {row["policy_version"] for row in [*prefix, *labels]} == {4}
    assert [r["trial_id"] for r in robot.requests if r["command"] == "reset"] == [1]
    opd.load_batch(output, "replay-000", opd.Deadline(120))
    opd.load_batch(output, "batch-001", opd.Deadline(120))


def test_targeted_episode_termination_fits_short_batch_without_reset(
    continuation_plumbing, robot, tmp_path,
):
    parent, frozen = continuation_plumbing
    original = robot._rpc

    def shorter(request):
        result = original(request)
        result["native_step_limit"] = 42
        result["done"] = result["native_steps"] >= 42
        return result

    robot._rpc = shorter
    robot.requests.clear()
    output = continue_unit(parent, frozen, tmp_path / "short-window", labels=4,
                           replay_updates=2, label_start_action=3, trial_ids=(1,))
    summary = json.loads((output / "summary.json").read_text())
    assert not summary["completed"] and summary["targeted_episode_ended"]
    assert summary["label_budget_shortfall"] == 1
    assert summary["round_counters"] == dict(new_labels=3, teacher_queries=3,
                                              student_executed_actions=6, updates=4)
    assert [r["trial_id"] for r in robot.requests if r["command"] == "reset"] == [1]
    opd.load_batch(output, "batch-001", opd.Deadline(120))


def test_terminal_prefix_requests_no_labels_and_keeps_replay_checkpoint(
    continuation_plumbing, plumbing, robot, tmp_path,
):
    parent, frozen = continuation_plumbing
    _, _, _, requests, *_ = plumbing
    original, queries_before = robot._rpc, len(requests)

    def shorter(request):
        result = original(request)
        result["native_step_limit"] = 14
        result["done"] = result["native_steps"] >= 14
        return result

    robot._rpc = shorter
    output = tmp_path / "terminal-prefix"
    with pytest.raises(ValueError, match="prefix reached native termination"):
        continue_unit(parent, frozen, output, replay_updates=2, label_start_action=3)
    assert len(requests) == queries_before
    summary = json.loads((output / "summary.json").read_text())
    assert summary["round_counters"]["new_labels"] == 0
    _, _, fitted, _ = opd.load_batch(output, "replay-000", opd.Deadline(120))
    assert fitted["updates"] == 4
    opd.load_batch(output, "interrupted", opd.Deadline(120))


@pytest.mark.parametrize("kwargs", [dict(replay_updates=101), dict(label_start_action=9),
                                   dict(labels=16, updates_per_batch=100, replay_updates=1)])
def test_prefix_and_replay_budget_limits_reject_before_parent_load(
    continuation_plumbing, monkeypatch, tmp_path, kwargs,
):
    parent, frozen = continuation_plumbing
    monkeypatch.setattr(opd, "load_opd_parent", lambda *args: pytest.fail("no parent loading"))
    with pytest.raises(ValueError):
        continue_unit(parent, frozen, tmp_path / "forbidden", **kwargs)


def test_maximum_prefix_and_label_budget_counts_24_actions(continuation_plumbing, tmp_path):
    parent, frozen = continuation_plumbing
    output = continue_unit(parent, frozen, tmp_path / "maximum", labels=16,
                           label_start_action=8, updates_per_batch=1)
    _, _, state, _ = opd.load_batch(output, "batch-004", opd.Deadline(120))
    assert state["continuation"]["round_counters"]["student_executed_actions"] == 24
    assert state["continuation"]["round_counters"]["teacher_queries"] == 16


@pytest.mark.parametrize("change", ["timestamps", "root", "id", "context", "ownership",
                                    "permission", "unknown"])
def test_continuation_model_discovery_ignores_only_ephemeral_fields(
    continuation_plumbing, monkeypatch, tmp_path, change,
):
    parent, frozen = continuation_plumbing
    original = opd.make_teacher

    def factory(config):
        teacher = original(config)
        health = teacher.healthcheck

        def check():
            health()
            teacher.manifest["created"] = 2
            teacher.manifest["permission"][0].update(id="new-process-id", created=2)
            if change == "root":
                teacher.manifest["root"] = "different-weights"
            elif change == "id":
                teacher.manifest["id"] = "different-alias"
            elif change == "context":
                teacher.manifest["max_model_len"] = 12345
            elif change == "ownership":
                teacher.manifest["owned_by"] = "someone-else"
            elif change == "permission":
                teacher.manifest["permission"][0]["allow_sampling"] = False
            elif change == "unknown":
                teacher.manifest["new_unknown_setting"] = "must-not-be-ignored"

        teacher.healthcheck = check
        return teacher

    monkeypatch.setattr(opd, "make_teacher", factory)
    output = tmp_path / "discovery"
    if change != "timestamps":
        with pytest.raises(ValueError, match="protocol/server"):
            continue_unit(parent, frozen, output, labels=1, updates_per_batch=1)
        assert not (output / "trace.json").exists()
        return
    continue_unit(parent, frozen, output, labels=1, updates_per_batch=1)
    _, _, state, _ = opd.load_batch(output, "batch-001", opd.Deadline(120))
    provenance = state["provenance"]
    old = provenance["continuation_parent"]["teacher_server"]
    new = provenance["teacher_server_manifest"]
    assert old["created"] == 1 and new["created"] == 2 and old != new
    assert old["permission"][0]["id"] != new["permission"][0]["id"]
    assert provenance["teacher_server_identity"] == opd.stable_discovery(old)


def test_reasoning_response_live_loop_and_archive_keep_every_k2_sample(plumbing, tmp_path):
    from ssr_opd.pear import PEAR_ACTION_PARSING_VERSION

    parent, _, _, requests, faults, _ = plumbing
    faults["reasoning"] = True
    output = opd.run(parent, "unused", tmp_path / "reasoning", labels=1, updates_per_batch=1)
    _, _, state, _ = opd.load_batch(output, "batch-001", opd.Deadline(120))
    replay = torch.load(output / "batch-001/data.pt", weights_only=True)
    row = replay["corrections"][0]
    assert len(requests) == state["teacher_queries"] == state["new_labels"] == 1
    assert row["samples"].shape == (2, 7)
    np.testing.assert_allclose(row["samples"][:, 0], [.15, .2])
    records = list((output / "archive/observations").glob("*.json"))
    assert len(records) == 1
    proof = json.loads(records[0].read_text())["teacher_evidence"]
    assert proof["action_parsing"] == dict(version=PEAR_ACTION_PARSING_VERSION,
                                           choice_sources=["reasoning", "content"])
    assert (output / "archive" / proof["response"]["path"]).read_bytes() == (
        output / "label-000/response.txt"
    ).read_bytes()
    parsed = json.loads((output / "label-000/action-parsing.json").read_text())
    assert parsed == proof["action_parsing"]


@pytest.mark.parametrize("fault", [None, "new_hash", "old_hash", "partial", "kernel"])
def test_parser_source_migration_requires_exact_joint_reviewed_hashes(monkeypatch, tmp_path, fault):
    import hashlib

    names = ("src/ssr_opd/pear.py", "src/ssr_opd/observation_archive.py",
             "scripts/diagnose_teacher_control.py")
    saved, current, reviewed = {}, {}, {}
    for index, name in enumerate((*names, opd.RUNNER, "src/ssr_opd/policy.py")):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"old source {index}")
        saved[name] = bootstrap.sha256(path)
        current[name] = (hashlib.sha256(f"new source {index}".encode()).hexdigest()
                         if name != "src/ssr_opd/policy.py" else saved[name])
        if name in names:
            reviewed[name] = dict(before=saved[name], after=current[name])
    if fault == "new_hash":
        current[names[0]] = "unreviewed replacement"
    elif fault == "old_hash":
        path = tmp_path / names[0]
        path.write_text("different old implementation")
        saved[names[0]] = bootstrap.sha256(path)
    elif fault == "partial":
        current[names[0]] = saved[names[0]]
    elif fault == "kernel":
        current["src/ssr_opd/policy.py"] = "changed model"
    bootstrap.write_json(tmp_path / "snapshot-manifest.json", dict(files=saved))
    monkeypatch.setattr(opd, "source_hashes", lambda: current)
    monkeypatch.setattr(opd, "REVIEWED_PARSER_SOURCE_MIGRATION", reviewed)
    if fault:
        with pytest.raises(ValueError, match="exact reviewed parser repair"):
            opd.verify_continuation_source(tmp_path, saved)
    else:
        receipt = opd.verify_continuation_source(tmp_path, saved)
        assert receipt["reviewed_parser_change"] == reviewed
        assert set(receipt["reviewed_runner_change"]) == {opd.RUNNER}


def test_reviewed_parser_migration_stays_pinned_to_its_original_release():
    # Later teacher features must not silently inherit this parser-only approval.
    released = {
        "src/ssr_opd/pear.py":
            "24dc560420542af31fd495445dbf2183eef6070d232650c7abf5d3f0116c2314",
        "src/ssr_opd/observation_archive.py":
            "025905007ee1bf6ee75cb96fd2ee58470c7d1af6ccde7030f895a0a04e73727e",
        "scripts/diagnose_teacher_control.py":
            "d84af320fe6a5bb1e80ff05cb4cceea9dffc76c0246ed2dbbf350d43f3e55b1d",
    }
    assert set(opd.REVIEWED_PARSER_SOURCE_MIGRATION) == set(released)
    for name, pair in opd.REVIEWED_PARSER_SOURCE_MIGRATION.items():
        assert len(pair["before"]) == 64 and pair["before"] != pair["after"]
        assert pair["after"] == released[name]


@pytest.mark.parametrize("with_parser", [False, True])
@pytest.mark.parametrize("fault", [None, "new_hash", "old_hash", "kernel", "partial_parser"])
def test_fresh_only_bootstrap_helper_migration_is_exact_and_separately_bound(
    monkeypatch, tmp_path, with_parser, fault,
):
    import hashlib

    helper = "scripts/bootstrap_pear_student.py"
    parser_names = tuple(opd.REVIEWED_PARSER_SOURCE_MIGRATION)
    names = (helper, *parser_names, opd.RUNNER, "src/ssr_opd/policy.py")
    saved, current = {}, {}
    for index, name in enumerate(names):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"original pinned source {index}")
        saved[name] = bootstrap.sha256(path)
        change = name in (helper, opd.RUNNER) or (with_parser and name in parser_names)
        current[name] = (hashlib.sha256(f"new reviewed source {index}".encode()).hexdigest()
                         if change else saved[name])
    bootstrap_review = {helper: dict(before=saved[helper], after=current[helper])}
    parser_review = {name: dict(before=saved[name], after=current[name]) for name in parser_names}
    if fault == "new_hash":
        current[helper] = "unreviewed new bootstrap"
    elif fault == "old_hash":
        path = tmp_path / helper
        path.write_text("unreviewed parent helper")
        saved[helper] = bootstrap.sha256(path)
    elif fault == "kernel":
        current["src/ssr_opd/policy.py"] = "changed normalization or model"
    elif fault == "partial_parser":
        # When no parser migration was requested, this is an unapproved new parser.
        current[parser_names[0]] = (saved[parser_names[0]] if with_parser else "new parser")
    bootstrap.write_json(tmp_path / "snapshot-manifest.json", dict(files=saved))
    monkeypatch.setattr(opd, "source_hashes", lambda: current)
    monkeypatch.setattr(opd, "REVIEWED_BOOTSTRAP_SOURCE_MIGRATION", bootstrap_review)
    monkeypatch.setattr(opd, "REVIEWED_PARSER_SOURCE_MIGRATION", parser_review)
    if fault:
        with pytest.raises(ValueError, match="exact reviewed"):
            opd.verify_continuation_source(tmp_path, saved)
    else:
        receipt = opd.verify_continuation_source(tmp_path, saved)
        assert receipt["reviewed_bootstrap_change"] == bootstrap_review
        assert receipt.get("reviewed_parser_change", {}) == (parser_review if with_parser else {})


def test_reviewed_bootstrap_migration_pins_the_released_default_gain_control():
    name = "scripts/bootstrap_pear_student.py"
    assert set(opd.REVIEWED_BOOTSTRAP_SOURCE_MIGRATION) == {name}
    pair = opd.REVIEWED_BOOTSTRAP_SOURCE_MIGRATION[name]
    assert pair["before"] == "434d5829a05ddf3654fc781f11d105fb28b22aa29589be3b2a1da4272a89f078"
    assert pair["after"] == bootstrap.sha256(opd.ROOT / name)


def test_offline_replay_preserves_failed_query_accounting_and_never_constructs_resources(
    continuation_plumbing, plumbing, robot, monkeypatch, tmp_path,
):
    parent, frozen = continuation_plumbing
    control = opd.bootstrap.online_helpers().control
    original_request = control.request_actions
    calls = 0

    def fail_third(*args):
        nonlocal calls
        calls += 1
        result = original_request(*args)
        if calls == 3:
            raise ValueError("unit incomplete K2 pair")
        return result

    interrupted = tmp_path / "pending-carry-states"
    with monkeypatch.context() as patch:
        patch.setattr(control, "request_actions", fail_third)
        with pytest.raises(ValueError, match="incomplete K2"):
            continue_unit(parent, frozen, interrupted)
    old = torch.load(interrupted / "interrupted/checkpoint.pt", weights_only=True)
    old_data = torch.load(interrupted / "interrupted/data.pt", weights_only=True)
    assert old["new_labels"] == 6 and old["teacher_queries"] == 7 and old["updates"] == 2
    assert old["continuation"]["lineage_counters"]["teacher_queries"] == 7
    robot.requests.clear()
    requests = plumbing[3]
    requests_before = len(requests)

    def forbidden(*args, **kwargs):
        pytest.fail("Offline fitting must not construct encoder, teacher, native env, or helpers")

    output = tmp_path / "offline"
    with monkeypatch.context() as patch:
        patch.setattr(opd, "make_teacher", forbidden)
        patch.setattr(opd, "make_environment", forbidden)
        patch.setattr(opd.bootstrap, "make_encoder", forbidden)
        patch.setattr(opd.bootstrap, "online_helpers", forbidden)
        continue_unit(interrupted, frozen, output, checkpoint="interrupted",
                      replay_only=True, labels=0, replay_updates=3)
        _, _, loaded, _ = opd.load_batch(output, "replay-000", opd.Deadline(120))
        opd.load_batch(output, "initial", opd.Deadline(120))
    assert len(requests) == requests_before and not robot.requests
    initial = torch.load(output / "initial/checkpoint.pt", weights_only=True)
    saved = torch.load(output / "replay-000/data.pt", weights_only=True)
    assert opd._same(saved, old_data)
    assert opd._same(initial["model"], old["model"])
    assert opd._same(initial["optimizer"], old["optimizer"])
    assert torch.equal(initial["rng_state"], old["rng_state"])
    assert loaded["input_calibration"] == old["input_calibration"]
    assert not opd._same(loaded["model"], old["model"])
    for key in ("input_normalizer.mean", "input_normalizer.scale", "input_normalizer.fitted",
                "fixed_action_std"):
        assert torch.equal(loaded["model"][key], old["model"][key])
    for key in ("new_labels", "teacher_queries", "student_executed_actions"):
        assert loaded[key] == old[key]
    assert loaded["updates"] == 5 and loaded["total_labels"] == 14
    assert all(row["step"].item() == 5 for row in loaded["optimizer"]["state"].values())
    continuation = loaded["continuation"]
    assert continuation["round_index"] == 3 and continuation["physical_reset"] is False
    assert continuation["round_counters"] == dict(
        new_labels=0, teacher_queries=0, student_executed_actions=0, updates=3)
    assert continuation["lineage_counters"]["teacher_queries"] == 7
    assert continuation["lineage_counters"]["student_executed_actions"] == 7
    assert continuation["lineage_counters"]["updates"] == 5
    provenance = loaded["provenance"]
    assert provenance["teacher_server_manifest"] == old["provenance"]["teacher_server_manifest"]
    assert provenance["teacher_server_check"] == "inherited_no_live_check"
    assert provenance["training_trial_ids"] == provenance["planned_trial_ids"] == []
    summary = json.loads((output / "summary.json").read_text())
    assert summary["completed"] and summary["episodes"] == [] and summary["replay_only"]
    assert summary["last_checkpoint"] == "replay-000" and summary["teacher_queries"] == 7
    assert all(row["replay_only"] for row in json.loads(
        (output / "update-diagnostics.json").read_text()))
    # Existing frozen evaluation path accepts the new mode; teacher is still forbidden.
    monkeypatch.setattr(opd, "make_teacher", forbidden)
    evaluation = opd.evaluate(output, "replay-000", tmp_path / "eval", max_actions=1,
                              trial_ids=(0, 1, 2))
    result = json.loads((evaluation / "summary.json").read_text())
    assert result["requested_episodes"] == 3 and result["weights_unchanged"]
    assert result["new_teacher_queries"] == result["optimizer_updates"] == 0


@pytest.mark.parametrize("kwargs", [
    dict(labels=1), dict(label_start_action=1), dict(replay_updates=0),
    dict(replay_updates=101), dict(replay_updates=True), dict(labels=False),
    dict(replay_only=1), dict(replay_only=False),
])
def test_offline_replay_rejects_inconsistent_modes_before_restore(
    continuation_plumbing, monkeypatch, tmp_path, kwargs,
):
    parent, frozen = continuation_plumbing
    monkeypatch.setattr(opd, "load_opd_parent", lambda *args: pytest.fail("No restore"))
    options = dict(replay_only=True, labels=0, replay_updates=1)
    options.update(kwargs)
    with pytest.raises(ValueError):
        continue_unit(parent, frozen, tmp_path / "forbidden", **options)
    assert not (tmp_path / "forbidden").exists()


def test_offline_replay_requires_opd_parent_not_warmstart(plumbing, tmp_path):
    parent, *_ = plumbing
    with pytest.raises(ValueError, match="pinned continuation"):
        opd.run(parent, "unused", tmp_path / "forbidden", replay_only=True,
                labels=0, replay_updates=1)


@pytest.mark.parametrize("fault", [
    "reset", "query", "label", "trace", "live_check", "raw_discovery", "trial",
])
def test_offline_replay_loader_rejects_rebound_false_collection_evidence(
    continuation_plumbing, tmp_path, fault,
):
    parent, frozen = continuation_plumbing
    output = continue_unit(parent, frozen, tmp_path / "offline", replay_only=True,
                           labels=0, replay_updates=1)
    directory = output / "replay-000"
    state = torch.load(directory / "checkpoint.pt", weights_only=True)
    if fault == "reset":
        state["continuation"]["physical_reset"] = True
    elif fault == "query":
        state["teacher_queries"] += 1
    elif fault == "label":
        state["new_labels"] += 1
    elif fault == "trace":
        (output / "trace.json").write_text("[]")
    elif fault == "live_check":
        state["provenance"]["teacher_server_check"] = "live"
    elif fault == "raw_discovery":
        state["provenance"]["teacher_server_manifest"]["created"] += 1
    else:
        state["provenance"]["planned_trial_ids"] = [0]
    torch.save(state, directory / "checkpoint.pt")
    (directory / "integrity.json").unlink()
    opd.bind_files(directory)
    (output / "integrity.json").unlink()
    opd.bind_files(output)
    with pytest.raises(ValueError):
        opd.load_batch(output, "replay-000", opd.Deadline(120))


def test_new_thinking_budget_does_not_authorize_continuation_overrides_or_source_migration(
    monkeypatch, tmp_path,
):
    with pytest.raises(ValueError, match="Only reviewed teacher"):
        opd.live_config(opd.Config(), {"teacher_thinking_token_budget": 3000})
    name = "src/ssr_opd/teacher_protocol.py"
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_text("unreviewed prior teacher protocol source")
    saved = {name: bootstrap.sha256(path)}
    bootstrap.write_json(tmp_path / "snapshot-manifest.json", dict(files=saved))
    monkeypatch.setattr(opd, "source_hashes", lambda: {name: bootstrap.sha256(opd.ROOT / name)})
    with pytest.raises(ValueError, match="exact reviewed parser repair"):
        opd.verify_continuation_source(tmp_path, saved)


def _rewrite_unit_json(path, value):
    """Explicit corruption/resealing in disposable unit fixtures only."""
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


@pytest.fixture
def thinking_transition_plumbing(plumbing, monkeypatch, tmp_path):
    """Synthetic sealed diagnostic and old-source seam; never a real qualification."""
    warmstart, _, _, requests, *_ = plumbing
    current = opd.source_hashes()
    frozen = tmp_path / "thinking-old-source"
    old = current.copy()
    for name in current:
        target = frozen / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(opd.ROOT / name, target)
        if name in opd.REVIEWED_THINKING_SOURCE_MIGRATION:
            with target.open("a") as stream:
                stream.write("\n# Synthetic old source, never executable production evidence.\n")
            old[name] = bootstrap.sha256(target)
    _rewrite_unit_json(frozen / "snapshot-manifest.json", dict(files=old))
    with monkeypatch.context() as patch:
        patch.setattr(opd, "source_hashes", lambda: old)
        parent = opd.run(warmstart, "unused", tmp_path / "thinking-parent", labels=4,
                         updates_per_batch=2, overrides=dict(teacher_max_tokens=7000))
    monkeypatch.setattr(opd, "REVIEWED_THINKING_SOURCE_MIGRATION", {
        name: dict(before=old[name], after=current[name])
        for name in opd.REVIEWED_THINKING_SOURCE_MIGRATION
    })

    def frozen_validator(run_dir, checkpoint, frozen_root, timeout):
        # Execute the existing loader while exposing the synthetic frozen source map.
        with monkeypatch.context() as patch:
            if Path(run_dir) == parent:
                patch.setattr(opd, "source_hashes", lambda: old)
            _, cfg, state, digest = opd.load_batch(run_dir, checkpoint, opd.Deadline(120))
        return dict(checkpoint_sha256=digest, config=cfg.to_dict(),
                    source_sha256=state["provenance"]["source_sha256"],
                    model_spec=state["model_spec"], encoder_manifest=state["encoder_manifest"],
                    input_calibration=state["input_calibration"])

    monkeypatch.setattr(opd, "frozen_opd_validation", frozen_validator)
    state = torch.load(parent / "batch-001/checkpoint.pt", weights_only=True)
    baseline = requests[0]
    prep, run, audit = [tmp_path / name for name in ("diag-prep", "diag-run", "diag-audit")]
    for path in (prep, run, audit):
        path.mkdir()
    (prep / "server-binding").mkdir()
    _rewrite_unit_json(prep / "baseline-request.json", baseline)
    _rewrite_unit_json(prep / "request-binding.json", {"unit": "wire-delta"})
    _rewrite_unit_json(prep / "server-binding/server-manifest.json", {"unit": "server"})
    _rewrite_unit_json(run / "request-body.json", dict(baseline, thinking_token_budget=6000))
    content = "```json\n" + json.dumps(encode_action(np.zeros(7))) + "\n```"
    _rewrite_unit_json(run / "response.bin", dict(model=baseline["model"], choices=[
        dict(index=i, finish_reason="stop", message=dict(content=content)) for i in range(2)]))
    _rewrite_unit_json(run / "summary.json", dict(
        completed=True, whole_k2_parse_valid=True, started_http_posts=1,
        http=dict(status_code=200), source_unchanged=True,
        native_actions=0, optimizer_updates=0, imported_training_labels=0))
    proof = dict(source_recorded_state=dict(
        run_integrity_sha256=bootstrap.sha256(parent / "integrity.json")),
        source_snapshot_sha256=bootstrap.sha256(frozen / "snapshot-manifest.json"))
    before = state["provenance"]["new_teacher_protocol"]
    config = opd.Config(**state["config"])
    after_config = opd.Config(**dict(config.to_dict(), teacher_thinking_token_budget=6000))
    counts = {key: state[key] for key in opd.COUNTERS}
    receipt = dict(
        kind=opd.THINKING_TRANSITION_KIND,
        parent=dict(checkpoint_sha256=bootstrap.sha256(parent / "batch-001/checkpoint.pt"),
                    integrity_sha256=bootstrap.sha256(parent / "integrity.json"),
                    batch_integrity_sha256=bootstrap.sha256(parent / "batch-001/integrity.json"),
                    counters=counts, lineage_counters=counts.copy(), round_index=1,
                    snapshot_sha256=bootstrap.sha256(frozen / "snapshot-manifest.json")),
        source_before=old, source_after=current,
        config_before_sha256=opd.protocol_sha256(config.to_dict()),
        config_after_sha256=opd.protocol_sha256(after_config.to_dict()),
        protocol_before=before, protocol_after=dict(before, thinking_token_budget=6000),
        diagnostic=dict(audit_root=str(audit), run_root=str(run), preparation_root=str(prep)))
    reference = dict(path=str(tmp_path / "transition.json"), sha256="")

    def reseal():
        # Only unit tests may substitute the independently pinned diagnostic digest.
        for root, name in ((run, "integrity.json"), (prep, "preparation-integrity.json")):
            files = {str(p.relative_to(root)): bootstrap.sha256(p)
                     for p in root.rglob("*") if p.is_file() and p.name != name}
            _rewrite_unit_json(root / name, dict(files=files))
        for field, path in {
            "diagnostic_integrity_sha256": run / "integrity.json",
            "preparation_integrity_sha256": prep / "preparation-integrity.json",
            "summary_sha256": run / "summary.json", "request_sha256": run / "request-body.json",
            "response_sha256": run / "response.bin",
            "baseline_request_sha256": prep / "baseline-request.json",
            "request_binding_sha256": prep / "request-binding.json",
            "server_manifest_sha256": prep / "server-binding/server-manifest.json",
        }.items():
            proof[field] = bootstrap.sha256(path)
        _rewrite_unit_json(audit / "transition-evidence.json", proof)
        monkeypatch.setattr(opd, "THINKING_DIAGNOSTIC_SHA256",
                            bootstrap.sha256(audit / "transition-evidence.json"))
        _rewrite_unit_json(Path(reference["path"]), receipt)
        reference["sha256"] = bootstrap.sha256(Path(reference["path"]))

    reseal()
    return dict(parent=parent, frozen=frozen, receipt=receipt, reference=reference,
                reseal=reseal, run=run, prep=prep, audit=audit, old=old, current=current)


def test_receipt_only_sampler_transition_preserves_parent_and_mixed_contract_replay(
    thinking_transition_plumbing, plumbing, tmp_path,
):
    unit = thinking_transition_plumbing
    _, _, _, requests, *_ = plumbing
    parent, frozen = unit["parent"], unit["frozen"]
    old = torch.load(parent / "batch-001/checkpoint.pt", weights_only=True)
    old_data = torch.load(parent / "batch-001/data.pt", weights_only=True)
    output = continue_unit(parent, frozen, tmp_path / "migrated", labels=4,
                           thinking_transition=unit["reference"])
    initial = torch.load(output / "initial/checkpoint.pt", weights_only=True)
    final = torch.load(output / "batch-001/checkpoint.pt", weights_only=True)
    data = torch.load(output / "batch-001/data.pt", weights_only=True)
    for key in ("model", "optimizer", "rng_state", "input_calibration", "encoder_manifest"):
        assert opd._same(initial[key], old[key])
    assert {k: initial[k] for k in opd.COUNTERS} == {k: old[k] for k in opd.COUNTERS}
    assert opd._same(data["demonstrations"], old_data["demonstrations"])
    assert opd._same(data["corrections"][:4], old_data["corrections"])
    assert final["new_labels"] == 8 and final["teacher_queries"] == 8 and final["updates"] == 4
    assert final["input_calibration"] == old["input_calibration"]
    assert final["provenance"]["diagnostic_labels_imported"] == 0
    assert all("thinking_token_budget" not in x for x in requests[:4])
    assert all(x["thinking_token_budget"] == 6000 for x in requests[4:])
    assert len(requests) == 8  # The diagnostic response was neither queried nor inserted here.
    assert initial["provenance"]["teacher_server_check"] == "pending_live_check"
    assert final["provenance"]["teacher_server_check"] == "live_checked"
    for name in ("initial", "batch-001"):
        _, cfg, _, _ = opd.load_batch(output, name, opd.Deadline(120))
        assert cfg.teacher_thinking_token_budget == 6000
    evaluation = opd.evaluate(output, "batch-001", tmp_path / "evaluation", max_actions=1)
    assert json.loads((evaluation / "summary.json").read_text())["new_teacher_queries"] == 0


@pytest.mark.parametrize("fault", [
    "budget", "protocol_extra", "config_extra", "checkpoint", "receipt_extra", "source_extra",
    "source_partial", "source_hash", "response_length", "response_malformed", "response_missing",
    "diagnostic_model", "diagnostic_actions", "diagnostic_labels", "diagnostic_http",
    "diagnostic_request", "evidence_changed",
])
def test_sampler_transition_rejects_unreviewed_changes_before_any_resource(
    thinking_transition_plumbing, monkeypatch, tmp_path, fault,
):
    u = thinking_transition_plumbing
    r = u["receipt"]
    if fault == "budget":
        r["protocol_after"]["thinking_token_budget"] = 5999
    elif fault == "protocol_extra":
        r["protocol_after"]["temperature"] = .9
    elif fault == "config_extra":
        r["config_after_sha256"] = "0" * 64
    elif fault == "checkpoint":
        r["parent"]["checkpoint_sha256"] = "0" * 64
    elif fault == "receipt_extra":
        r["allow_arbitrary_source"] = True
    elif fault.startswith("source_"):
        sources = u["current"].copy()
        name = "src/ssr_opd/policy.py" if fault == "source_extra" else "src/ssr_opd/config.py"
        sources[name] = u["old"][name] if fault == "source_partial" else "0" * 64
        monkeypatch.setattr(opd, "source_hashes", lambda: sources)
        r["source_after"] = sources
    elif fault.startswith("response_") or fault == "diagnostic_model":
        path = u["run"] / "response.bin"
        value = json.loads(path.read_text())
        if fault == "response_length":
            value["choices"][0]["finish_reason"] = "length"
        elif fault == "response_malformed":
            value["choices"][0]["message"]["content"] = "no action"
        elif fault == "response_missing":
            value["choices"].pop()
        else:
            value["model"] = "different-model"
        _rewrite_unit_json(path, value)
    elif fault == "diagnostic_request":
        path = u["run"] / "request-body.json"
        value = json.loads(path.read_text())
        value["temperature"] = .9
        _rewrite_unit_json(path, value)
    elif fault.startswith("diagnostic_"):
        path = u["run"] / "summary.json"
        value = json.loads(path.read_text())
        if fault == "diagnostic_actions":
            value["native_actions"] = 1
        elif fault == "diagnostic_labels":
            value["imported_training_labels"] = 1
        else:
            value["http"]["status_code"] = 500
        _rewrite_unit_json(path, value)
    u["reseal"]()
    if fault == "evidence_changed":
        (u["run"] / "response.bin").write_text("changed after review")
    for name in ("make_teacher", "make_environment"):
        monkeypatch.setattr(opd, name, lambda *a: pytest.fail("No teacher/environment allowed"))
    monkeypatch.setattr(bootstrap, "make_encoder", lambda *a: pytest.fail("No encoder allowed"))
    with pytest.raises(ValueError):
        continue_unit(u["parent"], u["frozen"], tmp_path / "forbidden",
                      thinking_transition=u["reference"])
    assert not (tmp_path / "forbidden").exists()


@pytest.mark.parametrize("kwargs", [dict(replay_updates=1), dict(replay_only=True),
                                    dict(overrides={"teacher_temperature": 1.})])
def test_sampler_transition_rejects_prefit_offline_and_generic_overrides(
    thinking_transition_plumbing, tmp_path, kwargs,
):
    u = thinking_transition_plumbing
    with pytest.raises(ValueError, match="without prefit"):
        continue_unit(u["parent"], u["frozen"], tmp_path / "forbidden",
                      thinking_transition=u["reference"], **kwargs)


def test_sampler_transition_cannot_be_repeated_or_rewrite_inherited_rows(
    thinking_transition_plumbing, tmp_path,
):
    u = thinking_transition_plumbing
    output = continue_unit(u["parent"], u["frozen"], tmp_path / "migrated", labels=1,
                           thinking_transition=u["reference"])
    _, cfg, state, _ = opd.load_batch(output, "batch-001", opd.Deadline(120))
    with pytest.raises(ValueError, match="repeated"):
        opd.thinking_transition_config(
            cfg, state["provenance"]["continuation_parent"], u["receipt"])
    data = torch.load(output / "batch-001/data.pt", weights_only=True)
    data["corrections"][0]["samples"][0, 0] += .1
    torch.save(data, output / "batch-001/data.pt")
    (output / "batch-001/integrity.json").unlink()
    opd.bind_files(output / "batch-001")
    (output / "integrity.json").unlink()
    opd.bind_files(output)
    with pytest.raises(ValueError, match="changed inherited"):
        opd.load_batch(output, "batch-001", opd.Deadline(120))
