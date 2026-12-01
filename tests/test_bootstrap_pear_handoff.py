"""Synthetic handoff fixtures only; no teacher endpoint, weights or native simulator."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import torch
from test_student_online_diagnostic import FakeRawEnv, config

from ssr_opd.handoff import Phase, ValidationResult
from ssr_opd.pear import decode_action, encode_action

SPEC = importlib.util.spec_from_file_location(
    "bootstrap_pear_handoff", Path(__file__).parents[1] / "scripts/bootstrap_pear_handoff.py",
)
handoff = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(handoff)


class Clock:
    now = 100.

    def remaining(self):
        if self.now >= 200:
            raise TimeoutError("unit deadline")
        return 200 - self.now


class Student:
    def __init__(self, uncertainties=(.1,)):
        self.uncertainties = iter(uncertainties)

    def act(self, features, deterministic):
        assert deterministic
        return np.zeros(7, dtype=np.float32), next(self.uncertainties, .1)


class Env(FakeRawEnv):
    def __init__(self, finish=3):
        super().__init__([], horizon=280)
        self.env, self.finish, self.owners = self, finish, []

    def step_with_actor(self, action, *, actor):
        self.owners.append(actor)
        observation, _, _ = super().step(action)
        return observation, len(self.owners) == self.finish, len(self.owners) == self.finish

    def step_macro_with_actor(self, action, *, actor):
        # Preserve exact raw macro for the upstream precision test.
        self.last_raw_macro = copy.deepcopy(action)
        return self.step_with_actor(decode_action("```json\n" + json.dumps(action) + "\n```"),
                                    actor=actor)

    def _encode(self, observation, terminal=False):
        return observation


def fake_teacher(controller, clock, output, *, delay=0., completion="stop", count=1,
                 request_limit=3, raw_x=22.123456789123, reasoning_only=False,
                 reasoning_tail=""):
    requests = []
    raw = encode_action(np.zeros(7), clip=False)
    raw["arm"]["x"] = raw_x

    def response(request):
        assert controller.owner == "hold"  # No native step while supervision is outstanding.
        body = json.loads(request.content)
        assert body["n"] == 1
        requests.append(body)
        clock.now += delay
        content = "```json\n" + json.dumps(raw) + "\n```"
        message = (dict(role="assistant", content=None,
                        reasoning="Sanitized explanation.\n" + content + reasoning_tail)
                   if reasoning_only else dict(content=content))
        return httpx.Response(200, json=dict(model="unit-pear", choices=[dict(
            index=i, finish_reason=completion,
            message=message,
        ) for i in range(count)]))

    client = httpx.Client(base_url="https://unit.invalid/v1/",
                         transport=httpx.MockTransport(response))
    teacher = SimpleNamespace(
        client=client, model="unit-pear", timeout_seconds=5.,
        build_payload=lambda observation, n: dict(model="unit-pear", n=n, messages=[]),
    )
    return handoff.ArchivedControlTeacher(teacher, output, clock, request_limit), requests, raw


def settings(**kwargs):
    return config(handoff=dict(return_patience=1, **kwargs), teacher_timeout_seconds=5.)


def synthetic_validation():
    # Test-only fake evidence is explicit; production run uses validation_results().
    return [ValidationResult(1, "unit-batch", tuple(f"unit-{i}" for i in range(20)),
                             20, True, 0, 0)]


@pytest.mark.parametrize("ambiguous", [False, True])
def test_handoff_reasoning_fallback_keeps_raw_response_and_action_authority(
    tmp_path, monkeypatch, ambiguous,
):
    clock = Clock()
    monkeypatch.setattr(handoff.time, "monotonic", lambda: clock.now)
    controller = handoff.make_controller(settings())
    teacher, requests, raw = fake_teacher(
        controller, clock, tmp_path, reasoning_only=True,
        reasoning_tail="\nUnfinished continuation." if ambiguous else "",
    )
    env = Env(finish=1)
    result = handoff.episode(env, Student(), teacher, controller, tmp_path, clock)
    assert len(requests) == 1
    response = json.loads((tmp_path / "teacher-000/response.txt").read_text())
    assert response["choices"][0]["message"]["content"] is None
    if ambiguous:
        assert result["aborted"] and env.owners == []
        assert not (tmp_path / "teacher-000/parsed-action.json").exists()
    else:
        assert result["success"] and env.owners == ["teacher"] and env.last_raw_macro == raw
        parsed = json.loads((tmp_path / "teacher-000/parsed-action.json").read_text())
        assert parsed["action_parsing"] == dict(
            version=handoff.PEAR_ACTION_PARSING_VERSION, source="reasoning",
        )


def test_no_evidence_remains_startup_and_never_admits_student(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(handoff.time, "monotonic", lambda: clock.now)
    controller = handoff.make_controller(settings())
    teacher, requests, raw = fake_teacher(controller, clock, tmp_path)
    env = Env()
    result = handoff.episode(env, Student(), teacher, controller, tmp_path, clock)
    assert env.resets == [0] and env.owners == ["teacher"] * 3
    assert len(requests) == 3 and result["completed"] and result["success"]
    assert result["student_actions"] == 0
    assert controller.phase == Phase.STARTUP and controller.validations == 0
    assert not result["teacher_student_teacher_sequence_observed"]
    assert env.last_raw_macro == raw  # No clipping/float32 round-trip on the actual macro.
    assert handoff.HandoffController.from_state_dict(controller.state_dict()).phase == Phase.STARTUP


def test_controller_selects_teacher_student_teacher_with_declared_risk(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(handoff.time, "monotonic", lambda: clock.now)
    controller = handoff.make_controller(settings(), synthetic_validation())
    teacher, requests, _ = fake_teacher(controller, clock, tmp_path)
    env = Env()
    result = handoff.episode(env, Student((.9, .1, .1)), teacher, controller, tmp_path, clock,
                             inject_unfamiliar_after_student=True)
    assert env.owners == ["teacher", "student", "teacher"]
    assert len(requests) == 2 and result["teacher_actions"] == 2
    assert result["student_actions"] == 1 and result["risk_fixture_injected"]
    assert result["teacher_student_teacher_sequence_observed"]
    assert controller.metrics["control_switches"] == 2
    assert controller.metrics["intervention_episodes"] == 1
    assert controller.phase == Phase.TRIAL and controller.validations == 1
    restored = handoff.HandoffController.from_state_dict(controller.state_dict())
    assert restored.phase == Phase.TRIAL
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert [r["injected_risk_fixture"] for r in trace] == [False, False, True]
    assert all(r["executed"] is True for r in trace)


def test_default_return_patience_allows_teacher_student_teacher(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(handoff.time, "monotonic", lambda: clock.now)
    # Use the actual default hysteresis; settings() shortens it for older fixtures.
    cfg = config(teacher_timeout_seconds=5.)
    controller = handoff.make_controller(cfg, synthetic_validation())
    assert controller.config.return_patience == 3
    teacher, requests, _ = fake_teacher(
        controller, clock, tmp_path, request_limit=handoff.MAX_TEACHER_QUERIES,
    )
    env = Env(finish=5)
    result = handoff.episode(
        env, Student((.9, .1, .1, .1, .1)), teacher, controller, tmp_path, clock,
        inject_unfamiliar_after_student=True,
    )
    assert env.owners == ["teacher", "teacher", "teacher", "student", "teacher"]
    assert len(requests) == teacher.queries == result["teacher_actions"] == 4
    assert result["student_actions"] == 1 and result["completed"]
    assert not result["aborted"] and not result["truncated"]
    assert result["teacher_student_teacher_sequence_observed"]
    assert controller.phase == Phase.TRIAL and controller.validations == 1
    assert controller.metrics["control_switches"] == 2
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert [r["injected_risk_fixture"] for r in trace] == [False] * 4 + [True]
    assert [r["teacher_queries"] for r in trace] == [1, 1, 1, 0, 1]
    assert all(r["executed"] is True for r in trace)
    for i in range(4):
        assert (tmp_path / f"teacher-{i:03d}/request-body.json").exists()
        assert (tmp_path / f"teacher-{i:03d}/response.txt").exists()


@pytest.mark.parametrize("failure", ["late", "deadline", "truncated", "wrong_count"])
def test_invalid_or_late_teacher_response_never_advances_physics(tmp_path, monkeypatch, failure):
    clock = Clock()
    monkeypatch.setattr(handoff.time, "monotonic", lambda: clock.now)
    controller = handoff.make_controller(settings())
    teacher, requests, _ = fake_teacher(
        controller, clock, tmp_path, delay=5 if failure == "late" else 100
        if failure == "deadline" else 0, completion="length" if failure == "truncated" else "stop",
        count=2 if failure == "wrong_count" else 1,
    )
    env = Env()
    result = handoff.episode(env, Student(), teacher, controller, tmp_path, clock)
    assert env.owners == [] and len(requests) == 1
    assert result["aborted"] and not result["completed"]
    assert controller.metrics["teacher_failures"] == 1
    assert (tmp_path / "teacher-000/response.txt").exists()
    assert (tmp_path / "teacher-000/request-body.json").exists()


def test_request_cap_and_macro_cap_are_honest_cutoffs(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(handoff.time, "monotonic", lambda: clock.now)
    controller = handoff.make_controller(settings())
    teacher, requests, _ = fake_teacher(controller, clock, tmp_path, request_limit=1)
    env = Env(finish=9)
    result = handoff.episode(env, Student(), teacher, controller, tmp_path, clock, max_actions=8)
    assert len(requests) == 1 and env.owners == ["teacher"]
    assert result["aborted"] and not result["completed"]
    assert result["termination_reason"] == "controller_hold"
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert trace[-1]["teacher_queries"] == 0 and trace[-1]["teacher_request_attempts"] == 1
    other = tmp_path / "macro-cap"
    other.mkdir()
    controller = handoff.make_controller(settings(), synthetic_validation())
    teacher, requests, _ = fake_teacher(controller, clock, other)
    env = Env(finish=9)
    result = handoff.episode(env, Student(), teacher, controller, other, clock, max_actions=2)
    assert result["truncated"] and not result["completed"]
    assert env.owners == ["student", "student"] and requests == []


def test_new_maximum_caps_still_stop_queries_and_macros(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(handoff.time, "monotonic", lambda: clock.now)
    cfg = config(teacher_timeout_seconds=5.)
    controller = handoff.make_controller(cfg)
    teacher, requests, _ = fake_teacher(
        controller, clock, tmp_path, request_limit=handoff.MAX_TEACHER_QUERIES,
    )
    env = Env(finish=99)
    result = handoff.episode(env, Student(), teacher, controller, tmp_path, clock)
    assert len(requests) == len(env.owners) == 6
    assert env.owners == ["teacher"] * 6
    assert result["aborted"] and result["termination_reason"] == "controller_hold"
    assert controller.phase == Phase.STARTUP

    other = tmp_path / "macro-cap"
    other.mkdir()
    controller = handoff.make_controller(cfg, synthetic_validation())
    teacher, requests, _ = fake_teacher(controller, clock, other)
    env = Env(finish=99)
    result = handoff.episode(env, Student(), teacher, controller, other, clock)
    assert env.owners == ["student"] * 12 and requests == []
    assert result["truncated"] and not result["completed"]
    assert result["termination_reason"] == "diagnostic_macro_limit"


def evidence_bundle(path):
    """Fabricate only unit-test logs; never used as real controller admission evidence."""
    cfg = settings()
    manifest = dict(kind=handoff.VALIDATION_KIND, checkpoint_sha256="unit-sha",
                    backend="native_libero", split="validation", suite=cfg.suite,
                    task_id=cfg.task_id, weights_unchanged=True, source_unchanged=True,
                    optimizer_updates=0, teacher_queries=0, hold_decisions=0,
                    planned_trial_ids=list(range(10, 30)),
                    attempted_trial_ids=list(range(10, 30)), complete=True,
                    batches=[dict(batch_id="unit-batch", trial_ids=list(range(10, 30)))])
    handoff.bootstrap.write_json(path / "manifest.json", manifest)
    for trial in range(10, 30):
        directory = path / f"evaluation-deterministic-trial-{trial}"
        directory.mkdir()
        before = dict(native_steps=0, native_step_limit=280)
        after = dict(native_steps=1, native_step_limit=280)
        handoff.bootstrap.write_json(directory / "turn-000.json", dict(
            actor="student", action_selection="deterministic", execution_status="confirmed",
            requested_action=[0.] * 7, executed_action=[0.] * 7,
            before=before, after=after, done=True, success=True,
        ))
        handoff.bootstrap.write_json(directory / "result.json", dict(
            trial_id=trial, actor="student", action_selection="deterministic", completed=True,
            aborted=False, truncated=False, execution_uncertain=False, teacher_queries=0,
            success=True, executed_actions=1, native_step_limit=280, native_steps=1,
        ))
    bind_evidence(path)
    return cfg


def bind_evidence(path):
    files = {str(p.relative_to(path)): handoff.bootstrap.sha256(p)
             for p in path.rglob("*") if p.is_file() and p.name != "integrity.json"}
    (path / "integrity.json").write_text(json.dumps(
        dict(kind=handoff.VALIDATION_KIND, files=files)))


def test_bound_heldout_evidence_uses_normal_validation_path(tmp_path):
    cfg = evidence_bundle(tmp_path)
    results, receipt = handoff.validation_results(tmp_path, "unit-sha", cfg)
    controller = handoff.make_controller(cfg, results)
    assert controller.phase == Phase.TRIAL and controller.validations == 1
    assert receipt["manifest"]["split"] == "validation"
    with pytest.raises(ValueError, match="provenance/checkpoint"):
        handoff.validation_results(tmp_path, "different-checkpoint", cfg)


@pytest.mark.parametrize("failure", ["hash", "teacher", "truncated", "overlap", "train"])
def test_ineligible_validation_cannot_admit_trial(tmp_path, failure):
    cfg = evidence_bundle(tmp_path)
    file = tmp_path / "evaluation-deterministic-trial-10/result.json"
    value = json.loads(file.read_text())
    if failure in ("hash", "teacher"):
        value["teacher_queries"] = 1
    elif failure == "truncated":
        value["truncated"] = True
    elif failure in ("overlap", "train"):
        file = tmp_path / "manifest.json"
        value = json.loads(file.read_text())
        if failure == "overlap":
            value["batches"].append(value["batches"][0])
        else:
            value["batches"][0]["trial_ids"][0] = 0
    file.write_text(json.dumps(value))
    if failure != "hash":
        bind_evidence(tmp_path)
    with pytest.raises(ValueError):
        handoff.validation_results(tmp_path, "unit-sha", cfg)


def test_constructor_preserves_label_capacity_while_control_uses_one(monkeypatch):
    seen = {}

    def constructor(*args, **kwargs):
        seen.update(kwargs)
        assert kwargs["samples"] >= 2
        return SimpleNamespace()

    monkeypatch.setattr(handoff, "PearTeacher", constructor)
    monkeypatch.setattr(handoff, "context_kwargs", lambda config: {})
    monkeypatch.setattr(handoff, "sampling_kwargs", lambda config: {})
    handoff.make_teacher(settings())
    assert seen["samples"] == 2


@pytest.mark.parametrize("budget", [{}, dict(max_actions=12, max_teacher_queries=6,
                                           wall_seconds=600)])
def test_full_runner_freezes_checkpoint_and_never_trains_or_labels(tmp_path, monkeypatch, budget):
    clock, cfg = Clock(), settings()
    monkeypatch.setattr(handoff.time, "monotonic", lambda: clock.now)
    controller = handoff.make_controller(cfg)
    monkeypatch.setattr(handoff, "make_controller", lambda *args: controller)

    class FrozenStudent(torch.nn.Module, Student):
        def __init__(self):
            torch.nn.Module.__init__(self)
            Student.__init__(self)
            self.register_buffer("semantic_scale", torch.tensor([20.]))

    student = FrozenStudent()
    state = dict(encoder_manifest={"unit-only": True})
    receipt = dict(parent_binding=dict(files={"checkpoint.pt": "unit-sha"}))
    monkeypatch.setattr(handoff.opd, "load_parent", lambda *args: (
        student, cfg, state, {}, receipt))
    monkeypatch.setattr(handoff.opd, "live_config", lambda config, overrides: config)
    monkeypatch.setattr(handoff.bootstrap, "make_encoder", lambda config: SimpleNamespace(
        manifest=state["encoder_manifest"]))
    wrapper, requests, _ = fake_teacher(controller, clock, tmp_path)
    raw = wrapper.teacher
    raw.healthcheck = lambda: None
    raw.close = raw.client.close
    raw.manifest = raw.request_manifest = {"unit-only": True}
    raw.label = lambda *args: pytest.fail("label request")
    monkeypatch.setattr(handoff, "make_teacher", lambda config: raw)
    env = Env()
    env.recordings = []
    monkeypatch.setattr(handoff.opd, "make_environment", lambda *args: env)
    monkeypatch.setattr(torch.optim, "Adam", lambda *args, **kwargs: pytest.fail("optimizer"))
    output = handoff.run(tmp_path / "run", parent="unit", parent_source_root="unit", **budget)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["max_actions"] == 12 and manifest["max_teacher_queries"] == 6
    assert manifest["wall_seconds"] == budget.get("wall_seconds", 480)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["weights_unchanged"] and summary["source_unchanged"]
    assert summary["optimizer_updates"] == summary["new_labels"] == 0
    assert summary["teacher_queries"] == len(requests) == 3
    assert summary["result"]["student_actions"] == 0 and env.closed
    assert not summary["deployment_qualified"] and not summary["qualification_evidence"]
    assert torch.equal(student.semantic_scale, torch.tensor([20.]))
    binding = json.loads((output / "integrity.json").read_text())
    for name, digest in binding["files"].items():
        assert handoff.bootstrap.sha256(output / name) == digest


@pytest.mark.parametrize("kwargs", [dict(max_actions=13), dict(max_teacher_queries=7),
                                   dict(wall_seconds=601), dict(max_actions=True),
                                   dict(max_teacher_queries=True)])
def test_oversized_budget_rejected_before_loading_checkpoint(tmp_path, kwargs):
    with pytest.raises(ValueError, match="bounded"):
        handoff.run(tmp_path / "unused", parent="missing", parent_source_root="missing", **kwargs)
    assert not (tmp_path / "unused").exists()
