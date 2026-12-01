"""Bounded rollout plumbing only; fixtures do not count as robotics results."""

import base64
import hashlib
import importlib.util
import json
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ssr_opd.transition_history import confirmed_transition
from ssr_opd.types import Observation

SPEC = importlib.util.spec_from_file_location(
    "vlm_robot_evidence", Path(__file__).parents[1] / "scripts/vlm_robot_evidence.py",
)
evidence = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evidence)


class FakeEnvironment:
    def __init__(self, **kwargs):
        self.calls = []
        self.closed = False

    def reset(self, trial):
        image = base64.b64encode(b"\x89PNG\r\n\x1a\nunit-only").decode()
        self.obs = Observation(np.zeros(1), dict(instruction="unit task", images=[image, image],
            state=dict(arm=dict(x=40., y=0., z=20., roll=3.14, pitch=0., yaw=0.),
                       gripper=dict(width=7.7)), native_steps=0, native_step_limit=280,
            gripper_command=1., robot_episode_id="unit", robot_observation_id=0,
            previous_transition=None))
        return deepcopy(self.obs)

    def step_macro_with_actor(self, command, *, actor):
        before = deepcopy(self.obs)
        self.calls.append(actor)
        self.obs.context["native_steps"] += 10
        self.obs.context["robot_observation_id"] += 1
        self.obs.context["previous_transition"] = confirmed_transition(
            before.context, command, self.obs.context, actor, allow_unbounded_actions=True)
        done = len(self.calls) == 5
        return deepcopy(self.obs), done, done

    def close(self):
        self.closed = True


class FakeEncoder:
    def __init__(self):
        self.seen = []

    def encode(self, observation):
        self.seen.append(observation.context["native_steps"])
        return np.zeros(2, dtype=np.float32)


class FakeTeacher:
    model = "unit-teacher"

    def __init__(self, valid=True, native=20):
        self.calls = 0
        self.valid = valid
        self.native = native
        self.client = SimpleNamespace(post=self.post, timeout=0)

    def build_payload(self, observation, samples):
        assert samples == 1
        return {"n": 1, "native": observation.context["native_steps"]}

    def post(self, path, json):
        self.calls += 1
        assert path == "chat/completions" and json["native"] == self.native
        body = dict(model=self.model, choices=[dict(index=0, finish_reason="stop",
            message=dict(content='```json\n{"arm":{"x":0,"y":0,"z":1,"roll":0,'
                         '"pitch":0,"yaw":0},"gripper":{"width":0}}\n```'))])
        if not self.valid:
            body["choices"] = []
        return SimpleNamespace(content=__import__("json").dumps(body).encode(),
                               raise_for_status=lambda: None, json=lambda: body)


def run(tmp_path, monkeypatch, *, intervene, teacher, boundary=2):
    env = FakeEnvironment()
    monkeypatch.setattr(evidence, "PearLibero", lambda **kwargs: env)
    encoder = FakeEncoder()
    head = SimpleNamespace(deterministic_action_tensor=lambda x: torch.zeros(1, 7))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"unit-only")
    def save(path, value):
        Path(path).write_text(json.dumps(value))
    base = SimpleNamespace(sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(),
                           remaining=lambda deadline: deadline - time.time(),
                           save=save, save_torch=lambda path, value: torch.save(value, path))
    plan = dict(pear_root="unused", native_python="unused", teacher_identity="unit-teacher",
                intervention_step=boundary)
    result = evidence.episode(plan, tmp_path, time.time() + 60, base, encoder, head, checkpoint,
                              suite="libero_object", task=1, trial=0,
                              teacher=teacher, intervene=intervene)
    return env, encoder, result


@pytest.mark.parametrize("boundary", [2, 3])
def test_only_one_teacher_action_and_fresh_student_return(tmp_path, monkeypatch, boundary):
    teacher = FakeTeacher(native=10 * boundary)
    env, encoder, result = run(tmp_path, monkeypatch, intervene=True, teacher=teacher,
                              boundary=boundary)
    assert env.closed and result["success"]
    assert env.calls == ["teacher" if i == boundary else "student" for i in range(5)]
    assert encoder.seen == [i * 10 for i in range(5) if i != boundary]
    assert teacher.calls == 1
    assert result["teacher_macros"] == 1 and result["student_macros"] == 4
    assert result["qualified_for_handoff"] is False and result["learned_trigger"] is False


def test_student_control_run_never_calls_available_teacher(tmp_path, monkeypatch):
    teacher = FakeTeacher()
    env, encoder, result = run(tmp_path, monkeypatch, intervene=False, teacher=teacher)
    assert teacher.calls == 0 and result["teacher_macros"] == 0
    assert env.calls == ["student"] * 5 and encoder.seen == [0, 10, 20, 30, 40]


def test_invalid_teacher_reply_cannot_execute_student_fallback(tmp_path, monkeypatch):
    teacher = FakeTeacher(valid=False)
    with pytest.raises(ValueError, match="identity/count"):
        run(tmp_path, monkeypatch, intervene=True, teacher=teacher)
    events = json.loads((tmp_path / "dispatch-events.json").read_text())
    assert sum(e["event"] == "macro_dispatch" for e in events) == 2
    assert all(e.get("owner") != "teacher" for e in events if e["event"] == "macro_dispatch")
