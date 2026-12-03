"""Targeted regressions for exact feature reuse, teacher arbitration and qualification."""

from collections import deque
from types import SimpleNamespace

import numpy as np
import torch
from device_loop import DeviceLoop
from teacher_mailbox import Reply, TeacherMailbox

from ssr_opd.frame_cache import FrozenFrameCache
from ssr_opd.pear import encode_action


def test_only_reuse_exact_frame_and_validate_reset():
    calls = []

    def compute(ctx):
        calls.append(1)
        return len(calls)

    cache = FrozenFrameCache(compute)
    ctx = dict(
        state=encode_action(np.zeros(7)),
        gripper_command=0,
        images=["abc", "xyz"],
        robot_episode_id="A",
        robot_observation_id=1,
        instruction="move",
    )
    assert cache(ctx) == cache(ctx) == 1
    assert cache(dict(ctx, images=["xyz", "abc"])) == 2
    assert cache(dict(ctx, robot_episode_id="B")) == 3
    assert cache(dict(ctx, instruction="stop")) == 4
    assert len(cache.entries) == 3
    assert cache(ctx) == 5


def action_fixture():
    obj = DeviceLoop.__new__(DeviceLoop)
    obj.experimental = True
    obj.current_episode = None
    obj.gate = SimpleNamespace(
        choose_actor=lambda *_, **kwargs: ("teacher", "audit", torch.zeros(7), 0, 0, 0),
        record_step=lambda **kw: None,
        config=SimpleNamespace(max_teacher_calls_per_episode=2),
    )
    obj.versions = SimpleNamespace(active_version=0)
    obj.requests = 0
    obj.live_labels = deque(maxlen=32)
    return obj


def test_late_label_keeps_original_features_and_never_moves_next_frame():
    loop = action_fixture()
    obs = SimpleNamespace(
        context=dict(robot_episode_id="A", robot_observation_id=2, native_steps=10)
    )
    cmd = encode_action(np.ones(7))
    f = torch.ones(1)
    reply = Reply(("A", 1), f, [cmd], torch.ones(1, 7))
    mb = SimpleNamespace(poll=lambda: reply, submit=lambda *_: False)
    _, d = loop.action(obs, torch.zeros(1), mb)
    assert d["stale_reply"] and d["executed"] == "student"
    assert loop.live_labels[0].features.equal(f)


def test_current_label_can_act_and_is_queued_once():
    loop = action_fixture()
    obs = SimpleNamespace(
        context=dict(robot_episode_id="A", robot_observation_id=2, native_steps=10)
    )
    cmd = encode_action(np.ones(7))
    reply = Reply(("A", 2), torch.ones(1), [cmd], torch.ones(1, 7))
    results = iter([None, reply])
    mb = SimpleNamespace(poll=lambda: next(results), submit=lambda *_: True)
    issued, d = loop.action(obs, torch.ones(1), mb)
    assert issued == cmd and d["executed"] == "teacher"
    assert len(loop.live_labels) == loop.requests == 1


def test_bad_label_fails_closed():
    mb = TeacherMailbox(lambda _: [{"invalid": 3}])
    try:
        mb.submit(("A", 1), None, torch.ones(1))
        mb.pending[2].result(timeout=1)
        assert mb.poll() is None
        assert mb.errors == 1
    finally:
        mb.close()


def test_missing_authority_pauses_strict_mode():
    import pytest
    from device_loop import TeacherPending

    loop = action_fixture()
    loop.experimental = False
    obs = SimpleNamespace(
        context=dict(robot_episode_id="A", robot_observation_id=1, native_steps=10)
    )
    with pytest.raises(TeacherPending):
        loop.action(obs, torch.zeros(1))


def test_native_panel_requires_every_paired_start_and_current_version():
    import pytest

    loop = action_fixture()
    loop.versions.shadow_state = lambda: (0, 2)
    for old, new in [({}, {}), ({1: True}, {}), ({1: True}, {1: None})]:
        with pytest.raises(ValueError):
            loop.approve_native_panel(0, (0, 2), old, new, [1])
    starts = range(10, 30)
    # Counts and paired flips from the two real deployments and two blocked heads.
    for current, gains, losses, passed in [
        (5, 8, 2, True),
        (11, 4, 1, True),
        (5, 1, 4, False),
        (11, 3, 5, False),
    ]:
        old = {i: i < 10 + current for i in starts}
        new = {i: 10 + losses <= i < 10 + current + gains for i in starts}
        loop.approve_native_panel(0, (0, 2), old, new, starts)
        assert loop.native_evidence[-1] is passed
    with pytest.raises(ValueError):
        loop.approve_native_panel(0, (0, 1), old, new, starts)


def test_reply_with_reused_id_and_different_input_cannot_act():
    loop = action_fixture()
    obs = SimpleNamespace(
        context=dict(robot_episode_id="A", robot_observation_id=1, native_steps=10)
    )
    reply = Reply(("A", 1), torch.ones(1), [encode_action(np.ones(7))], torch.ones(1, 7))
    _, decision = loop.action(obs, torch.zeros(1), SimpleNamespace(poll=lambda: reply))
    assert decision["student_fallback"] and decision["stale_reply"]
    assert not loop.live_labels


def test_shadow_is_frozen_while_validation_runs():
    import pytest

    loop = action_fixture()
    loop.awaiting_panel = True
    assert loop.maintenance(1000) == []
    with pytest.raises(RuntimeError, match="frozen"):
        loop.train()
    loop.versions.shadow_state = lambda: (1, 5)
    starts = range(10, 30)
    old = dict.fromkeys(starts, False)
    new = dict.fromkeys(starts, True)
    with pytest.raises(ValueError):
        loop.approve_native_panel(0, (1, 4), old, new, starts)
    assert loop.awaiting_panel
    loop.approve_native_panel(0, (1, 5), old, new, starts)
    assert not loop.awaiting_panel


def test_real_head_admission_recovery_and_versioned_swap(monkeypatch):
    import time

    from simple_opd_train import StableMacroHead

    from edge_scheduler.telemetry import MockTelemetry

    torch.manual_seed(19)
    head = StableMacroHead(5, "forward_kl", hidden=8)
    data = dict(
        features=torch.randn(8, 5) * 0.05,
        targets=torch.zeros(8, 1, 7),
        valid=torch.ones(8, 1, dtype=torch.bool),
        rows=[dict(origin="student_on_policy", trial_id=i) for i in range(8)],
    )
    head.input_normalizer.fit(data["features"])
    sensor = MockTelemetry(8 << 30, 4 << 30, lambda _: 50, lambda _: False)
    loop = DeviceLoop(head, data, data, device="cpu", telemetry=sensor)

    def step():
        return loop.maintenance(time.monotonic_ns() + int(1e9), max_ops=1)[0]

    assert step()["gate"]["reason"] == "unprofiled"
    for key in loop.keys.values():
        for _ in range(20):
            loop.profile.record(key, 20.0)
    sensor.used = 8 << 30
    assert step()["gate"]["reason"] == "memory"
    sensor.used = 4 << 30
    with torch.no_grad():
        next(loop.shadow.parameters()).fill_(float("nan"))
    assert "error" in step()
    assert loop.resource.breaker.latched_reason == "failed_update"
    import pytest

    saved = loop.correction[1].clone()
    loop.correction[1].fill_(float("nan"))
    with pytest.raises(RuntimeError, match="archived"):
        loop.recover_training()
    loop.correction[1].copy_(saved)
    loop.recover_training()
    for _ in range(4):
        assert step()["executed"]
    assert step()["result"]["reason"] == "requires_native_panel"
    assert loop.awaiting_panel
    ids = range(10, 30)
    loop.approve_native_panel(
        0, loop.versions.shadow_state(), dict.fromkeys(ids, False), dict.fromkeys(ids, True), ids
    )
    assert step()["result"]["verdict"] == "promote"
    assert loop.versions.active_version == 4 and loop.gate.head is loop.active

    def failed_probe():
        raise RuntimeError("probe failed")

    with monkeypatch.context() as patch:
        patch.setattr(loop, "qualify", failed_probe)
        loop.candidate_due = True
        rejects = loop.versions.rejections
        assert step()["error"] == "probe failed"
        assert loop.versions.rejections == rejects + 1
        assert loop.versions.active_version == 4
        assert not loop.budget.outstanding
    loop.recover_training()

    from authority import ScheduledHandoff

    from ssr_opd.handoff import HandoffConfig

    bridge = ScheduledHandoff(loop, HandoffConfig(), 1.0)
    obs = SimpleNamespace(
        context={
            "robot_episode_id": "hold",
            "robot_observation_id": 0,
            "native_steps": 0,
            "state": {"gripper": {"width": 8}},
        }
    )
    cmd, verdict = bridge.decide(obs, data["features"][0])
    assert cmd is None and verdict.owner == "hold" and not loop.gate.history
    with torch.no_grad():
        next(loop.shadow.parameters()).fill_(float("nan"))
    assert loop.qualify()["verdict"] == "reject"
    assert loop.versions.active_version == 4
    for a, b in zip(loop.active.parameters(), loop.shadow.parameters()):
        assert torch.equal(a, b)


def test_strict_limit_and_invalid_confidence():
    import pytest
    from device_loop import TeacherBudgetExhausted, TeacherPending

    loop = action_fixture()
    loop.experimental = False
    loop.requests = 2
    obs = SimpleNamespace(
        context=dict(robot_episode_id="A", robot_observation_id=1, native_steps=10)
    )
    x = torch.zeros(1)
    with pytest.raises(TeacherBudgetExhausted):
        loop.action(obs, x)
    mb = SimpleNamespace(poll=lambda: None, pending=(("A", 1),))
    with pytest.raises(TeacherPending, match="Awaiting"):
        loop.action(obs, x, mb)
    loop.gate.choose_actor = lambda *a, **k: ("student", "bad", x, float("nan"), 0, 1)
    with pytest.raises(TeacherPending, match="confidence"):
        loop.action(obs, x)
