"""Controller tests only: no PEAR, learned checkpoints, robotics performance or GPU."""

import json
from dataclasses import replace

import pytest

from ssr_opd.handoff import (
    ActionCandidate,
    ControlInput,
    HandoffConfig,
    HandoffController,
    Phase,
    TeacherResponse,
    ValidationResult,
    wilson_lower,
)


def validation(batch, successes=50, count=50, version=0, **kwargs):
    return ValidationResult(
        version,
        str(batch),
        tuple(f"{batch}:{i}" for i in range(count)),
        successes,
        True,
        0,
        0,
        **kwargs,
    )


def primary(**config):
    c = HandoffController(HandoffConfig(**config), 1)
    for batch in range(3):
        c.observe_validation_result(validation(batch))
    assert c.phase == Phase.PRIMARY
    return c


def signal(step=0, now=10.0, **kwargs):
    base = ControlInput(
        "episode-0",
        step,
        0,
        now,
        0.1,
        False,
        True,
        True,
        ActionCandidate("student", "episode-0", step, 0, now, (0.1,), True),
    )
    return replace(base, **kwargs)


def teacher_response(request, now=10.2, **kwargs):
    candidate = ActionCandidate(
        "teacher",
        request.episode_id,
        request.observation_id,
        request.policy_version,
        now,
        (0.2,),
        True,
    )
    return TeacherResponse(request.request_id, replace(candidate, **kwargs))


def test_startup_trial_primary_and_cadence():
    c = HandoffController(HandoffConfig(), 1)
    assert c.choose(0)[0] == "teacher"
    c.observe_validation_result(validation("startup"))
    assert c.phase == Phase.TRIAL
    assert [c.choose(0.1)[0] for _ in range(10)].count("student") == 1
    c.observe_validation_result(validation("trial-a", 49))
    assert c.phase == Phase.TRIAL
    c.observe_validation_result(validation("trial-b", 49))
    assert c.phase == Phase.PRIMARY
    assert [c.choose(0.1)[0] for _ in range(12)].count("teacher") == 1


def test_weak_student_cannot_leave_startup():
    c = HandoffController(HandoffConfig(), 1)
    c.observe_validation_result(validation("weak", 1))
    assert c.phase == Phase.STARTUP


def test_small_perfect_batch_cannot_promote():
    c = HandoffController(HandoffConfig(), 1)
    for b in range(5):
        c.observe_validation_result(validation(b, 20, 20))
    assert c.phase == Phase.TRIAL
    assert wilson_lower(20, 20) < 0.85


@pytest.mark.parametrize(
    "change",
    [
        dict(student_only=False),
        dict(teacher_steps=1),
        dict(hold_steps=1),
        dict(split="test"),
        dict(split="train"),
        dict(completed=False),
        dict(successes=51),
        dict(successes=-1),
        dict(successes=True),
        dict(teacher_steps=-1),
        dict(batch_id=""),
        dict(policy_version=-1),
        dict(episode_ids=("x",) * 50),
        dict(episode_ids=tuple(str(i) for i in range(5))),
    ],
)
def test_bad_validation_rejected_without_mutation(change):
    c = primary()
    before = c.state_dict()
    with pytest.raises(ValueError):
        c.observe_validation_result(replace(validation("bad"), **change))
    assert c.state_dict() == before


def test_duplicate_batches_and_overlapping_starts_cannot_count_twice():
    c = primary()
    for result in [validation(0), replace(validation(0), batch_id="new-run-id")]:
        with pytest.raises(ValueError, match="Repeated|overlapping"):
            c.observe_validation_result(result)


def test_policy_swap_revokes_authority_and_stale_validation_rejected():
    c = primary()
    c.activate_policy(1)
    assert c.phase == Phase.STARTUP and c.good == c.validations == 0
    assert c.choose(0)[0] == "teacher"
    with pytest.raises(ValueError, match="active policy"):
        c.observe_validation_result(validation("old"))
    with pytest.raises(ValueError, match="Stale"):
        c.activate_policy(0)
    for batch in range(3):
        c.observe_validation_result(validation(batch, version=1))
    assert c.phase == Phase.PRIMARY


def test_legacy_signatures_preserved_but_versions_do_not_share_evidence():
    c = HandoffController(HandoffConfig(), 1)
    for v in range(5):
        c.observe_validation(50, 50, v)
        assert c.phase == Phase.TRIAL
    with pytest.raises(ValueError):
        c.observe_validation(50, 50, 4)
    with pytest.raises(ValueError):
        c.observe_validation(1, 1, 5)


def test_demotion_success_hysteresis_and_recovery_patience():
    c = primary()
    c.observe_validation_result(validation("middle", 35))
    assert c.phase == Phase.PRIMARY  # 0.7 lies between promotion and demotion.
    c.observe_validation_result(validation("poor", 10))
    assert c.phase == Phase.RECOVERY
    c.observe_validation_result(validation("good-a"))
    c.observe_validation_result(validation("interrupted", 35))
    c.observe_validation_result(validation("good-b"))
    assert c.phase == Phase.RECOVERY
    c.observe_validation_result(validation("good-c"))
    assert c.phase == Phase.PRIMARY


def test_trial_demotes_on_poor_validation():
    c = HandoffController(HandoffConfig(), 1)
    c.observe_validation_result(validation("start"))
    c.observe_validation_result(validation("bad", 0))
    assert c.phase == Phase.RECOVERY


@pytest.mark.parametrize("uncertainty", [float("nan"), float("inf"), -0.1, 1.1, None, True])
def test_invalid_uncertainty_never_grants_student_control(uncertainty):
    c = primary()
    d = c.decide(signal(uncertainty=uncertainty))
    assert d.owner == "hold" and d.teacher_request
    assert c.risk_latched
    json.dumps(c.state_dict(), allow_nan=False)


def test_uncertainty_and_unfamiliarity_have_return_hysteresis():
    c = primary(audit_every=1000)
    assert c.choose(0.9) == ("teacher", "uncertainty")
    assert c.choose(0.6)[0] == "teacher"
    assert c.choose(0.1)[0] == "teacher"
    assert c.choose(0.6)[0] == "teacher"  # breaks the low-risk streak
    assert [c.choose(0.1)[0] for _ in range(3)] == ["teacher", "teacher", "student"]
    assert c.choose(0.1, unfamiliar=True)[0] == "teacher"
    assert [c.choose(0.1)[0] for _ in range(3)] == ["teacher", "teacher", "student"]


def test_assisted_success_does_not_erase_failures_or_promote():
    c = primary()
    c.observe_episode(False)
    c.choose(0.99)
    c.observe_episode(True, teacher_assisted=False)  # cannot override internal provenance
    assert c.failures == 1
    c.observe_episode(False)
    c.observe_episode(False)
    assert c.phase == Phase.RECOVERY
    c.choose(0)
    c.observe_episode(True)
    assert c.phase == Phase.RECOVERY and c.good == 0
    assert c.metrics["recovery_successes"] == 1


def test_aborted_episode_and_independent_success():
    c = primary()
    c.observe_episode(False, completed=False)
    assert c.failures == 0
    c.observe_episode(False)
    c.observe_episode(True, teacher_assisted=False)
    assert c.failures == 0


def test_teacher_response_dispatches_once_with_latency_and_one_owner():
    c = primary()
    first = c.decide(signal(uncertainty=0.9))
    assert first.owner == "hold" and first.action is None and first.hold.kind == "pause"
    req = first.teacher_request
    waiting = c.decide(signal(now=10.1, uncertainty=0.9))
    assert waiting.teacher_request is None and waiting.reason == "teacher_pending"
    assert c.calls == 1  # polling is not new evidence or cadence
    response = teacher_response(req)
    ready = c.decide(signal(now=10.2, uncertainty=0.9), response)
    assert ready.owner == "teacher" and ready.action == (0.2,) and ready.hold is None
    assert ready.teacher_latency_seconds == pytest.approx(0.2)
    duplicate = c.decide(signal(now=10.3, uncertainty=0.9), response)
    assert duplicate.owner == "hold" and duplicate.action is None
    assert c.metrics["teacher_actions"] == 1


def test_student_dispatch_once_and_does_not_require_teacher():
    c = primary()
    assert c.decide(signal(teacher_available=False)).owner == "student"
    assert c.decide(signal(now=10.1)).reason == "observation_already_resolved"
    assert c.metrics["student_actions"] == 1


@pytest.mark.parametrize("supports_pause,kind", [(True, "pause"), (False, "stop")])
def test_teacher_unavailable_requests_explicit_environment_hold(supports_pause, kind):
    c = primary()
    d = c.decide(signal(uncertainty=0.9, teacher_available=False, supports_pause=supports_pause))
    assert d.owner == "hold" and d.hold.kind == kind and d.action is None
    assert d.teacher_request is None and d.reason == "teacher_unavailable"


@pytest.mark.parametrize("failure", ["timeout", "error", "unacceptable", "old", "future"])
def test_teacher_failures_never_fall_back_to_rejected_student(failure):
    c = primary(teacher_timeout_seconds=0.5)
    req = c.decide(signal(uncertainty=0.9)).teacher_request
    now, response = 10.2, teacher_response(req)
    if failure == "timeout":
        now = 10.5  # equality is expired
    elif failure == "error":
        response = TeacherResponse(req.request_id, error="network failure")
    elif failure == "unacceptable":
        response = teacher_response(req, accepted=False)
    elif failure == "old":
        response = teacher_response(req, generated_at=9.9)
    else:
        response = teacher_response(req, generated_at=10.3)
    d = c.decide(signal(now=now, uncertainty=0.9), response)
    assert d.owner == "hold" and d.action is None
    assert c.metrics["teacher_failures"] == 1


def test_wrong_response_id_does_not_consume_current_request():
    c = primary()
    req = c.decide(signal(uncertainty=0.9)).teacher_request
    wrong = replace(teacher_response(req), request_id="wrong")
    assert c.decide(signal(now=10.2), wrong).reason == "stale_teacher_response"
    assert c.decide(signal(now=10.3), teacher_response(req)).owner == "teacher"


@pytest.mark.parametrize(
    "context",
    [
        dict(observation_id=1),
        dict(episode_id="other"),
        dict(policy_version=1),
        dict(owner="student"),
    ],
)
def test_matching_request_id_with_wrong_action_context_rejected(context):
    c = primary()
    req = c.decide(signal(uncertainty=0.9)).teacher_request
    assert c.decide(signal(now=10.2), teacher_response(req, **context)).owner == "hold"


def test_late_response_after_observation_change_is_rejected():
    c = primary()
    old = c.decide(signal(uncertainty=0.9)).teacher_request
    next_request = c.decide(signal(1, 10.1, uncertainty=0.9)).teacher_request
    d = c.decide(signal(1, 10.2), teacher_response(old))
    assert d.reason == "stale_teacher_response"
    assert c.decide(signal(1, 10.3), teacher_response(next_request)).owner == "teacher"


def test_old_response_after_episode_reset_cannot_act():
    c = primary()
    old = c.decide(signal(uncertainty=0.9)).teacher_request
    c.observe_episode(False, completed=False)
    d = c.decide(signal(now=10.2, episode_id="episode-1", uncertainty=0.9), teacher_response(old))
    assert d.owner == "hold" and d.teacher_request.request_id != old.request_id


def test_new_version_revokes_pending_teacher_action():
    c = primary()
    req = c.decide(signal(uncertainty=0.9)).teacher_request
    d = c.decide(signal(now=10.2, policy_version=1), teacher_response(req))
    assert d.owner == "hold" and d.teacher_request.policy_version == 1
    assert c.phase == Phase.STARTUP


@pytest.mark.parametrize(
    "candidate",
    [
        None,
        dict(accepted=False),
        dict(action=(float("nan"),)),
        dict(action=()),
        dict(action=-1),
        dict(action=True),
        dict(generated_at=8.0),
        dict(policy_version=99),
    ],
)
def test_invalid_student_action_requests_teacher(candidate):
    c = primary()
    s = signal()
    bad = None if candidate is None else replace(s.student_action, **candidate)
    d = c.decide(replace(s, student_action=bad))
    assert d.owner == "hold" and d.teacher_request


def test_integer_action_supported():
    c = primary()
    s = signal()
    assert c.decide(replace(s, student_action=replace(s.student_action, action=0))).action == 0


def test_event_records_and_switch_counts():
    c = primary(return_patience=1)
    c.decide(signal())
    req = c.decide(signal(1, 11.0, uncertainty=0.9)).teacher_request
    c.decide(signal(1, 11.2, uncertainty=0.9), teacher_response(req, now=11.2))
    c.decide(signal(2, 12.0))
    c.observe_episode(True)
    assert c.metrics["control_switches"] == 2
    assert c.metrics["assisted_successes"] == 1
    event = next(e for e in c.events if e.get("owner") == "teacher")
    assert event["policy_version"] == 0 and event["reason"] == "uncertainty"
    assert event["teacher_latency_seconds"] == pytest.approx(0.2)
    assert event["uncertainty"] == 0.9


def test_state_roundtrip_file_and_copy_isolation(tmp_path):
    c = primary()
    c.choose(0.9)
    c.observe_episode(False)
    state = c.state_dict()
    restored = HandoffController.from_state_dict(state)
    assert restored.state_dict() == state
    state["events"].clear()
    assert c.events
    path = tmp_path / "controller.json"
    c.save(path)
    loaded = HandoffController.load(path)
    assert loaded.state_dict() == c.state_dict()
    assert [loaded.choose(0.1) for _ in range(3)] == [c.choose(0.1) for _ in range(3)]


def test_restoration_discards_pending_requests_and_requires_episode_reset():
    c = primary()
    req = c.decide(signal(uncertainty=0.9)).teacher_request
    restored = HandoffController.from_state_dict(c.state_dict())
    assert restored.owner == "hold" and restored._pending is None
    d = restored.decide(signal(now=10.2), teacher_response(req))
    assert d.reason == "restore_requires_episode_reset" and d.action is None
    restored.observe_episode(False, completed=False)
    d = restored.decide(
        signal(now=10.3, episode_id="new-episode", uncertainty=0.9), teacher_response(req)
    )
    assert d.owner == "hold" and d.teacher_request.request_id != req.request_id


def test_legacy_restore_revokes_unproven_authority():
    legacy = dict(config={}, teacher_success=1.0, phase="student_primary", last_version=7)
    restored = HandoffController.from_state_dict(legacy)
    assert restored.phase == Phase.STARTUP and restored.last_version == 7
    assert restored.choose(0)[0] == "teacher"


@pytest.mark.parametrize(
    "change",
    [
        dict(schema_version=99),
        dict(owner="student"),
        dict(calls=-1),
        dict(validations=999),
        dict(risk_latched="yes"),
        dict(last_version=-2),
    ],
)
def test_malformed_state_rejected(change):
    state = primary().state_dict()
    state.update(change)
    with pytest.raises(ValueError):
        HandoffController.from_state_dict(state)


@pytest.mark.parametrize(
    "change",
    [
        dict(return_patience=0),
        dict(trial_every=True),
        dict(teacher_timeout_seconds=float("nan")),
        dict(uncertainty_return_threshold=0.8),
        dict(demote_success=0.9),
        dict(min_validation_episodes=1.5),
    ],
)
def test_invalid_config_rejected(change):
    with pytest.raises(ValueError):
        HandoffConfig(**change)


def test_clock_regression_and_unclosed_episode_rejected():
    c = primary()
    c.decide(signal())
    with pytest.raises(ValueError, match="clock"):
        c.decide(signal(1, 9.0))
    with pytest.raises(ValueError, match="outcome"):
        c.decide(signal(episode_id="next"))


def test_event_history_is_bounded():
    c = primary(event_history_limit=5)
    for i in range(10):
        c.decide(signal(i, 10.0 + i))
    assert len(c.events) == 5 and c.event_sequence > 5


def test_no_pause_support_aborts_before_teacher_request():
    c = primary()
    d = c.decide(signal(uncertainty=0.9, supports_pause=False))
    assert d.hold.kind == "stop" and d.teacher_request is None
    assert c.metrics["teacher_requests"] == 0


def test_losing_pause_support_cancels_pending_response():
    c = primary()
    req = c.decide(signal(uncertainty=0.9)).teacher_request
    d = c.decide(signal(now=10.2, supports_pause=False), teacher_response(req))
    assert d.owner == "hold" and d.hold.kind == "stop"
    assert c._pending is None


def test_outcome_context_and_restore_abort_enforced():
    c = primary()
    c.decide(signal())
    with pytest.raises(ValueError, match="active episode"):
        c.observe_episode(True, episode_id="other")
    with pytest.raises(ValueError, match="active policy"):
        c.observe_episode(True, policy_version=99)
    restored = HandoffController.from_state_dict(c.state_dict())
    with pytest.raises(ValueError, match="aborted"):
        restored.observe_episode(True)
    restored.observe_episode(False, completed=False)


def test_mock_harness_and_recorded_signal_replay(tmp_path):
    import runpy
    from pathlib import Path

    module = runpy.run_path(str(Path(__file__).parents[1] / "examples/handoff_harness.py"))
    result = module["run_mock_scenario"]()
    assert result["passed"] and not result["learned_robotics_performance"]
    assert result["metrics"]["control_switches"] == 2
    assert result["metrics"]["intervention_successes"] == 1
    assert result["metrics"]["intervention_returns"] == 1
    path = tmp_path / "signals.jsonl"
    events = [
        dict(
            kind="tick",
            episode_id="e",
            observation_id=0,
            policy_version=0,
            now=1.0,
            uncertainty=0.1,
            unfamiliar=False,
            teacher_available=True,
            supports_pause=True,
            request_alias="q1",
        ),
        dict(
            kind="tick",
            episode_id="e",
            observation_id=0,
            policy_version=0,
            now=1.2,
            uncertainty=0.1,
            unfamiliar=False,
            teacher_available=True,
            supports_pause=True,
            response=dict(
                request_id="q1",
                candidate=dict(
                    owner="teacher",
                    episode_id="e",
                    observation_id=0,
                    policy_version=0,
                    generated_at=1.2,
                    action=[0.1],
                    accepted=True,
                ),
            ),
        ),
        dict(kind="episode", success=True, policy_version=0, episode_id="e"),
    ]
    path.write_text("\n".join(json.dumps(e) for e in events))
    result = module["replay_signals"](path)
    assert result["kind"] == "controller_signal_replay"
    assert result["metrics"]["teacher_actions"] == 1
    assert result["metrics"]["assisted_successes"] == 1


def test_completed_episode_identity_cannot_be_reused_after_restore():
    c = primary()
    c.decide(signal())
    c.observe_episode(True, episode_id="episode-0")
    restored = HandoffController.from_state_dict(c.state_dict())
    with pytest.raises(ValueError, match="reused"):
        restored.decide(signal(now=10.1))


def test_candidate_context_does_not_accept_boolean_identifiers():
    c = primary()
    s = signal()
    d = c.decide(replace(s, student_action=replace(s.student_action, observation_id=False)))
    assert d.owner == "hold" and d.teacher_request
