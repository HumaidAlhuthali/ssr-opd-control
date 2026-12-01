"""Paused-simulator adapter checks with the real controller and a fake teacher."""

import numpy as np
import pytest

from ssr_opd.handoff import HandoffConfig, HandoffController, Phase, ValidationResult
from ssr_opd.handoff_runtime import resolve_robot_handoff
from ssr_opd.types import Observation, TeacherTarget


class Clock:
    now = 10.0

    def __call__(self):
        return self.now


def primary(**settings):
    controller = HandoffController(HandoffConfig(**settings), 1)
    for batch in range(3):
        controller.observe_validation_result(
            ValidationResult(
                7, f"batch-{batch}", tuple(f"{batch}:{i}" for i in range(50)),
                50, True, 0, 0,
            )
        )
    assert controller.phase == Phase.PRIMARY
    return controller


def resolve(controller, teacher, clock, observation=None, **kwargs):
    settings = dict(
        student_action=np.zeros(7), uncertainty=.9, unfamiliar=False,
        episode_id="test-trial-40", observation_id=0, policy_version=7,
    )
    settings.update(kwargs)
    return resolve_robot_handoff(
        controller, teacher,
        observation if observation is not None else Observation(np.zeros(3)),
        rng=np.random.default_rng(0), clock=clock, **settings,
    )


def test_matching_teacher_action_executes_only_after_paused_response():
    controller = primary(teacher_timeout_seconds=5, max_action_age_seconds=.1)
    clock = Clock()
    observation = Observation(np.array([1., 2., 3.]), {"state": {"z": 1}})

    class Teacher:
        def act(self, snapshot):
            request = controller._pending
            assert controller.owner == "hold"
            assert request.episode_id == "test-trial-40"
            assert request.observation_id == 0 and request.policy_version == 7
            assert controller.metrics["teacher_actions"] == 0
            snapshot.features[:] = 99
            snapshot.context["state"]["z"] = 999
            clock.now += 3
            return np.full(7, .25)

        def label(self, snapshot):
            pytest.fail("Control must use one action, not a distributional label")

    decision, queries, holds = resolve(controller, Teacher(), clock, observation)
    assert decision.owner == "teacher" and decision.action == (.25,) * 7
    assert decision.teacher_latency_seconds == pytest.approx(3)
    assert (queries, holds) == (1, 1)
    assert controller.metrics["teacher_requests"] == controller.metrics["teacher_actions"] == 1
    assert controller.metrics["holds"] == 1
    np.testing.assert_array_equal(observation.features, [1, 2, 3])
    assert observation.context["state"]["z"] == 1


def test_timeout_never_dispatches_late_teacher_or_rejected_student():
    controller = primary(teacher_timeout_seconds=5)
    clock = Clock()

    class SlowTeacher:
        def act(self, snapshot):
            clock.now += 5
            return np.ones(7)

    decision, queries, holds = resolve(controller, SlowTeacher(), clock)
    assert decision.owner == "hold" and decision.action is None
    assert decision.reason == "teacher_timeout" and decision.hold.kind == "pause"
    assert decision.teacher_latency_seconds == 5
    assert (queries, holds) == (1, 2)
    assert controller.metrics["teacher_failures"] == 1
    assert controller.metrics["student_actions"] == controller.metrics["teacher_actions"] == 0


@pytest.mark.parametrize("failure", [RuntimeError("connection closed"), "bad_dimensions"])
def test_transport_or_command_error_remains_a_hold(failure):
    controller = primary()
    clock = Clock()

    class BrokenTeacher:
        def act(self, snapshot):
            if isinstance(failure, Exception):
                raise failure
            return np.ones(6)

        def label(self, snapshot):
            pytest.fail("A failed action must never retry through the labeling API")

    decision, queries, holds = resolve(controller, BrokenTeacher(), clock)
    assert decision.owner == "hold" and decision.action is None
    assert decision.reason == "teacher_failed"
    assert (queries, holds) == (1, 2)
    assert controller.metrics["teacher_failures"] == 1


def test_student_dispatch_does_not_query_teacher():
    class ForbiddenTeacher:
        def label(self, snapshot):
            raise AssertionError("Teacher must not be called")

    controller = primary()
    decision, queries, holds = resolve(controller, ForbiddenTeacher(), Clock(), uncertainty=.1)
    assert decision.owner == "student" and decision.action == (0.,) * 7
    assert (queries, holds) == (0, 0)
    assert controller.metrics["teacher_requests"] == 0


@pytest.mark.parametrize("uncertainty", [False, np.bool_(False), None, "0.0"])
def test_invalid_uncertainty_is_not_coerced_into_student_authority(uncertainty):
    class Teacher:
        def act(self, snapshot):
            return np.ones(7)

    controller = primary()
    decision, queries, holds = resolve(
        controller, Teacher(), Clock(), uncertainty=uncertainty,
    )
    assert decision.owner == "teacher" and decision.reason == "unfamiliar_or_invalid"
    assert (queries, holds) == (1, 1)
    assert controller.metrics["student_actions"] == 0


def test_numpy_scalar_uncertainty_retains_valid_student_authority():
    decision, queries, holds = resolve(primary(), None, Clock(), uncertainty=np.float32(.1))
    assert decision.owner == "student" and (queries, holds) == (0, 0)


@pytest.mark.parametrize("unfamiliar", [None, 0, np.int64(0), ""])
def test_invalid_unfamiliar_flag_cannot_be_coerced_into_in_distribution(unfamiliar):
    controller = primary()
    before = controller.state_dict()
    with pytest.raises(ValueError, match="unfamiliarity.*booleans"):
        resolve(controller, None, Clock(), uncertainty=.1, unfamiliar=unfamiliar)
    assert controller.state_dict() == before


def test_numpy_boolean_unfamiliar_flag_preserves_valid_input():
    decision, queries, holds = resolve(
        primary(), None, Clock(), uncertainty=.1, unfamiliar=np.bool_(False),
    )
    assert decision.owner == "student" and (queries, holds) == (0, 0)


def test_unavailable_teacher_never_returns_a_zero_command():
    decision, queries, holds = resolve(primary(), None, Clock())
    assert decision.owner == "hold" and decision.action is None
    assert decision.reason == "teacher_unavailable"
    assert (queries, holds) == (0, 1)


def test_resolved_or_stale_observation_cannot_dispatch_again():
    controller, clock = primary(), Clock()
    decision, _, _ = resolve(controller, None, clock, uncertainty=.1, observation_id=2)
    assert decision.owner == "student"
    repeated, queries, holds = resolve(
        controller, None, clock, uncertainty=.1, observation_id=2
    )
    assert repeated.reason == "observation_already_resolved" and repeated.action is None
    assert (queries, holds) == (0, 1)
    with pytest.raises(ValueError, match="Observation IDs"):
        resolve(controller, None, clock, observation_id=1)
    with pytest.raises(ValueError, match="Stale policy"):
        resolve(controller, None, clock, observation_id=3, policy_version=6)


def test_invalid_student_command_requires_fresh_teacher_supervision():
    class Teacher:
        def label(self, snapshot):
            return TeacherTarget("samples", np.full((2, 7), .5))

    decision, queries, holds = resolve(
        primary(), Teacher(), Clock(), uncertainty=.1, student_action=[float("nan")] * 7
    )
    assert decision.owner == "teacher" and decision.action == (.5,) * 7
    assert decision.reason == "student_unacceptable_action"
    assert (queries, holds) == (1, 1)


def test_episode_outcome_releases_context_before_next_episode():
    controller, clock = primary(), Clock()
    resolve(controller, None, clock, uncertainty=.1)
    controller.observe_episode(True, policy_version=7, episode_id="test-trial-40")
    decision, queries, holds = resolve(
        controller, None, clock, uncertainty=.1, episode_id="test-trial-41"
    )
    assert decision.owner == "student" and (queries, holds) == (0, 0)
