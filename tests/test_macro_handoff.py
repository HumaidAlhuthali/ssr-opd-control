"""Actor and freshness checks; these unit fixtures are not robotics evidence."""

import base64
from copy import deepcopy

import numpy as np
import pytest

from ssr_opd.macro_handoff import MacroActionHandoff
from ssr_opd.transition_history import confirmed_transition
from ssr_opd.types import Observation

COMMAND = dict(arm=dict(x=1., y=0., z=0., roll=0., pitch=0., yaw=0.),
               gripper=dict(width=0.))


class Environment:
    def __init__(self):
        image = base64.b64encode(b"\x89PNG\r\n\x1a\nunit-only").decode()
        self.obs = Observation(np.zeros(1), dict(instruction="unit task", images=[image, image],
            state=dict(arm=dict(x=40., y=0., z=20., roll=3.14, pitch=0., yaw=0.),
                       gripper=dict(width=7.7)), native_steps=0, native_step_limit=280,
            gripper_command=1., robot_episode_id="unit", robot_observation_id=0,
            previous_transition=None))
        self.actors = []

    def step_macro_with_actor(self, command, *, actor):
        before = deepcopy(self.obs)
        self.obs.context["native_steps"] += 5
        self.obs.context["robot_observation_id"] += 1
        self.obs.context["previous_transition"] = confirmed_transition(
            before.context, command, self.obs.context, actor, allow_unbounded_actions=True)
        self.actors.append(actor)
        return deepcopy(self.obs), False, False


def session(clock=lambda: 1.):
    env = Environment()
    return env, MacroActionHandoff(env, env.obs, initial_owner="student", clock=clock)


def test_real_dispatch_exclusive_and_fresh_on_student_return():
    env, handoff = session()
    first, _ = handoff.issue_ticket("student", policy_id="student-checkpoint")
    handoff.dispatch(first, COMMAND)
    handoff.select_owner("teacher", reason="explicit experiment intervention")
    teacher, _ = handoff.issue_ticket("teacher", policy_id="teacher-revision")
    handoff.dispatch(teacher, COMMAND)
    handoff.select_owner("student", reason="explicit experiment return")
    last, observation = handoff.issue_ticket("student", policy_id="student-checkpoint")
    assert observation.context["native_steps"] == 10
    assert last.observation_sha256 != first.observation_sha256
    handoff.dispatch(last, COMMAND)
    assert env.actors == ["student", "teacher", "student"]


def test_pending_teacher_cancelled_without_executing_it():
    env, handoff = session()
    handoff.select_owner("teacher", reason="request")
    stale, _ = handoff.issue_ticket("teacher", policy_id="teacher")
    handoff.select_owner("student", reason="external cancellation")
    with pytest.raises(ValueError, match="Reject stale"):
        handoff.dispatch(stale, COMMAND)
    assert env.actors == []


def test_consumed_proposal_cannot_execute_twice():
    env, handoff = session()
    ticket, _ = handoff.issue_ticket("student", policy_id="checkpoint")
    handoff.dispatch(ticket, COMMAND)
    with pytest.raises(ValueError):
        handoff.dispatch(ticket, COMMAND)
    assert env.actors == ["student"]


def test_expired_teacher_action_never_steps_physics():
    now = [0.]
    env, handoff = session(clock=lambda: now[0])
    ticket, _ = handoff.issue_ticket("student", policy_id="checkpoint")
    now[0] = 601.
    with pytest.raises(ValueError):
        handoff.dispatch(ticket, COMMAND)
    assert env.actors == []


def test_physics_error_closes_dispatcher_instead_of_retrying():
    env, handoff = session()
    def fail(*args, **kwargs):
        raise OSError("unknown native execution outcome")
    env.step_macro_with_actor = fail
    ticket, _ = handoff.issue_ticket("student", policy_id="checkpoint")
    with pytest.raises(OSError):
        handoff.dispatch(ticket, COMMAND)
    with pytest.raises(RuntimeError):
        handoff.issue_ticket("student", policy_id="checkpoint")
    assert handoff.events[-1]["status"] == "execution_uncertain_abort"


def test_mutating_proposal_snapshot_does_not_change_current_observation():
    _, handoff = session()
    _, snapshot = handoff.issue_ticket("student", policy_id="checkpoint")
    snapshot.context["state"]["arm"]["x"] = 999
    assert handoff.observation.context["state"]["arm"]["x"] == 40


def test_missing_ticket_is_rejected_without_physics():
    env, handoff = session()
    with pytest.raises(ValueError):
        handoff.dispatch(None, COMMAND)
    assert env.actors == []
