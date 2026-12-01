"""Explicit actor switching at paused simulator macro-action boundaries.

The caller selects authority (for example an externally configured experiment
or the separate scheduler). This dispatcher grants no deployment qualification
and does not change HandoffController's existing admission rules. Calls must be
serialized. It cannot interrupt an already executing macro or control a robot
whose state evolves during a pending teacher response.
"""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from dataclasses import dataclass

from .pear import decode_macro_action
from .transition_history import (
    PRIOR_KEY,
    confirmed_transition,
    observation_binding,
    validate_transition_context,
)


@dataclass(frozen=True)
class ActionTicket:
    owner: str
    policy_id: str
    generation: int
    observation_sha256: str
    issued_at: float
    expires_at: float


class MacroActionHandoff:
    """At most one pending proposal and one actual actor per executed macro."""

    def __init__(self, environment, observation, *, initial_owner, clock=time.monotonic,
                 response_timeout=600.):
        if initial_owner not in ("student", "teacher"):
            raise ValueError("Select an explicit initial actor")
        if (type(response_timeout) not in (int, float) or not math.isfinite(response_timeout)
                or not 0 < response_timeout <= 600):
            raise ValueError("Response timeout must be positive and at most600seconds")
        validate_transition_context(observation.context, allow_unbounded_actions=True)
        self.environment = environment
        self.observation = deepcopy(observation)
        self.owner, self.clock = initial_owner, clock
        self.response_timeout = response_timeout
        self.generation = 0
        self.pending = None
        self.executing = False
        self.closed = False
        self.events = []

    def select_owner(self, owner, *, reason):
        if self.closed or self.executing:
            raise RuntimeError("Switch only at a live paused macro boundary")
        if owner not in ("student", "teacher") or not isinstance(reason, str) or not reason:
            raise ValueError("An explicit actor and reason are required")
        previous = self.owner
        cancelled = self.pending is not None
        self.pending = None
        self.owner = owner
        self.generation += 1  # Even a same-actor policy replacement invalidates old proposals.
        self.events.append(dict(event="owner_selected", previous=previous, owner=owner,
                           reason=reason, cancelled_pending=cancelled,
                           generation=self.generation,
                           observation_sha256=observation_binding(self.observation.context)))

    def issue_ticket(self, owner, *, policy_id):
        if self.closed or self.executing or self.pending is not None:
            raise RuntimeError("No new proposal while closed, executing or pending")
        if owner != self.owner:
            raise ValueError("Only the selected actor may propose an action")
        if not isinstance(policy_id, str) or not 1 <= len(policy_id) <= 128:
            raise ValueError("A concrete policy identity is required")
        now = self.clock()
        if not math.isfinite(now):
            raise ValueError("Invalid local monotonic clock")
        self.pending = ActionTicket(owner, policy_id, self.generation,
                                    observation_binding(self.observation.context),
                                    now, now + self.response_timeout)
        return self.pending, deepcopy(self.observation)

    def dispatch(self, ticket, raw_command):
        now = self.clock()
        if (not isinstance(ticket, ActionTicket) or self.closed or self.executing
                or ticket != self.pending
                or ticket.owner != self.owner or ticket.generation != self.generation
                or ticket.observation_sha256 != observation_binding(self.observation.context)
                or not math.isfinite(now) or not ticket.issued_at <= now <= ticket.expires_at):
            raise ValueError("Reject stale, cancelled, expired or wrong-owner proposal")
        command = decode_macro_action("```json\n" + json.dumps(raw_command, allow_nan=False)
                                      + "\n```")
        before = deepcopy(self.observation)
        self.pending = None  # Consume before calling physics: no duplicate dispatch after an error.
        self.executing = True
        event = dict(event="macro_dispatch", owner=ticket.owner, policy_id=ticket.policy_id,
                     generation=ticket.generation, before_sha256=ticket.observation_sha256,
                     requested_action=command, status="submitted",
                     proposal_seconds=now - ticket.issued_at)
        self.events.append(event)
        try:
            observation, done, success = self.environment.step_macro_with_actor(
                command, actor=ticket.owner)
            expected = confirmed_transition(before.context, command, observation.context,
                                            ticket.owner, allow_unbounded_actions=True)
            if observation.context[PRIOR_KEY] != expected:
                raise RuntimeError("Environment did not confirm the dispatched actor/action")
            self.observation = deepcopy(observation)
            self.generation += 1
            self.closed = bool(done or success)
            event.update(status="confirmed", after_sha256=observation_binding(observation.context),
                         native_steps=observation.context["native_steps"],
                         done=bool(done), success=bool(success))
            return deepcopy(observation), bool(done), bool(success)
        except BaseException as exc:
            self.closed = True
            event.update(status="execution_uncertain_abort", error=type(exc).__name__)
            raise
        finally:
            self.executing = False
