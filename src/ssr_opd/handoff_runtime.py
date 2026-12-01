"""Synchronous action arbitration while a LIBERO observation is paused.

The caller owns the simulator and may step it only after receiving a non-hold
decision. This adapter is not suitable for a robot whose state keeps evolving
while a teacher request is outstanding.
"""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import replace

import numpy as np

from .handoff import ActionCandidate, ControlInput, Decision, HandoffController, TeacherResponse
from .pear import encode_action
from .teacher_actions import teacher_action
from .types import Observation, Teacher


def _robot_action(action) -> tuple[float, ...]:
    """Check exactly the command semantics used by the real LIBERO adapter.

    The returned proposal stays normalized; encode_action applies the same
    execution clipping to student and teacher proposals when the caller steps.
    """
    values = np.array(action, dtype=np.float64, copy=True)
    encode_action(values)
    return tuple(map(float, values))


def resolve_robot_handoff(
    controller: HandoffController,
    teacher: Teacher | None,
    observation: Observation,
    student_action,
    uncertainty: float,
    unfamiliar: bool,
    rng: np.random.Generator,
    *,
    episode_id: str,
    observation_id: int,
    policy_version: int,
    clock=None,
) -> tuple[Decision, int, int]:
    """Return ``(decision, teacher_queries, holds)`` without advancing physics.

    The immutable context identifiers must describe the caller's current paused
    observation. Advance observation_id after every executed action and report
    each episode outcome to the controller before using a new episode_id.

    A teacher wait produces one explicit hold. Failed/late supervision produces
    another hold, with no action; the caller must abort that rollout rather than
    inventing a zero command or dispatching the rejected student proposal.
    The teacher client's own transport timeout must bound this synchronous call.
    """
    clock = time.monotonic if clock is None else clock
    now = clock()
    try:
        proposed = _robot_action(student_action)
    except (TypeError, ValueError, OverflowError):
        candidate = None
    else:
        candidate = ActionCandidate(
            "student", episode_id, observation_id, policy_version, now, proposed, accepted=True
        )
    signal = ControlInput(
        episode_id=episode_id,
        observation_id=observation_id,
        policy_version=policy_version,
        now=now,
        # Normalize NumPy scalars without turning malformed bool/string signals
        # into apparently valid low risk. The controller routes invalid signals
        # to teacher supervision (or an explicit hold if unavailable).
        uncertainty=uncertainty.item() if isinstance(uncertainty, np.generic) else uncertainty,
        unfamiliar=unfamiliar.item() if isinstance(unfamiliar, np.generic) else unfamiliar,
        teacher_available=teacher is not None,
        supports_pause=True,
        student_action=candidate,
    )
    decision = controller.decide(signal)
    holds = int(decision.owner == "hold")
    request = decision.teacher_request
    if request is None:
        return decision, 0, holds

    # This path is exclusive with dispatch. No env.step can occur while act()
    # runs; a private snapshot also prevents teacher code from modifying the
    # caller's observation. Only the matching request context can return authority.
    if decision.owner != "hold" or decision.hold is None or decision.hold.kind != "pause":
        raise RuntimeError("Teacher supervision requires an acknowledged simulator pause")
    snapshot = deepcopy(observation)
    try:
        action = _robot_action(teacher_action(teacher, snapshot, rng))
        received_at = clock()
        response = TeacherResponse(
            request.request_id,
            ActionCandidate(
                "teacher",
                request.episode_id,
                request.observation_id,
                request.policy_version,
                received_at,
                action,
                accepted=True,
            ),
        )
    except Exception as exc:
        received_at = clock()
        response = TeacherResponse(
            request.request_id, error=f"{type(exc).__name__}: {exc}"
        )
    decision = controller.decide(replace(signal, now=received_at), response)
    return decision, 1, holds + int(decision.owner == "hold")
