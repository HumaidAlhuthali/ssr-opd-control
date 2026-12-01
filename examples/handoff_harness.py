"""Deterministic controller tests with synthetic signals; no robotics performance claims.

Run with PYTHONPATH=src python examples/handoff_harness.py --output /tmp/handoff.json
Optional --signals input.jsonl replays controller API events (see docs/handoff.md).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from ssr_opd.handoff import (
    ActionCandidate,
    ControlInput,
    HandoffConfig,
    HandoffController,
    Phase,
    TeacherResponse,
    ValidationResult,
)


def _validation(batch, successes=50):
    return ValidationResult(
        0, batch, tuple(f"{batch}:{i}" for i in range(50)), successes, True, 0, 0
    )


def _signal(step, now, uncertainty=0.1, episode="mock-episode"):
    return ControlInput(
        episode,
        step,
        0,
        now,
        uncertainty,
        False,
        True,
        True,
        ActionCandidate("student", episode, step, 0, now, (0.1,), True),
    )


def run_mock_scenario():
    c = HandoffController(HandoffConfig(audit_every=1000, return_patience=2), 1.0)
    decisions = []
    assert c.phase == Phase.STARTUP
    c.observe_validation_result(_validation("startup"))
    assert c.phase == Phase.TRIAL
    c.observe_validation_result(_validation("trial-a"))
    c.observe_validation_result(_validation("trial-b"))
    assert c.phase == Phase.PRIMARY

    def tick(s, response=None):
        d = c.decide(s, response)
        decisions.append(asdict(d))
        return d

    assert tick(_signal(0, 1.0)).owner == "student"
    d = tick(_signal(1, 2.0, 0.95))
    assert d.owner == "hold" and d.teacher_request
    req = d.teacher_request
    assert tick(_signal(1, 2.1, 0.95)).reason == "teacher_pending"
    response = TeacherResponse(
        req.request_id,
        ActionCandidate(
            "teacher", req.episode_id, req.observation_id, req.policy_version, 2.2, (0.2,), True
        ),
    )
    assert tick(_signal(1, 2.2, 0.95), response).owner == "teacher"
    assert tick(_signal(2, 3.0, 0.1)).owner == "hold"  # hysteresis, one low-risk frame
    assert tick(_signal(3, 4.0, 0.1)).owner == "student"
    assert tick(_signal(3, 4.1), response).owner == "hold"  # duplicate/stale response
    c.observe_episode(True)
    assert c.metrics["intervention_successes"] == 1

    # Poor independent performance, not teacher-assisted success, causes demotion.
    c.observe_validation_result(_validation("regression", 10))
    assert c.phase == Phase.RECOVERY
    assert (
        tick(
            replace(
                _signal(0, 5.0, episode="unavailable"),
                teacher_available=False,
                supports_pause=False,
            )
        ).hold.kind
        == "stop"
    )
    c.observe_episode(False, completed=False)

    request = tick(_signal(0, 6.0, episode="timeout")).teacher_request
    assert tick(_signal(0, request.deadline, episode="timeout")).reason == "teacher_timeout"
    c.observe_episode(False, completed=False)

    c.observe_validation_result(_validation("recovery-a"))
    assert c.phase == Phase.RECOVERY
    c.observe_validation_result(_validation("recovery-b"))
    assert c.phase == Phase.PRIMARY
    snapshot = c.state_dict()
    restored = HandoffController.from_state_dict(json.loads(json.dumps(snapshot)))
    assert restored.state_dict() == snapshot and restored.owner == "hold"
    return dict(
        kind="controller_tests",
        learned_robotics_performance=False,
        scenario="synthetic_handoff_transitions_and_transport_faults",
        passed=True,
        checks=[
            "startup/trial/primary",
            "uncertainty takeover and hysteresis",
            "teacher delay and latency",
            "stale/duplicate response rejection",
            "environment stop on unavailability",
            "teacher timeout",
            "reliability demotion and revalidation",
            "independent state restoration",
        ],
        decisions=decisions,
        metrics=c.metrics,
        transitions=c.transitions,
        events=c.events,
    )


def _candidate(value):
    if value is None:
        return None
    value = dict(value)
    if isinstance(value.get("action"), list):
        value["action"] = tuple(value["action"])
    return ActionCandidate(**value)


def replay_signals(path):
    """Replay explicit validation/activate/tick/episode JSONL events; never run a policy."""
    c = HandoffController(HandoffConfig(), 1.0)
    decisions = []
    request_ids = {}
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            kind = event.pop("kind")
            if kind == "activate":
                c.activate_policy(**event)
            elif kind == "validation":
                event["episode_ids"] = tuple(event["episode_ids"])
                c.observe_validation_result(ValidationResult(**event))
            elif kind == "episode":
                c.observe_episode(**event)
            elif kind == "tick":
                alias = event.pop("request_alias", None)
                data = event.pop("response", None)
                response = None
                if data:
                    data = dict(data)
                    data["request_id"] = request_ids.get(data["request_id"], data["request_id"])
                    data["candidate"] = _candidate(data.get("candidate"))
                    response = TeacherResponse(**data)
                event["student_action"] = _candidate(event.get("student_action"))
                d = c.decide(ControlInput(**event), response)
                decisions.append(asdict(d))
                if alias and d.teacher_request:
                    request_ids[alias] = d.teacher_request.request_id
            else:
                raise ValueError(f"Unknown event kind: {kind}")
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f"Invalid recorded event on line {line_number}: {error}") from error
    return dict(
        kind="controller_signal_replay",
        learned_robotics_performance=False,
        source=str(path),
        decisions=decisions,
        metrics=c.metrics,
        transitions=c.transitions,
        events=c.events,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--signals", type=Path)
    args = parser.parse_args()
    result = replay_signals(args.signals) if args.signals else run_mock_scenario()
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")
        print(
            json.dumps(
                {key: result[key] for key in ("kind", "learned_robotics_performance", "metrics")},
                indent=2,
            )
        )
        print(f"Detailed controller events: {args.output}")
    else:
        print(output)


if __name__ == "__main__":
    main()
