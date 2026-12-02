"""Generate synthetic records for verifying evaluation arithmetic."""

import argparse
import io
import json
from pathlib import Path

from eval_runner import Decision, InvalidPolicyOutput, Transition, run_episode
from experiment import (
    atomic_text,
    bind_protocol,
    digest,
    frozen_condition,
    snapshot_digest,
)


def conditions():
    def condition(name, role, **kw):
        return dict(
            id=name, role=role, policy="team_adapter:make", checkpoint=name, **kw
        )

    cases = [
        condition(f"{method}-{count}", "student", method=method, labels=count)
        for method in ("offline", "opd")
        for count in (4, 8)
    ]
    cases.extend([condition("teacher", "teacher"), condition("handoff", "handoff")])
    for name in ("fixed", "adaptive", "timing-uniform"):
        c = condition(
            name,
            "scheduler",
            lifecycle="continual",
            limits={"teacher_queries": 20, "training_gpu_seconds": 3},
            handoff_threshold=0.65,
            frozen_policy="team_adapter:load_frozen_student",
        )
        c["checkpoint"] = "opd-8"
        cases.append(c)
    return cases


def protocol():
    return dict(
        name="deterministic arithmetic fixture",
        provenance="fixture",
        backend="native_libero",
        suite="libero_object",
        task=0,
        seed=7,
        hardware="synthetic clock",
        max_commands=2,
        native_horizon=2,
        train_starts=[0, 1],
        validation_starts=[30, 31],
        stream_starts=[20, 21, 22, 23],
        test_starts=[40, 41, 42, 43],
        target_success=0.75,
        calibration_condition="offline-4",
        conditions=conditions(),
        comparisons=[["fixed", "adaptive"], ["timing-uniform", "adaptive"]],
    )


def episode(p, c, split, start):
    now = 0

    def advance(ms):
        nonlocal now
        now += ms * 1_000_000

    count = {
        "offline-4": 1,
        "offline-8": 2,
        "opd-4": 2,
        "opd-8": 3,
        "teacher": 4,
        "handoff": 3,
        "fixed": 2,
        "adaptive": 3,
        "timing-uniform": 2,
    }[c["id"]]

    def reset():
        advance(5)
        return 0

    def decide(i):
        if split == "test" and c["id"] == "offline-4" and start == 43:
            raise InvalidPolicyOutput("synthetic missing action")
        source = (
            "teacher"
            if c["role"] == "teacher"
            or (
                c["role"] in ("scheduler", "handoff")
                and start == p[split + "_starts"][0]
                and i == 1
            )
            else "student"
        )
        advance(50 if source == "teacher" else 10)
        return Decision(
            i, source, (source,), c["role"] in ("scheduler", "handoff") and i == 0
        )

    def step(i):
        advance(2)
        success = i == 1 and start - p[split + "_starts"][0] < count
        return Transition(i + 1, success, success, 1)

    sink = io.StringIO()
    meta = {
        k: p[k] for k in ("suite", "task", "seed", "backend", "hardware", "provenance")
    }
    meta.update(
        protocol_hash=digest(p),
        condition=c["id"],
        split=split,
        start=start,
        checkpoint=c["checkpoint"],
    )
    try:
        row = run_episode(
            reset,
            decide,
            step,
            metadata=meta,
            max_commands=2,
            output=sink,
            clock=lambda: now,
        )
    except ValueError:
        row = json.loads(sink.getvalue())
    if c["role"] == "scheduler":
        row["accounting"] = dict(
            training_gpu_seconds=0.5,
            teacher_queries=sum(
                int(e["executed_by"] == "teacher") + int(e["teacher_label_requested"])
                for e in row["commands"]
            ),
        )
    return row


def generate(out):
    p = protocol()
    bind_protocol(out, p)
    for c in p["conditions"]:
        if c["role"] == "scheduler":
            folder = out / ("scheduler-" + c["id"])
            snapshot = folder / "student"
            snapshot.mkdir(parents=True, exist_ok=True)
            atomic_text(snapshot / "fixture.txt", c["id"])
            identity = snapshot_digest(snapshot)
            atomic_text(folder / "snapshot-id.txt", identity + "\n")
            for split, policy in (
                ("stream", c),
                ("test", frozen_condition(c, snapshot, identity)),
            ):
                rows = [
                    episode(p, policy, split, start) for start in p[split + "_starts"]
                ]
                atomic_text(
                    folder / f"{split}-{c['id']}.jsonl",
                    "".join(json.dumps(r) + "\n" for r in rows),
                )
            continue
        for split in ("validation", "test"):
            if split == "validation" and c["role"] != "student":
                continue
            rows = [episode(p, c, split, start) for start in p[split + "_starts"]]
            atomic_text(
                out / f"{split}-{c['id']}.jsonl",
                "".join(json.dumps(r) + "\n" for r in rows),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    generate(ap.parse_args().output)
