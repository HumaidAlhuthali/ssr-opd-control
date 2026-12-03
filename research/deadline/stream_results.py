"""Audit fresh-label training, action delays and native eligibility in the eight-start stream."""

import argparse
import base64
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from audit import ROOT, paired_outcomes, read_trace


def report(file, checkpoint=None):
    d = read_trace(file)
    runs = d["runs"]
    if set(runs) != {str(i) for i in range(2, 10)}:
        raise ValueError("Incomplete practice panel")
    digest = (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if checkpoint is not None
        else read_trace(ROOT / "local-23/report.json")["hashes"]["mixed"]
    )
    if digest != d["checkpoint"]:
        raise ValueError("Unexpected starting head")
    times = []
    events = []
    frames = {}
    temperatures = []
    for i in range(2, 10):
        r = runs[str(i)]
        frame = tuple(r["frame"])
        if frame in frames or not r["tokens"] or not r["trace"] or type(r["success"]) is not bool:
            raise ValueError("Duplicate or incomplete rollout")
        frames[frame] = i
        for j, t in enumerate(r["trace"]):
            times.append(t["dispatch_ms"])
            if d.get("thermal_limit"):
                reading = t["telemetry"]
                if not reading["valid"] or reading["source"] != "nvml":
                    raise ValueError("Missing telemetry")
                temperatures.append(reading["temperature_c"])
            during = 2 <= j < 2 + r["actions_during_teacher"]
            when = "during_teacher" if during else "other_control"
            for op in t.get("maintenance", []):
                events.append((i, when, op))
    if not all(math.isfinite(x) and x >= 0 for x in times):
        raise ValueError("Invalid delays")
    events.extend((10, "after", op) for op in d["after"])
    labels = set()
    updates = Counter()
    refusals = Counter()
    probes = []
    for i, when, op in events:
        if "error" in op:
            raise ValueError(op["error"])
        if not op["executed"]:
            refusals[op["gate"]["reason"]] += 1
            continue
        if not op["gate"]["admitted"]:
            raise ValueError("Admission was bypassed")
        r = op["result"]
        if op["kind"] == "probe":
            probes.append(r)
            continue
        frame = tuple(r["sample"])
        if (
            r["source"] != "returned_teacher_label"
            or not math.isfinite(r["loss"])
            or frame in labels
            or frames[frame] > i
            or (frames[frame] == i and when == "during_teacher")
        ):
            raise ValueError("Duplicate, premature or unexpected training sample")
        labels.add(frame)
        updates[when] += 1
    if len(labels) + d["queued"] != len(frames):
        raise ValueError("Unaccounted label")
    verdict = None
    panel = d.get("panel")
    if panel:
        outcomes = {}
        for arm in ("parent", "child"):
            rows = panel[arm]
            if set(rows) != {str(i) for i in range(10, 30)} or any(
                not r["commands"] or type(r["success"]) is not bool for r in rows.values()
            ):
                raise ValueError("Incomplete validation")
            outcomes[arm] = {int(k): r["success"] for k, r in rows.items()}
        contrast = paired_outcomes(outcomes["parent"], outcomes["child"])
        deploy = panel["decision"]["verdict"] == "promote"
        if deploy != (contrast["candidate"] >= contrast["baseline"] + 2):
            raise ValueError("Incorrect native validation decision")
        if deploy:
            weight = base64.b64decode(panel["checkpoint_base64"], validate=True)
            if hashlib.sha256(weight).hexdigest() != panel["sha256"]:
                raise ValueError("Invalid accepted checkpoint")
        verdict = dict(deploy=deploy, paired=contrast, seconds=panel["elapsed_seconds"])
    if bool(d["active_version"]) != bool(verdict and verdict["deploy"]):
        raise ValueError("Unexpected published version")
    return dict(
        n=len(times),
        late=sum(t > 220 for t in times),
        worst_ms=max(times),
        successes=sum(r["success"] for r in runs.values()),
        gpu_peak_gib=d["peak_bytes"] / 2**30,
        temperature_range=[min(temperatures), max(temperatures)] if temperatures else None,
        updates=updates,
        refusals=refusals,
        probes=probes,
        queued=d["queued"],
        profiles=d.get("profiles"),
        panel=verdict,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=ROOT / "gated.json")
    parser.add_argument("--checkpoint", type=Path, help="Starting head for a new stream")
    args = parser.parse_args()
    print(json.dumps(report(args.source, args.checkpoint), allow_nan=False, indent=2))
