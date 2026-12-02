"""Capture simulator observations once, then time identical requests with updates off and on."""

import argparse
import copy
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from experiment import atomic_text, digest, load_protocol
from simulation import Simulation, accounting_delta, close_policy, counters, make_policy


def capture(p, c, start, length, path, interval_ms=None):
    if start not in p["validation_starts"] + p["test_starts"] or length < 1:
        raise ValueError("choose a held-out start and a positive length")
    arrays = {}

    def pack(value):
        if isinstance(value, dict):
            return {k: pack(v) for k, v in value.items()}
        key = f"a{len(arrays)}"
        a = np.asarray(value)
        if a.dtype.kind not in "biufUS":
            raise ValueError(f"unsupported observation dtype {a.dtype}")
        arrays[key] = a.copy()
        return key

    sim = Simulation(
        p["suite"],
        p["task"],
        p["seed"],
        p["backend"],
        p["native_horizon"],
        p.get("pace_native", False),
    )
    policy = None
    frames = []
    try:
        policy = make_policy(c, sim.instruction, p["backend"], interval_ms)
        begin = getattr(policy, "begin_episode", None)
        if begin:
            begin(start=start, seed=p["seed"])
        obs = sim.reset(start)
        for _ in range(min(length, p["max_commands"])):
            obs = sim.view(obs)
            frames.append(pack(obs))
            transition = sim.step(sim.prepare(policy(obs)).command)
            if transition.done:
                break
            obs = transition.observation
    finally:
        try:
            if policy is not None:
                close_policy(policy)
        finally:
            sim.close()
    header = dict(
        protocol=digest(p),
        backend=p["backend"],
        start=start,
        seed=p["seed"],
        source=c["id"],
        instruction=sim.instruction,
        frames=frames,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            np.savez_compressed(f, header=json.dumps(header), **arrays)
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, path)


def load_trace(path):
    with np.load(path, allow_pickle=False) as data:
        header = json.loads(str(data["header"]))

        def unpack(node):
            if isinstance(node, dict):
                return {k: unpack(v) for k, v in node.items()}
            a = data[node]
            return a.item() if a.ndim == 0 else a

        frames = [unpack(x) for x in header.pop("frames")]
    return header, frames


def replay(p, c, path, interval_ms, warmup, repeats, calibration_source="explicit"):
    from simulation import prepare_command

    if (
        not math.isfinite(interval_ms)
        or interval_ms <= 0
        or repeats < 2
        or repeats % 2
        or warmup < 0
    ):
        raise ValueError(
            "positive interval, nonnegative warm-up, and an even repeat count >=2 required"
        )
    h, frames = load_trace(path)
    if h["protocol"] != digest(p) or warmup >= len(frames):
        raise ValueError("incompatible trace or no observations after warm-up")
    # Preload every frame. The measured stream has fixed arrivals even when a prior call overruns.
    modes = []
    for rep in range(repeats):
        for enabled in (False, True) if rep % 2 == 0 else (True, False):
            policy = make_policy(c, h["instruction"], p["backend"], interval_ms)
            try:
                configure = getattr(policy, "configure_replay", None)
                if configure is None and c["policy"] != "noop":
                    raise ValueError("replay adapters must implement configure_replay")
                if configure:
                    configure(training_enabled=enabled, promote_updates=False)
                begin = getattr(policy, "begin_episode", None)
                if begin:
                    begin(start=h["start"], seed=h["seed"])
                inputs = copy.deepcopy(frames)
                for obs in inputs[:warmup]:
                    prepare_command(policy(obs), p["backend"])
                before = counters(policy)
                origin = time.perf_counter_ns()
                moves = []
                for i, obs in enumerate(inputs[warmup:]):
                    due = origin + round(i * interval_ms * 1e6)
                    wait = (due - time.perf_counter_ns()) / 1e9
                    if wait > 0:
                        time.sleep(wait)
                    entered = time.perf_counter_ns()
                    d = prepare_command(policy(obs), p["backend"])
                    issued = time.perf_counter_ns()
                    moves.append(
                        dict(
                            frame=i + warmup,
                            executed_by=d.executed_by,
                            command_sha256=digest(d.command),
                            service_ms=(issued - entered) / 1e6,
                            response_ms=(issued - due) / 1e6,
                            late=issued - due > interval_ms * 1e6,
                        )
                    )
                modes.append(
                    dict(
                        repeat=rep,
                        training=enabled,
                        commands=moves,
                        accounting=accounting_delta(before, counters(policy)),
                    )
                )
            finally:
                close_policy(policy)

    def avg(rows, key):
        return sum(v[key] for v in rows) / len(rows)

    deltas = []
    for rep in range(repeats):
        a, b = sorted(
            (r for r in modes if r["repeat"] == rep), key=lambda x: x["training"]
        )
        # Unmatched actions can reflect routing or weight changes and confound attribution.
        matched = all(
            (x["executed_by"], x["command_sha256"])
            == (y["executed_by"], y["command_sha256"])
            for x, y in zip(a["commands"], b["commands"], strict=True)
        )
        gpu_off = a["accounting"].get("training_gpu_seconds")
        gpu_on = b["accounting"].get("training_gpu_seconds")
        evidence = (
            "unknown"
            if gpu_off is None or gpu_on is None
            else ("verified" if gpu_off == 0 and gpu_on > 0 else "no contrast")
        )
        deltas.append(
            dict(
                repeat=rep,
                matched_actions=matched,
                training_contrast=evidence,
                mean_added_service_ms=avg(b["commands"], "service_ms")
                - avg(a["commands"], "service_ms"),
                mean_added_response_ms=avg(b["commands"], "response_ms")
                - avg(a["commands"], "response_ms"),
                change_in_late_fraction=avg(b["commands"], "late")
                - avg(a["commands"], "late"),
            )
        )
    return dict(
        provenance=p["provenance"],
        comparison="A/A no-op timing control"
        if c["policy"] == "noop"
        else "training on/off",
        trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        condition=c["id"],
        protocol_hash=digest(p),
        interval_ms=interval_ms,
        interval_source=calibration_source,
        warmup=warmup,
        paired_differences=deltas,
        runs=modes,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["capture", "compare"])
    ap.add_argument("protocol", type=Path)
    ap.add_argument("condition")
    ap.add_argument("trace", type=Path)
    ap.add_argument("--start", type=int)
    ap.add_argument("--length", type=int, default=32)
    ap.add_argument("--interval-ms", type=float)
    ap.add_argument(
        "--calibration", type=Path, help="analysis summary.json from this protocol"
    )
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    p = load_protocol(args.protocol)
    c = next((x for x in p["conditions"] if x["id"] == args.condition), None)
    if c is None:
        ap.error("unknown condition")
    if args.mode == "capture":
        capture(
            p,
            c,
            p["validation_starts"][0] if args.start is None else args.start,
            args.length,
            args.trace,
            args.interval_ms,
        )
    else:
        if not args.output or (args.interval_ms is None) == (args.calibration is None):
            ap.error(
                "specify --output and exactly one of --interval-ms or --calibration"
            )
        interval = args.interval_ms
        source = "explicit"
        if args.calibration:
            s = json.loads(args.calibration.read_text())
            if s["protocol_hash"] != digest(p):
                ap.error("calibration protocol differs")
            interval = s["interval_ms"]
            source = "validation p95"
        result = replay(p, c, args.trace, interval, args.warmup, args.repeats, source)
        atomic_text(args.output, json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
