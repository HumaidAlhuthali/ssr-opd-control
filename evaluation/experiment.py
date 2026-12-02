"""Run a locked experiment protocol on disjoint validation and test starts."""

import argparse
import contextlib
import fcntl
import hashlib
import io
import json
import math
import os
import platform
import re
import tempfile
from pathlib import Path

from eval_runner import InvalidPolicyOutput, run_episode
from simulation import Simulation, accounting_delta, close_policy, counters, make_policy
from update_timing import UpdateTimer


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def load_protocol(path):
    p = json.loads(Path(path).read_text())
    splits = [p[k] for k in ("train_starts", "validation_starts", "test_starts")]
    if "stream_starts" in p:
        splits.append(p["stream_starts"])
    ids = [n for group in splits for n in group]
    if (
        not all(splits)
        or len(set(ids)) != len(ids)
        or any(type(n) is not int or not 0 <= n < 50 for n in ids)
    ):
        raise ValueError("expected nonempty, disjoint LIBERO start lists")
    if p["backend"] not in ("native_libero", "pear_waypoint") or p[
        "provenance"
    ] not in ("fixture", "infrastructure", "model"):
        raise ValueError("unknown backend or provenance")
    if any(
        type(p[k]) is not int or p[k] < 1 for k in ("max_commands", "native_horizon")
    ):
        raise ValueError("horizons must be positive integers")
    if not 0 < p["target_success"] <= 1 or not p["hardware"]:
        raise ValueError("set target_success and hardware")
    if type(p.get("pace_native", False)) is not bool:
        raise ValueError("pace_native must be boolean")
    conditions = {c["id"]: c for c in p["conditions"]}
    if len(conditions) != len(p["conditions"]) or not all(
        re.fullmatch(r"[\w-]+", x) for x in conditions
    ):
        raise ValueError("condition names must be unique filename-safe identifiers")
    cal = conditions[p["calibration_condition"]]
    if cal["role"] not in ("student", "baseline") or (
        p["provenance"] == "model" and cal["role"] != "student"
    ):
        raise ValueError(
            "calibrate with an unassisted student or an infrastructure baseline"
        )
    for c in conditions.values():
        if (
            c["role"] not in ("student", "teacher", "handoff", "scheduler", "baseline")
            or not c.get("checkpoint")
            or not c.get("policy")
        ):
            raise ValueError("specify role, policy and checkpoint for each condition")
        if p["provenance"] == "model" and c["policy"] == "noop":
            raise ValueError("no-op is an infrastructure control")
        if c["role"] == "student" and (
            not c.get("method") or type(c.get("labels")) is not int or c["labels"] < 0
        ):
            raise ValueError(
                "student checkpoints need method and distinct training label count"
            )
        if c.get("lifecycle", "independent") not in ("independent", "continual"):
            raise ValueError("unknown policy lifecycle")
        if c["role"] == "scheduler":
            if (
                not p.get("stream_starts")
                or not c.get("frozen_policy")
                or not c.get("frozen_policy").count(":") == 1
            ):
                raise ValueError(
                    "scheduler needs disjoint stream starts and a frozen student loader"
                )

            if c.get("lifecycle") != "continual" or set(c.get("limits", {})) != {
                "teacher_queries",
                "training_gpu_seconds",
            }:
                raise ValueError(
                    "scheduler must share one budget across the full continual stream"
                )
            if not math.isfinite(c["handoff_threshold"]):
                raise ValueError("invalid handoff threshold")
        if (
            c["role"] == "student"
            and c.get("lifecycle", "independent") != "independent"
        ):
            raise ValueError(
                "checkpoint evaluations must use fixed unassisted students"
            )
    points = [
        (c["method"], c["labels"])
        for c in conditions.values()
        if c["role"] == "student"
    ]
    if len(set(points)) != len(points):
        raise ValueError("duplicate method and label count")
    for pair in p.get("comparisons", []):
        a, b = (conditions[k] for k in pair)
        if a is b:
            raise ValueError("cannot pair a condition with itself")
        if "scheduler" in (a["role"], b["role"]):
            for key in ("limits", "handoff_threshold", "checkpoint", "lifecycle"):
                if key not in a or a[key] != b.get(key):
                    raise ValueError(f"scheduler comparison requires equal {key}")
            for k in ("teacher_queries", "training_gpu_seconds"):
                limit = a["limits"][k]
                if (
                    type(limit) not in (float, int)
                    or not math.isfinite(limit)
                    or limit < 0
                ):
                    raise ValueError(f"invalid budget {k}")
    return p


@contextlib.contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / ("." + path.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def bind_protocol(out, p):
    path = out / "protocol.json"
    with exclusive(path):
        if path.exists():
            if json.loads(path.read_text()) != p:
                raise ValueError("this run directory belongs to a different protocol")
        else:
            atomic_text(path, json.dumps(p, indent=2) + "\n")


def run_condition(p, c, split, out, interval_ms=None, snapshot_dir=None):
    if c["role"] == "scheduler" and split != "stream":
        raise ValueError("continual training requires disjoint stream starts")
    path = out / f"{split}-{c['id']}.jsonl"
    with exclusive(path):
        if path.exists():
            read_group(path, p, c, split)
            return
        sim = Simulation(
            p["suite"],
            p["task"],
            p["seed"],
            p["backend"],
            p["native_horizon"],
            p.get("pace_native", False),
        )
        records = []
        policy = None
        try:
            for start in p[f"{split}_starts"]:
                if policy is None:
                    policy = make_policy(c, sim.instruction, p["backend"], interval_ms)
                attach = getattr(policy, "attach_update_timer", None)
                timer = UpdateTimer() if attach else None
                if attach:
                    attach(timer.measure)
                before = counters(policy)
                begin = getattr(policy, "begin_episode", None)
                if begin:
                    begin(start=start, seed=p["seed"])
                sink = io.StringIO()
                meta = dict(
                    protocol_hash=digest(p),
                    condition=c["id"],
                    split=split,
                    start=start,
                    suite=p["suite"],
                    task=p["task"],
                    seed=p["seed"],
                    backend=p["backend"],
                    hardware=p["hardware"],
                    checkpoint=c["checkpoint"],
                    platform=platform.platform(),
                    provenance=p["provenance"],
                )
                try:
                    record = run_episode(
                        lambda: sim.reset(start),
                        lambda obs: sim.prepare(policy(sim.view(obs))),
                        sim.step,
                        metadata=meta,
                        max_commands=p["max_commands"],
                        output=sink,
                    )
                except Exception as exc:
                    if not sink.getvalue():
                        raise
                    record = json.loads(sink.getvalue())
                    if not isinstance(exc, InvalidPolicyOutput):
                        atomic_text(
                            path.with_suffix(".failed.jsonl"),
                            "".join(json.dumps(r) + "\n" for r in records + [record]),
                        )
                        raise
                end = getattr(policy, "end_episode", None)
                if end:
                    end(status=record["status"], start=start)
                record["accounting"] = accounting_delta(before, counters(policy))
                if timer:
                    record["training_updates"] = timer.finish(record["clock_origin_ns"])
                profile = getattr(policy, "episode_profile", None)
                if profile:
                    record["profile"] = profile()
                records.append(record)
                if c.get("lifecycle", "independent") == "independent":
                    close_policy(policy)
                    policy = None
            if snapshot_dir is not None:
                snapshot_dir.mkdir()
                policy.export_student(snapshot_dir)
        finally:
            try:
                if policy is not None:
                    close_policy(policy)
            finally:
                sim.close()
        atomic_text(
            path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in records)
        )


def snapshot_digest(path):
    files = sorted(f for f in path.rglob("*") if f.is_file())
    if not files:
        raise ValueError("scheduler exported an empty student snapshot")
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(path).as_posix().encode() + b"\0")
        with f.open("rb") as reader:
            h.update(hashlib.file_digest(reader, "sha256").digest())
    return h.hexdigest()


def frozen_condition(c, snapshot, identity):
    return {
        "id": c["id"],
        "role": "student",
        "checkpoint": identity,
        "policy": c["frozen_policy"],
        "args": dict(c.get("frozen_args", {}), snapshot_dir=str(snapshot.resolve())),
    }


def checked_snapshot(bundle):
    recorded = (bundle / "snapshot-id.txt").read_text().strip()
    if snapshot_digest(bundle / "student") != recorded:
        raise ValueError("exported student snapshot has changed")
    return recorded


def run_scheduler(p, c, out, interval, validation_only=False):
    target = out / ("scheduler-" + c["id"])
    split = "validation" if validation_only else "test"
    with exclusive(target):
        if not target.exists():
            # Commit the expensive training stream before independent inference can fail.
            with tempfile.TemporaryDirectory(dir=out) as temp:
                stage = Path(temp) / "bundle"
                stage.mkdir()
                try:
                    run_condition(
                        p, c, "stream", stage, interval, snapshot_dir=stage / "student"
                    )
                    identity = snapshot_digest(stage / "student")
                    atomic_text(stage / "snapshot-id.txt", identity + "\n")
                except Exception:
                    for failure in stage.glob("*.failed.jsonl"):
                        atomic_text(
                            out / (target.name + "-" + failure.name),
                            failure.read_text(),
                        )
                    raise
                stage.rename(target)
        else:
            read_group(target / f"stream-{c['id']}.jsonl", p, c, "stream")
            identity = checked_snapshot(target)
        frozen = frozen_condition(c, target / "student", identity)
        run_condition(p, frozen, split, target, interval)


def read_group(path, p, c, split):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if [r["start"] for r in rows] != p[split + "_starts"]:
        raise ValueError(f"{path.name}: unexpected, repeated or missing starts")
    for row in rows:
        keys = ("backend", "hardware", "suite", "task", "seed", "provenance")
        if (
            any(row[k] != p[k] for k in keys)
            or row["protocol_hash"] != digest(p)
            or row["split"] != split
            or row["condition"] != c["id"]
            or row["checkpoint"] != c["checkpoint"]
        ):
            raise ValueError(f"{path.name}: incompatible record")
        if row["status"] not in {
            "success",
            "terminated",
            "native_limit",
            "command_limit",
            "error",
            "interrupted",
            "invalid_action",
        }:
            raise ValueError("unknown outcome")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("protocol", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--only", action="append", help="run a subset of configured conditions"
    )
    ap.add_argument(
        "--validation-only", action="store_true", help="keep final test starts sealed"
    )
    args = ap.parse_args()
    p = load_protocol(args.protocol)
    selected = set(args.only or (c["id"] for c in p["conditions"]))
    if selected.difference(c["id"] for c in p["conditions"]):
        ap.error("unknown condition")
    bind_protocol(args.output, p)
    from analyze import calibration

    initial = next(c for c in p["conditions"] if c["id"] == p["calibration_condition"])
    run_condition(p, initial, "validation", args.output)
    interval_ms = calibration(p, initial, args.output)[0]
    for c in p["conditions"]:
        if c["id"] not in selected:
            continue
        if c["role"] == "scheduler":
            run_scheduler(p, c, args.output, interval_ms, args.validation_only)
            continue
        if c["role"] == "student" or args.validation_only:
            run_condition(p, c, "validation", args.output, interval_ms)
        if not args.validation_only:
            run_condition(p, c, "test", args.output, interval_ms)
    print(args.output)


if __name__ == "__main__":
    main()
