"""Analyze completed groups from one locked simulation protocol."""

import argparse
import csv
import io
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import numpy as np
from experiment import (
    atomic_text,
    checked_snapshot,
    digest,
    frozen_condition,
    load_protocol,
    read_group,
)


def q(values, fraction):
    return float(np.quantile(values, fraction)) if values else None


def finite(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def validate(rows, c, p):
    for r in rows:
        if not finite(r["elapsed_ms"]) or len(r["commands"]) > p["max_commands"]:
            raise ValueError("invalid elapsed time or command count")
        last = 0
        steps = 0
        for i, e in enumerate(r["commands"]):
            if not all(
                finite(e[k])
                for k in ("latency_ms", "observation_ns", "command_ns", "simulator_ms")
            ):
                raise ValueError("invalid event timing")
            ready, issue = e["observation_ns"], e["command_ns"]
            if (
                ready < last
                or issue < ready
                or e["command_index"] != i
                or not math.isclose(
                    (issue - ready) / 1e6, e["latency_ms"], abs_tol=1e-9
                )
            ):
                raise ValueError("inconsistent command timestamp")
            last = issue + round(e["simulator_ms"] * 1e6)
            failed = e.get("dispatch_failed", False)
            if failed and (r["status"] != "error" or i != len(r["commands"]) - 1):
                raise ValueError("failed dispatch must end in an episode error")
            if failed and e["native_steps"] is None:
                pass
            elif type(e["native_steps"]) is not int or e["native_steps"] < 0:
                raise ValueError("invalid step count")
            steps += e["native_steps"] or 0
            route, invoked, label = (
                e["executed_by"],
                e["policies_invoked"],
                e["teacher_label_requested"],
            )
            if (
                not isinstance(route, str)
                or not route
                or not isinstance(invoked, (list, tuple))
                or not all(isinstance(x, str) for x in invoked)
                or (label is not None and type(label) is not bool)
            ):
                raise ValueError("invalid action attribution")
            if c["role"] == "student" and (
                route != "student" or "teacher" in invoked or label is not False
            ):
                raise ValueError(
                    "student-only measurements require verified unaided decisions"
                )
            count = e.get("teacher_query_count")
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("invalid per-command teacher call count")
            if c["role"] == "student" and count:
                raise ValueError("teacher calls in unassisted evaluation")
            if c["role"] == "teacher" and route != "teacher":
                raise ValueError("teacher-only run contains another action source")
        if steps > p["native_horizon"] or last > round(r["elapsed_ms"] * 1e6) + 1:
            raise ValueError("episode exceeds horizon or elapsed time")
        if (r["status"] == "success" and not r["commands"]) or (
            r["status"] in ("error", "invalid_action") and not r.get("error")
        ):
            raise ValueError("invalid outcome")
        for key, v in r.get("accounting", {}).items():
            if not finite(v) or (key == "teacher_queries" and int(v) != v):
                raise ValueError("invalid device or query counter")
        if c["role"] == "student" and (
            r.get("accounting", {}).get("training_gpu_seconds", 0) > 0
            or r.get("training_updates")
        ):
            raise ValueError("frozen student trained during evaluation")
        if (
            c["role"] == "student"
            and r.get("accounting", {}).get("teacher_queries", 0) > 0
        ):
            raise ValueError("teacher queries in unassisted evaluation")


def wilson(hits, n):
    z = NormalDist().inv_cdf(0.975)
    p = hits / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0, center - half), min(1, center + half)]


def timing(events, interval):
    ms = [e["latency_ms"] for e in events]
    late = sum(t > interval for t in ms)
    return dict(
        commands=len(ms),
        median_ms=q(ms, 0.5),
        p95_ms=q(ms, 0.95),
        late=late,
        late_fraction=late / len(ms) if ms else None,
    )


def describe(rows, c, interval):
    events = [e for r in rows for e in r["commands"]]
    hits = sum(r["status"] == "success" for r in rows)
    n = len(rows)
    totals = {}
    for k in ("teacher_queries", "training_gpu_seconds"):
        values = [r.get("accounting", {}).get(k) for r in rows]
        totals[k] = sum(values) if all(v is not None for v in values) else None
    limits = c.get("limits", {})
    budget = {
        k: (
            "unknown"
            if totals[k] is None
            else "within"
            if totals[k] <= v
            else "exceeded"
        )
        for k, v in limits.items()
    }

    # A teacher action can supply its own label in a single call. Additional calls can be explicit.
    def minimum_calls(e):
        linked = e.get("teacher_query_count")
        return max(
            int(
                e["executed_by"] == "teacher"
                or "teacher" in e["policies_invoked"]
                or e["teacher_label_requested"] is True
            ),
            linked if linked is not None else 0,
        )

    inconsistent = any(
        "teacher_queries" in r.get("accounting", {})
        and r["accounting"]["teacher_queries"]
        < sum(minimum_calls(e) for e in r["commands"])
        for r in rows
    )
    if inconsistent:
        budget["teacher_queries"] = "inconsistent"
    profile = {}
    for k in (
        "teacher_response_ms",
        "student_action_ms",
        "student_update_ms",
        "peak_device_memory_bytes",
    ):
        observed = []
        for r in rows:
            seq = r.get("profile", {}).get(k, [])
            if not isinstance(seq, list) or not all(finite(x) for x in seq):
                raise ValueError("invalid adapter profile samples")
            observed.extend(seq)
        profile[k] = dict(
            samples=len(observed),
            median=q(observed, 0.5),
            p95=q(observed, 0.95),
            peak=max(observed, default=None),
        )
    return dict(
        profile=profile,
        condition=c["id"],
        role=c["role"],
        successes=hits,
        attempts=n,
        success_rate=hits / n,
        wilson95=None if c.get("lifecycle") == "continual" else wilson(hits, n),
        outcomes=dict(Counter(r["status"] for r in rows)),
        attempts_detail=[
            dict(
                start=r["start"],
                episode_id=r["episode_id"],
                status=r["status"],
                elapsed_ms=r["elapsed_ms"],
                commands=len(r["commands"]),
                error=r.get("error"),
            )
            for r in rows
        ],
        median_episode_ms=q([r["elapsed_ms"] for r in rows], 0.5),
        p95_episode_ms=q([r["elapsed_ms"] for r in rows], 0.95),
        timing=timing(events, interval),
        timing_by_actor={
            actor: timing([e for e in events if e["executed_by"] == actor], interval)
            for actor in sorted({e["executed_by"] for e in events})
        },
        failed_dispatches=sum(bool(e.get("dispatch_failed")) for e in events),
        teacher_actions=sum(
            e["executed_by"] == "teacher" and not e.get("dispatch_failed")
            for e in events
        ),
        teacher_labels_requested=sum(
            e["teacher_label_requested"] is True for e in events
        ),
        label_status_unknown=sum(e["teacher_label_requested"] is None for e in events),
        accounting=totals,
        limits=limits,
        budget_status=budget,
    )


def calibration(p, cal, directory):
    validation = read_group(
        directory / f"validation-{cal['id']}.jsonl", p, cal, "validation"
    )
    validate(validation, cal, p)
    if any(r["status"] in ("interrupted", "error") for r in validation):
        raise ValueError(
            "repair failed calibration attempts before freezing the interval"
        )
    ms = [e["latency_ms"] for r in validation for e in r["commands"]]
    interval = q(ms, 0.95)
    if not interval or interval <= 0:
        raise ValueError("no positive calibration interval")
    return interval, len(ms)


def summarize(directory):
    p = load_protocol(directory / "protocol.json")
    conditions = {c["id"]: c for c in p["conditions"]}
    cal = conditions[p["calibration_condition"]]
    interval, n_cal = calibration(p, cal, directory)
    stats = {}
    streams = {}
    for cid, c in conditions.items():
        if c["role"] == "scheduler":
            bundle = directory / ("scheduler-" + cid)
            if not bundle.exists():
                continue
            stream = read_group(bundle / f"stream-{cid}.jsonl", p, c, "stream")
            validate(stream, c, p)
            streams[cid] = describe(stream, c, interval)
            identity = checked_snapshot(bundle)
            if not (bundle / f"test-{cid}.jsonl").exists():
                continue
            frozen = frozen_condition(c, bundle / "student", identity)
            rows = read_group(bundle / f"test-{cid}.jsonl", p, frozen, "test")
            validate(rows, frozen, p)
            stats[cid] = describe(rows, frozen, interval)
            continue
        path = directory / f"test-{cid}.jsonl"
        if path.exists():
            rows = read_group(path, p, c, "test")
            validate(rows, c, p)
            stats[cid] = describe(rows, c, interval)
    validation_scores = {}
    for cid, c in conditions.items():
        val = directory / f"validation-{cid}.jsonl"
        if c["role"] == "scheduler":
            bundle = directory / ("scheduler-" + cid)
            if not (bundle / f"validation-{cid}.jsonl").exists():
                continue
            val = bundle / f"validation-{cid}.jsonl"
            c = frozen_condition(
                c, bundle / "student", (bundle / "snapshot-id.txt").read_text().strip()
            )
        if val.exists():
            rows = read_group(val, p, c, "validation")
            validate(rows, c, p)
            validation_scores[cid] = dict(
                successes=sum(r["status"] == "success" for r in rows),
                attempts=len(rows),
            )
    curves = {}
    pairs = list(map(tuple, p.get("comparisons", [])))
    students = [c for c in conditions.values() if c["role"] == "student"]
    for a, b in itertools.combinations(students, 2):
        if (
            a["method"] != b["method"]
            and a["labels"] == b["labels"]
            and (a["id"], b["id"]) not in pairs
            and (b["id"], a["id"]) not in pairs
        ):
            pairs.append((a["id"], b["id"]))
    for c in sorted(students, key=lambda c: c["labels"]):
        name = c["id"]
        curve = curves.setdefault(
            c["method"], dict(points=[], first_observed_target_labels=None)
        )
        if name in stats:
            s = stats[name]
            curve["points"].append(
                dict(
                    labels=c["labels"],
                    condition=name,
                    successes=s["successes"],
                    attempts=s["attempts"],
                    success_rate=s["success_rate"],
                )
            )
            if (
                curve["first_observed_target_labels"] is None
                and s["success_rate"] >= p["target_success"]
            ):
                curve["first_observed_target_labels"] = c["labels"]
    effects = []
    for a, b in pairs:
        item = dict(reference=a, candidate=b)
        if a in stats and b in stats:
            delta = [
                int(v["status"] == "success") - int(u["status"] == "success")
                for u, v in zip(
                    stats[a]["attempts_detail"],
                    stats[b]["attempts_detail"],
                    strict=True,
                )
            ]
            item.update(
                pairs=len(delta),
                gained=delta.count(1),
                lost=delta.count(-1),
                success_rate_difference=sum(delta) / len(delta),
            )
            if all(stats[x]["wilson95"] is not None for x in (a, b)):
                # Exact two-sided sign test on discordant pairs.
                n = delta.count(1) + delta.count(-1)
                k = min(delta.count(1), delta.count(-1))
                item["exact_paired_p"] = min(
                    1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n
                )
            item["budget_status"] = {
                x: streams[x]["budget_status"] for x in (a, b) if x in streams
            }
            if item["budget_status"]:
                eligible = all(
                    v == "within"
                    for budgets in item["budget_status"].values()
                    for v in budgets.values()
                )
                item["matched_budget_verified"] = eligible
                if not eligible:
                    item.pop("exact_paired_p", None)
        else:
            item["missing"] = [x for x in (a, b) if x not in stats]
        effects.append(item)
    return dict(
        protocol_hash=digest(p),
        provenance=p["provenance"],
        hardware=p["hardware"],
        suite=p["suite"],
        task=p["task"],
        interval_ms=interval,
        calibration=dict(
            condition=cal["id"],
            commands=n_cal,
            starts=p["validation_starts"],
            quantile=0.95,
        ),
        validation_scores=validation_scores,
        validation_student_scores={
            k: v
            for k, v in validation_scores.items()
            if conditions[k]["role"] in ("student", "scheduler")
        },
        target_success=p["target_success"],
        conditions=stats,
        scheduler_streams=streams,
        missing_test_groups=sorted(conditions.keys() - stats.keys()),
        learning_curves=curves,
        paired_comparisons=effects,
    )


def report(s, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    tag = {
        "fixture": "Synthetic verification",
        "infrastructure": "Simulator check · no trained policy",
        "model": "Model evaluation",
    }[s["provenance"]]
    curves = s["learning_curves"]
    if any(c["points"] for c in curves.values()):
        fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
        for name, curve in curves.items():
            pts = curve["points"]
            ax.plot(
                [p["labels"] for p in pts],
                [p["success_rate"] for p in pts],
                marker="o",
                label=name,
            )
            for p in pts:
                ax.annotate(
                    f"{p['successes']}/{p['attempts']}",
                    (p["labels"], p["success_rate"]),
                    xytext=(3, 5),
                    textcoords="offset points",
                )
        ax.axhline(s["target_success"], color="gray", ls="--", lw=1, label="Target")
        ax.set(
            xlabel="Distinct teacher labels used in training",
            ylabel="Unassisted task success",
            ylim=(-0.05, 1.15),
            title=f"{tag}\nStudent success at observed checkpoints",
        )
        ax.legend()
        fig.savefig(out / "learning.png", dpi=160)
        plt.close(fig)
    else:
        (out / "learning.png").unlink(missing_ok=True)
    sts = [
        dict(v, condition=k + " (frozen)" if k in s["scheduler_streams"] else k)
        for k, v in s["conditions"].items()
    ]
    sts.extend(
        dict(v, condition=k + " (stream)") for k, v in s["scheduler_streams"].items()
    )
    if sts:
        fig, ax = plt.subplots(
            figsize=(8, max(2.6, 0.5 * len(sts) + 1.8)), layout="constrained"
        )
        names = [v["condition"] for v in sts]
        for i, st in enumerate(sts):
            t = st["timing"]
            if t["commands"]:
                ax.plot([t["median_ms"], t["p95_ms"]], [i, i], color=".7", lw=2)
                ax.scatter(
                    t["median_ms"],
                    i,
                    color="#206990",
                    label="Median" if i == 0 else None,
                )
                ax.scatter(
                    t["p95_ms"],
                    i,
                    color="#af5328",
                    marker="D",
                    label="95th percentile" if i == 0 else None,
                )
        ax.axvline(s["interval_ms"], ls="--", color=".35", label="Validation deadline")
        ax.set(
            yticks=range(len(names)),
            yticklabels=names,
            xlabel="Observation to CPU-ready action (ms)",
            title=f"{tag}\nDecision latency across issued actions",
        )
        ax.legend()
        fig.savefig(out / "latency.png", dpi=160)
        plt.close(fig)
    else:
        (out / "latency.png").unlink(missing_ok=True)
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(
        [
            "provenance",
            "condition",
            "actor",
            "issued_commands",
            "median_ms",
            "p95_ms",
            "late_commands",
            "late_fraction",
        ]
    )
    for st in sts:
        for actor, t in [("all", st["timing"]), *st["timing_by_actor"].items()]:
            writer.writerow(
                [
                    s["provenance"],
                    st["condition"],
                    actor,
                    t["commands"],
                    t["median_ms"],
                    t["p95_ms"],
                    t["late"],
                    t["late_fraction"],
                ]
            )
    atomic_text(out / "action-timing.csv", table.getvalue())
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(
        [
            "provenance",
            "condition",
            "successes",
            "attempts",
            "median_episode_ms",
            "p95_episode_ms",
            "teacher_actions",
            "teacher_labels_requested",
            "unknown_label_events",
            "teacher_queries",
            "training_gpu_seconds",
            "query_budget_status",
            "gpu_budget_status",
        ]
    )
    for st in sts:
        writer.writerow(
            [
                s["provenance"],
                st["condition"],
                *(
                    st[k]
                    for k in (
                        "successes",
                        "attempts",
                        "median_episode_ms",
                        "p95_episode_ms",
                        "teacher_actions",
                        "teacher_labels_requested",
                        "label_status_unknown",
                    )
                ),
                st["accounting"]["teacher_queries"],
                st["accounting"]["training_gpu_seconds"],
                st["budget_status"].get("teacher_queries"),
                st["budget_status"].get("training_gpu_seconds"),
            ]
        )
    atomic_text(out / "outcomes-and-compute.csv", table.getvalue())
    atomic_text(out / "summary.json", json.dumps(s, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path)
    ap.add_argument("report", type=Path)
    args = ap.parse_args()
    report(summarize(args.runs), args.report)
