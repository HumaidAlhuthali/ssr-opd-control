"""Verify the single-node learning campaigns and choose a head by validation only."""

import hashlib
import json

import numpy as np
from audit import ROOT, paired_outcomes, read_trace

SEEDS = (7, 11, 23)
ARMS = ("parent", "refit", "mixed")


def outcomes(rows, starts):
    found = {}
    for r in rows:
        if (
            r["trial"] in found
            or not r["complete"]
            or type(r["success"]) is not bool
            or r["teacher"] is not None
            or not r["trace"]
            or any(t["decision"]["executed"] != "student" for t in r["trace"])
        ):
            raise ValueError("Expected complete, unique, student-only episodes")
        found[r["trial"]] = r["success"]
    if set(found) != set(starts):
        raise ValueError("Missing episodes")
    return found


def campaign(root, seed, *, verify_weights=True):
    d = read_trace(root / "report.json")
    if d["seed"] != seed or set(d["hashes"]) != {"mixed", "refit", "labels"}:
        raise ValueError("Unexpected checkpoints")
    if verify_weights:
        for name, digest in d["hashes"].items():
            if hashlib.sha256((root / (name + ".pt")).read_bytes()).hexdigest() != digest:
                raise ValueError("Checkpoint mismatch")
    trials = set()
    triggers = []
    costs = []
    for r in d["collection"]:
        if not r["complete"] or r["trial"] in trials or r["trial"] not in range(2, 10):
            raise ValueError("Invalid collection provenance")
        trials.add(r["trial"])
        assisted = [s for s in r["trace"] if s["decision"]["executed"] == "teacher"]
        if assisted:
            if len(assisted) != 1 or not r["teacher"] or r["teacher"].get("invalid"):
                raise ValueError("Expected one valid teacher action")
            triggers.append(assisted[0]["decision"]["reason"])
            costs.append(r["teacher"]["seconds"])
    if len(triggers) != 6:
        raise ValueError("Incomplete local label pool")
    fit = {}
    for k in ARMS[1:]:
        arm = d["fit"][k]
        if (
            len(arm["costs"]) != 1600
            or len(arm["loss"]) != 1600
            or not np.isfinite(arm["loss"]).all()
        ):
            raise ValueError("Wrong fitting budget")
        t = [s["response_ms"] for s in arm["ticks"]]
        fit[k] = dict(
            n=len(t),
            late=sum(x > 220 for x in t),
            p99_ms=float(np.quantile(t, 0.99)),
            updates=len(arm["loss"]),
            update_seconds=sum(arm["costs"]) / 1000,
        )
    val = {k: sum(outcomes(d["runs"]["validation"][k], range(10, 30)).values()) for k in ARMS}
    eligible = {k: val[k] >= val["parent"] + 2 for k in ARMS[1:]}
    if d["gate"] != eligible or d["deployed"] != ("mixed" if eligible["mixed"] else "parent"):
        raise ValueError("Incorrect gate decision")
    report = {k: outcomes(d["runs"]["report"][k], range(30, 50)) for k in ARMS}
    return dict(
        seed=seed,
        device=d["device"],
        val=val,
        eligible=eligible,
        outcomes=report,
        successes={k: sum(v.values()) for k, v in report.items()},
        fit=fit,
        triggers=triggers,
        teacher_seconds_median=float(np.median(costs)),
        peak_gib=d["peak_bytes"] / 2**30,
        load_gib=d["load_peak"] / 2**30,
        hashes=d["hashes"],
    )


def select(records, allowed):
    options = [
        (r["val"][a], a == "refit", -seed, a)
        for seed, r in records.items()
        for a in allowed
        if r["eligible"][a]
    ]
    if not options:
        return dict(seed=min(records), arm="parent", path="warm.pt")
    _, _, negative_seed, arm = max(options)
    seed = -negative_seed
    return dict(seed=seed, arm=arm, path=f"local-{seed}/{arm}.pt")


def summary(root=ROOT, *, verify_weights=False):
    records = {s: campaign(root / f"local-{s}", s, verify_weights=verify_weights) for s in SEEDS}
    choices = {
        name: select(records, arms)
        for name, arms in [
            ("overall", ["mixed", "refit"]),
            ("mixed", ["mixed"]),
            ("refit", ["refit"]),
        ]
    }

    def reporting(choice):
        return records[choice["seed"]]["outcomes"][choice["arm"]]

    # Starts recur across seeds. Resample whole starts for the mean contrast.
    deltas = np.mean(
        [
            [int(r["outcomes"]["mixed"][i]) - int(r["outcomes"]["refit"][i]) for i in range(30, 50)]
            for r in records.values()
        ],
        axis=0,
    )
    draws = np.random.default_rng(1203).choice(deltas, (20000, 20)).mean(axis=1)
    return dict(
        records=records,
        choices=choices,
        selected_contrast=paired_outcomes(reporting(choices["refit"]), reporting(choices["mixed"])),
        average_gain=float(deltas.mean()),
        paired_start_95=np.quantile(draws, [0.025, 0.975]).tolist(),
    )


def live_comparison(root=ROOT):
    """Verify the paired actions, teacher tokens and selected checkpoint."""
    runs_by_seed = summary(root)
    choice = runs_by_seed["choices"]["mixed"]
    digest = runs_by_seed["records"][choice["seed"]]["hashes"][choice["arm"]]
    runs = []
    for i in range(2, 10):
        r = read_trace(root / f"selected-{i}.json")
        if (r["trial"], r["device"], r["checkpoint"]) != (i, "NVIDIA L4", digest):
            raise ValueError("Mismatched comparison")
        a, b = (r["arms"][k] for k in ("block", "slice"))
        if (
            not a["trace"]
            or not a["tokens"]
            or a["tokens"] != b["tokens"]
            or type(a["success"]) is not bool
            or a["success"] is not b["success"]
            or [t["command"] for t in a["trace"]] != [t["command"] for t in b["trace"]]
        ):
            raise ValueError("The two schedules changed the rollout or the label")
        for arm in (a, b):
            if arm["update"]["source"] != "returned_teacher_label":
                raise ValueError("Missing shadow update")
        runs.append(r)
    results = {}
    for name in ("block", "slice"):
        arms = [r["arms"][name] for r in runs]
        times = [t["dispatch_ms"] for a in arms for t in a["trace"]]
        if min(times) < 0 or not np.isfinite(times).all():
            raise ValueError("Invalid dispatch times")
        results[name] = dict(
            success=sum(a["success"] for a in arms),
            commands=len(times),
            late=sum(t > 220 for t in times),
            over_100_ms=sum(t > 100 for t in times),
            max_ms=max(times),
            p50_ms=float(np.median(times)),
            p99_ms=float(np.quantile(times, 0.99)),
            median_reply_seconds=float(np.median([a["teacher_seconds"] for a in arms])),
            during=sum(a["actions_during_teacher"] for a in arms),
            flagged=sum(t["fallback"] for a in arms for t in a["trace"]),
        )
    return dict(choice=choice, arms=results, peak_gib=max(r["peak_bytes"] for r in runs) / 2**30)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    print(
        json.dumps(
            live_comparison() if parser.parse_args().live else summary(), indent=2, allow_nan=False
        )
    )
