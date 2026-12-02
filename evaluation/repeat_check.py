"""Measure identical-checkpoint success variation across two fresh evaluation directories."""

import argparse
import json
from pathlib import Path

from analyze import summarize


def compare(first, second, condition):
    if first.resolve() == second.resolve():
        raise ValueError("use two independently collected run directories")
    a, b = (summarize(d) for d in (first, second))
    if a["protocol_hash"] != b["protocol_hash"]:
        raise ValueError("repeat check requires an identical protocol")
    first_stats, second_stats = (s["conditions"][condition] for s in (a, b))
    if first_stats["role"] != "student" or condition in a["scheduler_streams"]:
        raise ValueError("repeat a fixed student checkpoint")
    pairs = list(
        zip(
            first_stats["attempts_detail"], second_stats["attempts_detail"], strict=True
        )
    )
    if any(x["episode_id"] == y["episode_id"] for x, y in pairs):
        raise ValueError("duplicate episode IDs: collect independent runs")
    changed = [
        x["start"]
        for x, y in pairs
        if (x["status"] == "success") != (y["status"] == "success")
    ]
    return dict(
        condition=condition,
        paired_starts=len(pairs),
        changed_success_starts=changed,
        first_successes=first_stats["successes"],
        second_successes=second_stats["successes"],
        success_rate_difference=second_stats["success_rate"]
        - first_stats["success_rate"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("condition")
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second, args.condition), indent=2))
