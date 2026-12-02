"""Summarize stock PEAR eval JSONL scores without inventing timing or training labels."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from experiment import atomic_text


def summarize_scores(dataset):
    groups = defaultdict(list)
    for line in dataset:
        if line.strip():
            row = json.loads(line)
            score = row["score"]
            if type(score) not in (float, int) or not math.isfinite(score):
                raise ValueError("expected a finite PEAR score")
            groups[row["step"], row["data_source"]].append(score)
    if not groups:
        raise ValueError("empty PEAR dump")
    return [
        dict(
            step=step,
            data_source=source,
            episodes=len(scores),
            mean_score=sum(scores) / len(scores),
        )
        for (step, source), scores in sorted(groups.items())
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.dump.open() as f:
        groups = summarize_scores(f)
    atomic_text(
        args.output,
        json.dumps(
            dict(source="external PEAR trajectory scores", groups=groups), indent=2
        )
        + "\n",
    )
