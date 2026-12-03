"""Fail closed on incomplete panels. Summarize matched control and compute evidence."""

import gzip
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "evidence"


def read_trace(path):
    if path.suffix != ".gz" and path.is_file():
        return json.loads(path.read_text())
    compressed = path if path.suffix == ".gz" else path.with_suffix(".json.gz")
    with gzip.open(compressed, "rt", encoding="utf-8") as source:
        return json.load(source)


def paired_outcomes(parent, candidate):
    if not parent or parent.keys() != candidate.keys():
        raise ValueError("The two panels must have identical, nonempty trial IDs")
    keys = sorted(parent)
    delta = np.array([int(candidate[i]) - int(parent[i]) for i in keys])
    gains = [i for i, d in zip(keys, delta) if d == 1]
    losses = [i for i, d in zip(keys, delta) if d == -1]
    discord = len(gains) + len(losses)
    exact = min(
        1.0,
        2.0
        * sum(math.comb(discord, i) for i in range(1 + min(len(gains), len(losses))))
        / 2**discord,
    )
    # Paired resampling preserves common starts. Reused starts and one policy family
    # constrain the interpretation of this descriptive interval.
    samples = np.random.default_rng(329).choice(delta, size=(20000, len(keys))).mean(axis=1)
    return dict(
        n=len(keys),
        baseline=sum(parent.values()),
        candidate=sum(candidate.values()),
        gains=gains,
        losses=losses,
        mean_gain=float(delta.mean()),
        paired_bootstrap_95=np.quantile(samples, [0.025, 0.975]).tolist(),
        paired_exact_p=exact,
    )
