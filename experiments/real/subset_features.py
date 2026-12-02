#!/usr/bin/env python3
"""Make a canonical feature file from a subset of rows (e.g. the old-task RETENTION set).

    # old-task states that the fit below will NOT train on: Object0 rows not in LABELS' training rows
    python experiments/real/subset_features.py --input OBJECT0_LABELS.pt --output runs/retention_object0.pt \
        --where task_id=<object0 task id> --exclude-features LABELS.pt
Filters: --where key=value (repeatable, matched as strings against each row dict),
         --exclude-features FILE (drop rows whose feature vector also appears in FILE, by SHA-256).
"""
from __future__ import annotations

import argparse
import hashlib

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--where", action="append", default=[])
    ap.add_argument("--exclude-features")
    a = ap.parse_args()
    d = torch.load(a.input, map_location="cpu", weights_only=True)
    cond = [w.split("=", 1) for w in a.where]
    excl = set()
    if a.exclude_features:
        e = torch.load(a.exclude_features, map_location="cpu", weights_only=True)
        excl = {hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in e["features"]}
    keep = [i for i, r in enumerate(d["rows"])
            if all(str(r.get(k)) == v for k, v in cond)
            and hashlib.sha256(d["features"][i].numpy().tobytes()).hexdigest() not in excl]
    if not keep:
        raise SystemExit("no rows match: check --where keys against the rows' fields")
    out = dict(d, features=d["features"][keep], targets=d["targets"][keep], valid=d["valid"][keep],
               rows=[d["rows"][i] for i in keep])
    torch.save(out, a.output)
    print(f"kept {len(keep)} of {len(d['rows'])} rows -> {a.output}")


if __name__ == "__main__":
    main()
