#!/usr/bin/env python3
"""Merge canonical feature files into one training pool (dedupe identical states; report the demo share).

    python experiments/real/merge_features.py --inputs POOL_r0.pt runs/live/r1/demos_enc/features.pt \
        runs/live/r1/corr/forward_kl/features.pt --output runs/live/r1/pool.pt

All inputs must share the encoder manifest. Rows keep their origin ("demonstration" vs anything else =
correction). Duplicates (same feature bytes) keep the first occurrence. Prints and stores the counts so
the 75% demonstration-share rule can be checked.
"""
from __future__ import annotations

import argparse
import hashlib
import json

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    feats, targs, valid, rows, seen, manifest, extra = [], [], [], [], set(), None, {}
    dup = 0
    for path in a.inputs:
        d = torch.load(path, map_location="cpu", weights_only=True)
        if manifest is None:
            manifest = d["encoder_manifest"]
            extra = {k: v for k, v in d.items() if k not in ("features", "targets", "valid", "rows")}
        elif d["encoder_manifest"] != manifest:
            raise SystemExit(f"encoder manifest differs: {path}")
        for i in range(len(d["features"])):
            h = hashlib.sha256(d["features"][i].float().numpy().tobytes()).hexdigest()
            if h in seen:
                dup += 1
                continue
            seen.add(h)
            feats.append(d["features"][i])
            targs.append(d["targets"][i])
            valid.append(d["valid"][i])
            rows.append(dict(d["rows"][i], merged_from=str(path)))
    out = dict(extra, features=torch.stack(feats), targets=torch.stack(targs), valid=torch.stack(valid), rows=rows)
    torch.save(out, a.output)
    n_demo = sum(r.get("origin") == "demonstration" for r in rows)
    info = dict(states=len(rows), demonstration=n_demo, correction=len(rows) - n_demo,
                demo_share=n_demo / max(len(rows), 1), duplicates_dropped=dup, output=a.output)
    with open(str(a.output) + ".json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
