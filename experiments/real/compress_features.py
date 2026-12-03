#!/usr/bin/env python3
"""Compressed replay memory: store cached features as fp16 or int8 and measure the bytes saved.

    python experiments/real/compress_features.py --input POOL.pt --mode int8 --output runs/compress/pool_int8.pt

Writes a canonical feature file with the DEQUANTIZED features, so fit_arm.py and every other tool use it
unchanged, plus <output>.json with the stored size per state and the reconstruction error.
int8 is symmetric per state: one fp32 scale per row (the scale overhead is counted).
"""
from __future__ import annotations

import argparse
import json

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--mode", choices=("fp16", "int8"), required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    d = torch.load(a.input, map_location="cpu", weights_only=True)
    x = d["features"].float()
    n, dim = x.shape
    # Discrete fields (gripper commands, prior macro, history-validity mask) must stay exact:
    # the head's input normalizer validates them. Keep them fp32; compress only continuous columns.
    od = d["encoder_manifest"].get("observation_feature_dim")
    exact = set()
    if od:
        exact |= {od - 1, 2 * od - 1} | set(range(2 * od, dim))
    exact |= {j for j in range(dim) if torch.unique(x[:, j]).numel() <= 3}
    if od:   # previous/current observation blocks must be treated identically (reset rows repeat them)
        exact |= {j + od for j in exact if j < od} | {j - od for j in exact if od <= j < 2 * od}
    keep = torch.tensor(sorted(exact), dtype=torch.long)
    cont = torch.tensor([j for j in range(dim) if j not in exact], dtype=torch.long)
    xc = x[:, cont]
    if a.mode == "fp16":
        xcq = xc.half().float()
        stored = n * len(cont) * 2
    else:
        scale = xc.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
        xcq = (xc / scale).round().clamp(-127, 127) * scale
        stored = n * len(cont) * 1 + n * 4
    stored += n * len(keep) * 4
    xq = x.clone()
    xq[:, cont] = xcq
    err = (xq - x).abs()
    out = dict(d, features=xq.to(d["features"].dtype), compression=a.mode)
    torch.save(out, a.output)
    info = dict(mode=a.mode, states=n, dim=dim, exact_columns=len(keep), fp32_bytes_per_state=dim * 4,
                stored_bytes_per_state=stored / n, mb_per_1000_states=stored / n * 1000 / 2**20,
                fp32_mb_per_1000_states=dim * 4 * 1000 / 2**20,
                max_abs_error=float(err.max()), mean_abs_error=float(err.mean()))
    with open(a.output + ".json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
