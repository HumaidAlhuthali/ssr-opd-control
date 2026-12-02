#!/usr/bin/env python
"""Profile surrogate OPD ops on this GPU -> runs/profile.json (thin wrapper over `cli profile`).

  python scripts/profile_device.py --config configs/gpu.yaml --output runs/profile.json \
      --hidden 2048 --layers 4 --chunk-tokens 56 --vocab 256
Refuses to run without CUDA unless --allow-cpu (then marked target_device_valid=false).
"""
import sys

from edge_scheduler.cli import main

if __name__ == "__main__":
    sys.exit(main(["profile", *sys.argv[1:]]))
