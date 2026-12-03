#!/usr/bin/env python3
"""Post GPU load to the dashboard every few seconds (run one on the RTX 4090 and one on the L40S).

    LIVE_DEMO_URL=http://127.0.0.1:8765 python live_demo/gpu_agent.py --src l40s [--every 5]

Reads nvidia-smi; sends {"type": "gpu", "src": ..., "util": %, "mem_gb", "mem_total_gb", "power_w"}.
On the L40S, also pass --teacher-url to report whether the PEAR server answers its health check.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live_demo.telemetry import Telemetry  # noqa: E402


def read_gpu(index: int) -> dict:
    out = subprocess.run(["nvidia-smi", f"--id={index}", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
    util, used, total, power = (float(x) if x.strip() not in ("[N/A]", "") else None for x in out.strip().split(","))
    return {"util": util, "mem_gb": round(used / 1024, 1), "mem_total_gb": round(total / 1024, 1), "power_w": power}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="rtx4090 or l40s")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--every", type=float, default=5.0)
    ap.add_argument("--teacher-url", help="e.g. http://127.0.0.1:8000/v1/models (L40S only)")
    a = ap.parse_args()
    tel = Telemetry(src=a.src, heartbeat_s=1e9)        # GPU samples double as this machine's heartbeat
    while True:
        ev = {}
        try:
            ev.update(read_gpu(a.gpu))
        except Exception as ex:                          # noqa: BLE001
            ev["error"] = repr(ex)[:200]
        if a.teacher_url:
            try:
                with urllib.request.urlopen(a.teacher_url, timeout=3) as r:
                    ev["teacher_up"] = r.status == 200
            except Exception:                            # noqa: BLE001
                ev["teacher_up"] = False
        tel.emit("gpu", **ev)
        time.sleep(a.every)


if __name__ == "__main__":
    main()
