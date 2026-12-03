#!/usr/bin/env python3
"""Send one dashboard event from a shell script. Never fails the caller: on error it warns and exits 0.

    python live_demo/emit.py stage name=train phase=start round=3 candidate=u1600_s7 steps=1600
    python live_demo/emit.py stage name=gate phase=end round=3 'results=[{"candidate":"u1600_s7","succ":16,"n":20}]' \
        'current={"succ":14,"n":20}' deployed=u1600_s7
    python live_demo/emit.py --video runs/live/r3/report/ep0.mp4 round=3 start_id=30 success=true kind=report

Values are parsed as JSON when they can be (numbers, true/false, null, lists, objects), else kept as strings.
The event is also appended to $LIVE_DEMO_SPOOL (default runs/live_demo/spool-<src>.jsonl).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path


def post(url: str, path: str, body: bytes, ctype: str, token: str | None, timeout: float) -> dict:
    req = urllib.request.Request(url + path, data=body, method="POST", headers={"Content-Type": ctype})
    if token:
        req.add_header("X-Demo-Token", token)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("type", nargs="?", help="event type (omit with --video)")
    ap.add_argument("fields", nargs="*", help="key=value pairs")
    ap.add_argument("--video", help="upload this file and emit a 'video' event")
    ap.add_argument("--src", default=os.environ.get("LIVE_DEMO_SRC", "rtx4090"))
    ap.add_argument("--url", default=os.environ.get("LIVE_DEMO_URL", "http://127.0.0.1:8765"))
    a = ap.parse_args()
    if a.video and a.type and "=" in a.type:         # `--video F round=3 ...`: the first pair landed in `type`
        a.fields.insert(0, a.type)
        a.type = None
    fields = {}
    for kv in a.fields:
        k, sep, v = kv.partition("=")
        if not sep:
            sys.exit(f"emit.py: expected key=value, got {kv!r}")
        try:
            fields[k] = json.loads(v)
        except ValueError:
            fields[k] = v
    url, token = a.url.rstrip("/"), os.environ.get("LIVE_DEMO_TOKEN")
    ev = {"type": a.type or "video", "t": round(fields.pop("t", time.time()), 3), "src": a.src, **fields}
    try:
        if a.video:
            p = Path(a.video)
            r = post(url, f"/api/video?name={p.name}", p.read_bytes(), "video/mp4", token, 60.0)
            ev.update(type="video", url=r["url"], file=p.name)
        elif not a.type:
            sys.exit("emit.py: give an event type or --video")
        spool = Path(os.environ.get("LIVE_DEMO_SPOOL", f"runs/live_demo/spool-{a.src}.jsonl"))
        spool.parent.mkdir(parents=True, exist_ok=True)
        with spool.open("a") as fh:
            fh.write(json.dumps(ev, separators=(",", ":")) + "\n")
        post(url, "/api/events", json.dumps(ev).encode(), "application/json", token, 3.0)
    except Exception as ex:                          # noqa: BLE001 - never break the run script
        print(f"emit.py: dashboard not updated ({ex!r}); event kept in the spool file", file=sys.stderr)


if __name__ == "__main__":
    main()
