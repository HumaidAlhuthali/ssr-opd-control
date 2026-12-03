#!/usr/bin/env python3
"""Dashboard server for the live poster-session demo. Python standard library only.

    python live_demo/server.py [--data runs/live_demo] [--host 127.0.0.1] [--port 8765] [--token T] [--fresh]

Producers (the RTX 4090 loop, the L40S GPU agent, or mock_feed.py) POST events to /api/events. Browsers
receive them over Server-Sent Events at /api/stream. Every event is appended to <data>/events.jsonl, so a
restarted server or a reloaded page replays the whole run. Videos are uploaded to /api/video and served
from <data>/videos with HTTP Range support, so browsers can seek in them.

Endpoints
  GET  /                     dashboard
  GET  /api/stream           SSE: one "history" message (all events since Last-Event-ID / ?since), then live events
  GET  /api/events?since=N   the same events as JSON, for scripts and debugging
  GET  /api/health           {"ok": true, "events": N}
  POST /api/events           one event object or a list of them; each needs a string "type"
  POST /api/video?name=F     raw .mp4/.webm body; returns {"url": "/videos/F"}
POST requests need the header X-Demo-Token when the server was started with --token.
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

STATIC = Path(__file__).resolve().parent / "static"
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".ttf": "font/ttf", ".woff2": "font/woff2", ".svg": "image/svg+xml",
        ".png": "image/png", ".jpg": "image/jpeg", ".mp4": "video/mp4", ".webm": "video/webm",
        ".json": "application/json"}
MAX_EVENT_BODY = 8 << 20
MAX_VIDEO = 512 << 20
CHUNK = 1 << 16


class Store:
    """Append-only event log: in memory for serving, on disk for replay."""

    def __init__(self, data: Path, fresh: bool):
        self.data = data
        self.videos = data / "videos"
        self.videos.mkdir(parents=True, exist_ok=True)
        self.path = data / "events.jsonl"
        epoch_file = data / "epoch.txt"
        if fresh and self.path.exists():
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.path.rename(data / f"events-{stamp}.jsonl")
        if fresh or not self.path.exists() or not epoch_file.exists():
            epoch_file.write_text(secrets.token_hex(6))
        self.epoch = epoch_file.read_text().strip()
        self.events: list[dict] = []
        self.cond = threading.Condition()
        if self.path.exists():
            with self.path.open() as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue                      # a torn last line after a crash
                    e["seq"] = len(self.events) + 1
                    self.events.append(e)
        self.fh = self.path.open("a", buffering=1)

    def add(self, evs: list[dict]) -> int:
        rx = round(time.time(), 3)
        with self.cond:
            for e in evs:
                e = dict(e)
                e["seq"] = len(self.events) + 1
                e["rx"] = rx
                if not isinstance(e.get("t"), (int, float)):
                    e["t"] = rx
                self.events.append(e)
                self.fh.write(json.dumps(e, separators=(",", ":")) + "\n")
            self.fh.flush()
            self.cond.notify_all()
            return len(self.events)

    def since(self, seq: int) -> tuple[int, list[dict]]:
        with self.cond:
            if seq < 0 or seq > len(self.events):    # the client saw another log (server restarted --fresh)
                seq = 0
            return seq, self.events[seq:]


def inside(root: Path, rel: str) -> Path | None:
    p = (root / rel).resolve()
    return p if p.is_relative_to(root.resolve()) else None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "live-demo/1"

    def log_message(self, fmt, *args):            # keep the console for real errors
        pass

    @property
    def store(self) -> Store:
        return self.server.store                   # type: ignore[attr-defined]

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj, separators=(",", ":")).encode())

    # ------------------------------------------------------------------ GET
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        if p in ("/", "/index.html"):
            return self._file(STATIC / "index.html")
        if p.startswith("/static/"):
            return self._file(inside(STATIC, p[len("/static/"):]))
        if p.startswith("/videos/"):
            return self._file(inside(self.store.videos, p[len("/videos/"):]), ranged=True)
        if p == "/api/stream":
            return self._stream(u)
        if p == "/api/events":
            since, evs = self.store.since(int(parse_qs(u.query).get("since", ["0"])[0] or 0))
            return self._json(200, {"epoch": self.store.epoch, "since": since, "events": evs})
        if p == "/api/health":
            return self._json(200, {"ok": True, "events": len(self.store.events), "epoch": self.store.epoch})
        self._json(404, {"error": "not found"})

    def _file(self, path: Path | None, ranged: bool = False) -> None:
        if path is None or not path.is_file():
            return self._json(404, {"error": "not found"})
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range") if ranged else None
        if rng:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
                else:
                    start = max(0, size - int(m.group(2)))
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                code = 206
        self.send_response(code)
        self.send_header("Content-Type", MIME.get(path.suffix.lower(), "application/octet-stream"))
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "max-age=3600" if ranged else "no-cache")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with path.open("rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    buf = fh.read(min(CHUNK, left))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    left -= len(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _stream(self, u) -> None:
        q = parse_qs(u.query)
        want = self.headers.get("Last-Event-ID") or q.get("since", ["0"])[0] or "0"
        since, evs = self.store.since(int(want) if want.isdigit() else 0)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True
        last = since + len(evs)
        try:
            payload = json.dumps({"epoch": self.store.epoch, "since": since, "events": evs}, separators=(",", ":"))
            self.wfile.write(f"event: history\nid: {last}\ndata: {payload}\n\n".encode())
            self.wfile.flush()
            store = self.store
            while not self.server.stopping:        # type: ignore[attr-defined]
                with store.cond:
                    if len(store.events) <= last:
                        store.cond.wait(timeout=15)
                    new = store.events[last:]
                if new:
                    out = "".join(f"id: {e['seq']}\ndata: {json.dumps(e, separators=(',', ':'))}\n\n" for e in new)
                    self.wfile.write(out.encode())
                    last += len(new)
                else:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            pass

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        u = urlparse(self.path)
        token = self.server.token                  # type: ignore[attr-defined]
        if token and self.headers.get("X-Demo-Token") != token:
            return self._json(401, {"error": "missing or wrong X-Demo-Token"})
        n = int(self.headers.get("Content-Length") or 0)
        if u.path == "/api/events":
            if n <= 0 or n > MAX_EVENT_BODY:
                return self._json(413, {"error": f"body must be 1..{MAX_EVENT_BODY} bytes"})
            try:
                body = json.loads(self.rfile.read(n))
            except ValueError:
                return self._json(400, {"error": "body is not JSON"})
            evs = body if isinstance(body, list) else [body]
            if not all(isinstance(e, dict) and isinstance(e.get("type"), str) for e in evs):
                return self._json(400, {"error": "every event must be an object with a string 'type'"})
            return self._json(200, {"ok": True, "seq": self.store.add(evs)})
        if u.path == "/api/video":
            name = re.sub(r"[^A-Za-z0-9._-]", "_", parse_qs(u.query).get("name", [""])[0])[:120]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.(mp4|webm)", name):
                return self._json(400, {"error": "name must end in .mp4 or .webm"})
            if n <= 0 or n > MAX_VIDEO:
                return self._json(413, {"error": f"video must be 1..{MAX_VIDEO} bytes"})
            videos = self.store.videos
            dest, k = videos / name, 2
            while dest.exists():
                dest = videos / f"{Path(name).stem}-{k}{Path(name).suffix}"
                k += 1
            part = dest.with_suffix(dest.suffix + ".part")
            with part.open("wb") as fh:
                left = n
                while left > 0:
                    buf = self.rfile.read(min(CHUNK, left))
                    if not buf:
                        break
                    fh.write(buf)
                    left -= len(buf)
            if left:
                part.unlink(missing_ok=True)
                return self._json(400, {"error": "upload ended early"})
            part.rename(dest)
            return self._json(200, {"ok": True, "url": f"/videos/{dest.name}"})
        self._json(404, {"error": "not found"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="runs/live_demo", help="event log and videos go here")
    ap.add_argument("--host", default="127.0.0.1", help="keep 127.0.0.1 and reach it through SSH tunnels")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=None, help="require X-Demo-Token on POSTs")
    ap.add_argument("--fresh", action="store_true", help="archive the existing event log and start a new one")
    a = ap.parse_args()
    data = Path(a.data)
    data.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    srv.store = Store(data, a.fresh)                # type: ignore[attr-defined]
    srv.token = a.token                             # type: ignore[attr-defined]
    srv.stopping = False                            # type: ignore[attr-defined]
    print(f"live demo: http://{a.host}:{a.port}/  (log {data / 'events.jsonl'}, {len(srv.store.events)} events)",
          flush=True)
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        srv.stopping = True                         # type: ignore[attr-defined]
        srv.server_close()


if __name__ == "__main__":
    main()
