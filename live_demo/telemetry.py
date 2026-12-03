"""Telemetry client for the live demo dashboard. Python standard library only.

    from live_demo.telemetry import Telemetry
    tel = Telemetry(src="rtx4090")                    # LIVE_DEMO_URL / LIVE_DEMO_TOKEN from the environment
    tel.emit("run_start", run_id="poster-0412", planned_min=120, ...)
    tel.decision(latency_ms=87.1)                     # every student decision; sent as 5 s summaries
    with tel.stage("train", round=3, candidate="u1600_s7", steps=1600) as st:
        ...; st.progress(step=400, loss=0.81)         # also feeds the loss chart
        st.result(final_loss=0.42, states=34)
    tel.video("/path/rollout.mp4", round=3, start_id=37, success=True, kind="report")

It never raises into the caller and never blocks the control loop. Calls only append to an in-memory queue;
a daemon thread posts batches to the dashboard, keeps them (up to max_buffer) while the dashboard is
unreachable, retries with backoff, and appends every event to a local spool file for replay. The same
thread sends a heartbeat every 10 s so the dashboard can tell a quiet loop from a dead one.
"""
from __future__ import annotations

import atexit
import collections
import json
import math
import os
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path


def _pct(sorted_vals: list[float], q: float) -> float:
    return sorted_vals[max(0, math.ceil(q * len(sorted_vals)) - 1)]


class _Stage:
    def __init__(self, tel: "Telemetry", name: str, meta: dict):
        self._tel, self._name, self._meta, self._res = tel, name, meta, {}

    def progress(self, **fields) -> None:
        self._tel.emit("stage", **{**self._meta, **fields, "name": self._name, "phase": "progress"})
        if self._name == "train" and "step" in fields and "loss" in fields:
            self._tel.emit("loss", round=self._meta.get("round"), candidate=self._meta.get("candidate"),
                           step=fields["step"], loss=fields["loss"])

    def result(self, **fields) -> None:
        self._res.update(fields)


class Telemetry:
    def __init__(self, url: str | None = None, src: str = "rtx4090", token: str | None = None,
                 spool: str | os.PathLike | None = None, decision_window_s: float = 5.0,
                 deadline_ms: float = 100.0, max_buffer: int = 200_000, heartbeat_s: float = 10.0,
                 clock=time.time):
        self.url = (url or os.environ.get("LIVE_DEMO_URL") or "http://127.0.0.1:8765").rstrip("/")
        self.token = token or os.environ.get("LIVE_DEMO_TOKEN")
        self.src = src
        self.deadline_ms = deadline_ms
        self.window = decision_window_s
        self.heartbeat_s = heartbeat_s
        self.clock = clock
        spool = spool or os.environ.get("LIVE_DEMO_SPOOL") or f"runs/live_demo/spool-{src}.jsonl"
        self._spool_path = Path(spool)
        self._q: collections.deque = collections.deque(maxlen=max_buffer)
        self._uploads: collections.deque = collections.deque()
        self._lat: collections.deque = collections.deque()
        self._win_t0 = None
        self._seq = 0
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.dropped = 0
        self.last_error: str | None = None
        self._thread = threading.Thread(target=self._run, name="live-demo-telemetry", daemon=True)
        self._thread.start()
        atexit.register(self.close)

    # ------------------------------------------------------------------ producer API (cheap, never raises)
    def emit(self, type: str, t: float | None = None, **fields) -> None:
        try:
            if len(self._q) == self._q.maxlen:
                self.dropped += 1
            self._q.append({"type": type, "t": round(t if t is not None else self.clock(), 3), "src": self.src,
                            **fields})
            self._wake.set()
        except Exception:                          # noqa: BLE001 - telemetry must never break the loop
            pass

    def decision(self, latency_ms: float, handoff: bool = False) -> None:
        """One student decision. Sent as a summary every decision_window_s seconds (n, p50, p99, max, late)."""
        self._lat.append((float(latency_ms), bool(handoff)))

    @contextmanager
    def stage(self, name: str, **meta):
        """start / end events around a stage; the end carries seconds, ok, and anything passed to .result()."""
        st = _Stage(self, name, meta)
        t0 = self.clock()
        self.emit("stage", t=t0, name=name, phase="start", **meta)
        ok = True
        try:
            yield st
        except BaseException:
            ok = False
            raise
        finally:                                   # later keys win, so a field given twice can't raise here
            self.emit("stage", **{**meta, **st._res, "name": name, "phase": "end",
                                  "seconds": round(self.clock() - t0, 3), "ok": ok and st._res.get("ok", True)})

    def skip(self, name: str, reason: str, **meta) -> None:
        """A stage that did not run this round, and why (shown on the dashboard)."""
        self.emit("stage", name=name, phase="skip", reason=reason, **meta)

    @contextmanager
    def episode(self, kind: str, start_id: int, round: int | None = None, model: str | None = None, **meta):
        """kind: practice | demo | gate | report. Set result['success'], result['student_steps'], ... inside."""
        self._seq += 1
        eid = f"{self.src}-ep{self._seq}"
        res: dict = {}
        self.emit("episode", phase="start", id=eid, kind=kind, start_id=start_id, round=round, model=model, **meta)
        try:
            yield res
        finally:
            self.emit("episode", **{**meta, **res, "phase": "end", "id": eid, "kind": kind, "start_id": start_id,
                                    "round": round, "model": model})

    @contextmanager
    def teacher_call(self, kind: str, round: int | None = None, **meta):
        """kind: demo_turn | label. Put ok / used / server_s in the yielded dict."""
        self._seq += 1
        cid = f"{self.src}-tc{self._seq}"
        res: dict = {}
        self.emit("teacher", phase="start", id=cid, kind=kind, round=round, **meta)
        try:
            yield res
        except BaseException:
            res.setdefault("ok", False)
            raise
        finally:
            res.setdefault("ok", True)
            self.emit("teacher", **{**meta, **res, "phase": "end", "id": cid, "kind": kind, "round": round})

    def video(self, path: str | os.PathLike, t: float | None = None, **meta) -> None:
        """Upload an .mp4/.webm in the background, then emit a 'video' event pointing at it."""
        self._uploads.append((Path(path), round(t if t is not None else self.clock(), 3), meta))
        self._wake.set()

    def close(self, timeout: float = 5.0) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout)

    # ------------------------------------------------------------------ background thread
    def _post(self, path: str, body: bytes, ctype: str, timeout: float) -> dict:
        req = urllib.request.Request(self.url + path, data=body, method="POST", headers={"Content-Type": ctype})
        if self.token:
            req.add_header("X-Demo-Token", self.token)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def _flush_decisions(self, force: bool = False) -> None:
        now = self.clock()
        if self._win_t0 is None:
            self._win_t0 = now
        if not force and now - self._win_t0 < self.window:
            return
        lat = [self._lat.popleft() for _ in range(len(self._lat))]   # popleft is atomic: no lost samples
        if lat:
            vals = sorted(v for v, _ in lat)
            self.emit("decisions", t=now, window_s=round(now - self._win_t0, 2), n=len(vals),
                      p50_ms=round(_pct(vals, 0.5), 2), p99_ms=round(_pct(vals, 0.99), 2),
                      max_ms=round(vals[-1], 2), late=sum(v > self.deadline_ms for v in vals),
                      handoffs=sum(h for _, h in lat), deadline_ms=self.deadline_ms)
        self._win_t0 = now

    def _run(self) -> None:
        backoff, last_hb = 0.5, 0.0
        self._spool_path.parent.mkdir(parents=True, exist_ok=True)
        spool = self._spool_path.open("a", buffering=1)
        pending: list[dict] = []
        while True:
            stopping = self._stop.is_set()
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            try:
                self._flush_decisions(force=stopping)
                if self.clock() - last_hb >= self.heartbeat_s:
                    last_hb = self.clock()
                    self.emit("hb")
                while self._q:
                    e = self._q.popleft()
                    spool.write(json.dumps(e, separators=(",", ":")) + "\n")
                    pending.append(e)
                if pending:
                    self._post("/api/events", json.dumps(pending[:2000]).encode(), "application/json", 3.0)
                    del pending[:2000]
                while self._uploads:
                    path, t, meta = self._uploads[0]
                    body = path.read_bytes()
                    ctype = "video/webm" if path.suffix == ".webm" else "video/mp4"
                    r = self._post(f"/api/video?name={path.name}", body, ctype, 60.0)
                    self._uploads.popleft()
                    self.emit("video", t=t, url=r["url"], file=path.name, **meta)
                backoff = 0.5
                self.last_error = None
            except FileNotFoundError as ex:            # a video that was never written: report and drop it
                self._uploads.popleft()
                self.emit("note", text=f"video missing: {ex.filename}", level="warn")
            except Exception as ex:                    # noqa: BLE001 - dashboard down: keep events, retry later
                self.last_error = repr(ex)
                if len(pending) > self._q.maxlen:
                    self.dropped += len(pending) - self._q.maxlen
                    del pending[: len(pending) - self._q.maxlen]
                if stopping:
                    break
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 10.0)
                continue
            if stopping and not self._q and not pending and not self._uploads:
                break
        spool.close()
