"""Structured JSONL events + run summaries (spec Sec. 14).

A running SHA-256 over every event (excluding wall-clock fields) gives a cheap determinism check.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import math
from collections import Counter
from enum import Enum
from pathlib import Path
from typing import Any

from .profiles import quantile


def _clean(x: Any) -> Any:
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, Enum):
        return x.value
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _clean(dataclasses.asdict(x))
    return x


class EventLogger:
    def __init__(self, run_id: str, seed: int, device_id: str, path: str | Path | None = None,
                 wall_time: bool = False, keep_events: bool = False) -> None:
        self.run_id, self.seed, self.device_id = run_id, seed, device_id
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w") if self.path else None
        self.wall_time = wall_time
        self.events: list[dict] | None = [] if keep_events else None
        self.counts: Counter = Counter()
        self._hash = hashlib.sha256()

    def emit(self, event: str, t_ns: int, version: int | None = None, **fields: Any) -> None:
        rec = {"run_id": self.run_id, "seed": self.seed, "device": self.device_id, "t_ns": t_ns,
               "event": event, "student_version": version}
        rec.update(_clean(fields))
        line = json.dumps(rec, sort_keys=True)
        self._hash.update(line.encode())
        self.counts[event] += 1
        if self.wall_time:
            rec["wall_time"] = _dt.datetime.now().isoformat(timespec="milliseconds")
            line = json.dumps(rec, sort_keys=True)
        if self._fh:
            self._fh.write(line + "\n")
        if self.events is not None:
            self.events.append(rec)

    def digest(self) -> str:
        return self._hash.hexdigest()

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def latency_summary(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "p50": round(quantile(xs, 0.5), 3), "p95": round(quantile(xs, 0.95), 3),
            "p99": round(quantile(xs, 0.99), 3), "max": round(max(xs), 3),
            "mean": round(sum(xs) / len(xs), 3)}


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return None if vx == 0 or vy == 0 else cov / math.sqrt(vx * vy)


def trapezoid_auc(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    return sum((xs[i + 1] - xs[i]) * (ys[i + 1] + ys[i]) / 2 for i in range(len(xs) - 1))


def load_events(path: str | Path) -> list[dict]:
    with Path(path).open() as fh:
        return [json.loads(line) for line in fh if line.strip()]
