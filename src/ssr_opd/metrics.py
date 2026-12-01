import numpy as np


def latency_summary(steps: list[dict], deadline_ms: float) -> dict:
    result = {}
    for actor in ("all", "student", "teacher"):
        rows = [s for s in steps if actor == "all" or s["actor"] == actor]
        values = np.array([s["latency_ms"] for s in rows])
        result[actor] = dict(
            count=len(rows),
            p50_ms=float(np.percentile(values, 50)) if len(rows) else None,
            p95_ms=float(np.percentile(values, 95)) if len(rows) else None,
            p99_ms=float(np.percentile(values, 99)) if len(rows) else None,
            late_fraction=float(np.mean(values > deadline_ms)) if len(rows) else None,
        )
    return result
