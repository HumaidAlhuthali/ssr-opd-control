"""Small helpers that turn the real run's steps into the events the dashboard expects. Standard library only.

Use these instead of hand-writing events, so the field names always match what the page reads
(live_demo/check_feed.py checks the same contract).

    from live_demo.telemetry import Telemetry
    from live_demo import hooks

    tel = Telemetry(src="rtx4090")
    hooks.start_run(tel, run_id="poster-1203", task="LIBERO object1", baseline_succ=10)
    policy = hooks.timed(policy, tel, unsure=lambda out: out.unsure)     # every forward pass -> latency summary
    videos = hooks.VideoSchedule()

    with hooks.Round(tel, 3) as rnd:
        ...                                   # tier, teacher calls, train, gate (see SETUP_LIVE_RUN.md)
        winner = hooks.gate_decision(results, current_succ=cur, margin=2)
        rnd.deployed = winner is not None
        rnd.teacher_actions, rnd.student_actions = 41, 259
"""
from __future__ import annotations

import time
from typing import Any, Callable, Iterable

SPLITS = {"practice": (2, 9), "demo": (2, 9), "gate": (10, 29), "report": (30, 49)}
STEADY = {"rounds_without_deploy": 2, "max_teacher_calls": 25, "max_change": 2}


def start_run(tel, *, run_id: str, task: str, baseline_succ: int, planned_min: float = 120, deadline_ms: float = 100,
              gate_margin: int = 2, steady: dict | None = None, splits: dict | None = None,
              student_machine: str = "RTX 4090", teacher_machine: str = "L40S", **extra: Any) -> None:
    """The first event of a run. baseline_succ: the warm-start head's successes on the 40 held-out test episodes
    (gate starts 10-29 + report starts 30-49), measured before the run, e.g. 10 for warm18."""
    tel.emit("run_start", run_id=run_id, task=task, planned_min=planned_min, speed=1, simulated=False,
             machines={"student": student_machine, "teacher": teacher_machine},
             baseline={"succ": int(baseline_succ), "n": 40, "label": "warm start"},
             deadline_ms=deadline_ms, gate_margin=gate_margin, steady=steady or STEADY,
             splits={k: (v if isinstance(v, str) else list(v)) for k, v in (splits or SPLITS).items()}, **extra)


def end_run(tel, **fields: Any) -> None:
    tel.emit("run_end", **fields)


class Round:
    """round_start on entry, round_end on exit. Set .deployed, .teacher_actions and .student_actions inside.

    teacher_actions: moves the teacher made in this round's demos; student_actions: the student's moves in the
    practice rollouts the round's questions were chosen from. Together they give the 'Teacher's share of moves' bar.
    """

    def __init__(self, tel, n: int, **meta: Any):
        self.tel, self.n, self.meta = tel, int(n), meta
        self.deployed = False
        self.teacher_actions: int | None = None
        self.student_actions: int | None = None
        self.extra: dict = {}

    def __enter__(self) -> "Round":
        self.tel.emit("round_start", round=self.n, **self.meta)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        f = {"round": self.n, "deployed": bool(self.deployed), "ok": exc_type is None, **self.extra}
        if self.teacher_actions is not None:
            f["teacher_actions"] = int(self.teacher_actions)
        if self.student_actions is not None:
            f["student_actions"] = int(self.student_actions)
        self.tel.emit("round_end", **f)


def gate_decision(results: Iterable[tuple[str, int]], current_succ: int, margin: int = 2) -> str | None:
    """The deploy rule shown on the page: the best candidate must solve at least current + margin of the 20 gate
    episodes. results: (candidate, successes out of 20) in preference order; ties go to the earlier one."""
    best = None
    for name, succ in results:
        if best is None or succ > best[1]:
            best = (name, succ)
    return best[0] if best and best[1] >= current_succ + margin else None


def gate_fields(results: Iterable[tuple[str, int]], current_succ: int, margin: int = 2) -> dict:
    """The fields the gate stage's end event needs (pass to st.result(**...))."""
    results = list(results)
    winner = gate_decision(results, current_succ, margin)
    return {"results": [{"candidate": c, "succ": int(s), "n": 20} for c, s in results],
            "current": {"succ": int(current_succ), "n": 20}, "margin": margin,
            "deployed": winner, "winner": winner}


def deployed(tel, *, round: int, model: str, gate_succ: int, report_succ: int) -> None:
    """A new model is live: its score on the 40 held-out test episodes = gate 10-29 + report 30-49."""
    tel.emit("deployed", round=round, model=model, succ=int(gate_succ) + int(report_succ), n=40,
             val=[int(gate_succ), 20], report=[int(report_succ), 20])


def timed(fn: Callable, tel, unsure: Callable[[Any], bool] | None = None) -> Callable:
    """Wrap the student's per-step forward pass. Each call is timed (wall clock, including any GPU sync inside fn)
    and sent to the dashboard as a 5 s summary. unsure(output) -> True when the uncertainty check flags the step."""

    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        ms = (time.perf_counter() - t0) * 1000.0
        flag = False
        if unsure is not None:
            try:
                flag = bool(unsure(out))
            except Exception:                              # noqa: BLE001 - never break the control loop
                flag = False
        tel.decision(ms, handoff=flag)
        return out

    wrapper.__wrapped__ = fn
    return wrapper


class VideoSchedule:
    """Which episodes to record. Recording costs CPU time for encoding, so keep it sparse:
    - the first report-test episode of each newly deployed model (shows the new model), and
    - one practice episode per round, at most one every min_gap_s seconds.
    Stops after max_clips so a 2-hour session can't fill the disk."""

    def __init__(self, min_gap_s: float = 480, max_clips: int = 40, clock: Callable[[], float] = time.time):
        self.min_gap_s, self.max_clips, self.clock = min_gap_s, max_clips, clock
        self.count, self.last_t = 0, -1e18
        self.done_practice: set[int] = set()
        self.done_report: set[str] = set()

    def want(self, kind: str, round: int | None, model: str | None = None) -> bool:
        if self.count >= self.max_clips:
            return False
        if kind == "report":
            return model is not None and model not in self.done_report
        if kind == "practice":
            return round is not None and round not in self.done_practice and self.clock() - self.last_t >= self.min_gap_s
        return False

    def mark(self, kind: str, round: int | None, model: str | None = None) -> None:
        """Call after an episode you recorded has been handed to tel.video()."""
        self.count += 1
        self.last_t = self.clock()
        if kind == "report" and model is not None:
            self.done_report.add(model)
        if kind == "practice" and round is not None:
            self.done_practice.add(round)
