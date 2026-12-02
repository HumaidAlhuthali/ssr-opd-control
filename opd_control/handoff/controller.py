"""Teacher->student handoff (proposal Sec. 2): who acts on each step, and when to ask the teacher.

Two controllers share one interface:

* `scheduled` -- the proposal's deterministic plan: teacher-dominated for N episodes, then the
  student takes 1-in-10 steps with its share rising every episode, then student-primary with a
  fixed 1-in-M audit. No way back.

* `adaptive` -- competence-driven, per task:
    TEACHER_DOMINATED  teacher acts; every state labeled; the student's proposal is scored.
    STUDENT_TRIAL      student acts on a share of steps that follows its measured acceptance rate
                       (fraction of labeled states where the student's action is within one bin of
                       the teacher's); every student-acted state is labeled.
    STUDENT_PRIMARY    student acts. Teacher queries come from one shared query budget:
                       - audits (random, async): unbiased competence estimate -> regression trigger
                       - epistemic gate (sync takeover): the teacher acts *now* on states the student
                         is epistemically unsure about (OOD); the state is labeled
                       - hindsight (async): after a failed episode, label the student's last H states
    Regression: PRIMARY -> TRIAL when audited acceptance or episode success drops (drift, OOD).

Choosing which states to send to the teacher is therefore *part of the handoff*: the same score
decides "ask for a label" and "let the teacher act", and failures route back into training.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class HandoffPhase(str, Enum):
    TEACHER_DOMINATED = "teacher_dominated"
    STUDENT_TRIAL = "student_trial"
    STUDENT_PRIMARY = "student_primary"


@dataclass
class HandoffConfig:
    mode: str = "adaptive"            # adaptive | scheduled
    # scheduled (proposal)
    td_episodes: int = 2
    trial_start_share: float = 0.1
    trial_share_step: float = 0.15
    audit_every: int = 7
    # adaptive
    min_td_episodes: int = 1
    acc_td_exit: float = 0.4
    acc_primary: float = 0.75
    acc_regress: float = 0.60
    fail_regress: float = 0.65
    acc_ema: float = 0.15
    # PRIMARY query policy: audit | entropy | epistemic | epistemic_async | hybrid | none
    query: str = "hybrid"
    query_rate: float = 0.15          # teacher queries per student-primary step (shared budget)
    audit_rate: float = 0.03          # hybrid: part of the budget spent on random audits
    hindsight_steps: int = 4          # hybrid: label the last H student steps of a failed episode
    hindsight_rate: float = 0.03      # hybrid: hindsight labels have their OWN budget (never starve takeovers)
    burst: float = 20.0               # query tokens that may accumulate (lets the gate cover an OOD burst)


class QuantileGate:
    """Fires on ~`rate` of the scores it sees (Robbins-Monro quantile tracking in log space)."""

    def __init__(self, rate: float, init: float = 1.0, eta: float = 0.01) -> None:
        self.rate, self.theta, self.eta = rate, init, eta

    def check(self, score: float) -> bool:
        fire = score > self.theta
        self.theta *= math.exp(self.eta * ((1.0 if fire else 0.0) - self.rate))
        return fire


@dataclass
class TaskState:
    phase: HandoffPhase = HandoffPhase.TEACHER_DOMINATED
    episodes: int = 0
    phase_episodes: int = 0
    acc: float = 0.0
    n_acc: int = 0
    fail_ema: float = 0.0
    share: float = 0.0
    credit: float = 0.0               # deterministic dithering of the student's share
    steps: int = 0


@dataclass
class Decision:
    actor: str                        # "teacher" | "student"
    label: str | None                 # None | "sync" (teacher acts, robot waits) | "async"
    reason: str


class HandoffController:
    def __init__(self, cfg: HandoffConfig, n_tasks: int) -> None:
        self.cfg = cfg
        self.tasks = [TaskState() for _ in range(n_tasks)]
        self.tokens = 0.0
        self.h_tokens = 0.0
        gate_rate = cfg.query_rate - (cfg.audit_rate if cfg.query == "hybrid" else 0.0)
        self.gate = QuantileGate(max(gate_rate * 0.8, 1e-3))
        self._audit_credit = 0.0
        self.counts = {"sync": 0, "async": 0, "hindsight": 0, "regressions": 0}

    def phase(self, task: int) -> HandoffPhase:
        return self.tasks[task].phase

    # ------------------------------------------------------------------ per step
    def decide(self, task: int, scores: dict[str, float]) -> Decision:
        c, st = self.cfg, self.tasks[task]
        st.steps += 1
        if st.phase == HandoffPhase.TEACHER_DOMINATED:
            return Decision("teacher", "sync", "teacher_dominated")
        if st.phase == HandoffPhase.STUDENT_TRIAL:
            share = st.share if c.mode == "scheduled" else self._adaptive_share(st)
            st.credit += share
            if st.credit >= 1.0:
                st.credit -= 1.0
                return Decision("student", "async", "trial_student")
            return Decision("teacher", "sync", "trial_teacher")
        # STUDENT_PRIMARY
        if c.mode == "scheduled":
            if st.steps % c.audit_every == 0:
                return Decision("student", "async", "audit")
            return Decision("student", None, "primary")
        self.tokens = min(self.tokens + c.query_rate, c.burst)
        self.h_tokens = min(self.h_tokens + c.hindsight_rate, c.burst)
        q = c.query
        if q == "none":
            return Decision("student", None, "primary")
        if q in ("audit", "hybrid"):
            rate = c.query_rate if q == "audit" else c.audit_rate
            self._audit_credit += rate
            if self._audit_credit >= 1.0 and self.tokens >= 1.0:
                self._audit_credit -= 1.0
                self.tokens -= 1.0
                return Decision("student", "async", "audit")
            if q == "audit":
                return Decision("student", None, "primary")
        key = "entropy" if q == "entropy" else "epistemic"
        if self.gate.check(scores.get(key, 0.0)) and self.tokens >= 1.0:
            self.tokens -= 1.0
            if q == "epistemic_async":
                return Decision("student", "async", "gate_async")
            return Decision("teacher", "sync", "gate_takeover")
        return Decision("student", None, "primary")

    def _adaptive_share(self, st: TaskState) -> float:
        c = self.cfg
        x = (st.acc - c.acc_td_exit) / max(c.acc_primary - c.acc_td_exit, 1e-9)
        return min(max(x, 0.1), 1.0)

    # ------------------------------------------------------------------ feedback
    def on_label(self, task: int, accepted: bool, reason: str) -> None:
        st = self.tasks[task]
        if st.phase == HandoffPhase.STUDENT_PRIMARY and self.cfg.query == "hybrid" and reason != "audit":
            return  # in PRIMARY only random audits give an unbiased competence estimate
        a = self.cfg.acc_ema
        st.acc = float(accepted) if st.n_acc == 0 else (1 - a) * st.acc + a * float(accepted)
        st.n_acc += 1

    def hindsight_budget(self, task: int, failed: bool, student_steps: int) -> int:
        """How many of the failed episode's last student-acted states to send to the teacher."""
        c = self.cfg
        if not failed or c.mode != "adaptive" or c.query != "hybrid" or student_steps == 0:
            return 0
        if self.tasks[task].phase != HandoffPhase.STUDENT_PRIMARY:
            return 0
        n = int(min(c.hindsight_steps, student_steps, math.floor(self.h_tokens)))
        self.h_tokens -= n
        self.counts["hindsight"] += n
        return n

    def end_episode(self, task: int, success: bool, student_acted: bool) -> None:
        c, st = self.cfg, self.tasks[task]
        st.episodes += 1
        st.phase_episodes += 1
        if st.phase == HandoffPhase.STUDENT_PRIMARY and student_acted:
            st.fail_ema = 0.7 * st.fail_ema + 0.3 * (0.0 if success else 1.0)
        if c.mode == "scheduled":
            if st.phase == HandoffPhase.TEACHER_DOMINATED and st.episodes >= c.td_episodes:
                self._set(st, HandoffPhase.STUDENT_TRIAL)
                st.share = c.trial_start_share
            elif st.phase == HandoffPhase.STUDENT_TRIAL:
                st.share += c.trial_share_step
                if st.share >= 1.0:
                    self._set(st, HandoffPhase.STUDENT_PRIMARY)
            return
        if st.phase == HandoffPhase.TEACHER_DOMINATED:
            if st.phase_episodes >= c.min_td_episodes and st.acc >= c.acc_td_exit:
                self._set(st, HandoffPhase.STUDENT_TRIAL)
        elif st.phase == HandoffPhase.STUDENT_TRIAL:
            if st.phase_episodes >= 1 and st.acc >= c.acc_primary:
                self._set(st, HandoffPhase.STUDENT_PRIMARY)
                st.fail_ema = 0.0
        elif st.phase == HandoffPhase.STUDENT_PRIMARY:
            if st.acc < c.acc_regress or st.fail_ema > c.fail_regress:
                self._set(st, HandoffPhase.STUDENT_TRIAL)
                self.counts["regressions"] += 1

    @staticmethod
    def _set(st: TaskState, phase: HandoffPhase) -> None:
        st.phase = phase
        st.phase_episodes = 0
        st.credit = 0.0
