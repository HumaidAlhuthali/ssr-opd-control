"""Teacher->student handoff (proposal Sec. 2). Decides who acts on each step."""
from __future__ import annotations

from enum import Enum
from typing import Protocol


class HandoffPhase(str, Enum):
    TEACHER_DOMINATED = "teacher_dominated"   # teacher acts; student shadows and learns
    STUDENT_TRIAL = "student_trial"           # student acts 1-in-N calls, N decreasing
    STUDENT_PRIMARY = "student_primary"       # student acts; teacher audits 1-in-M + uncertain states


class HandoffController(Protocol):
    phase: HandoffPhase

    def who_acts(self, step_index: int, student_uncertainty: float) -> str:
        """Return 'student' or 'teacher'."""

    def should_query_teacher(self, step_index: int, student_uncertainty: float) -> bool:
        """Whether to request a teacher label for this observation (fixed across scheduler baselines)."""

    def on_validation(self, unassisted_success_rate: float) -> None:
        """Advance/regress phase from held-out validation success."""
