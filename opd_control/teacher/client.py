"""Remote, frozen teacher (PEAR-27B). Runs off-device; queried asynchronously.

Its query budget / latency is a *separate ledger* from local GPU time (see edge_scheduler).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class TeacherLabel:
    request_id: str
    valid: bool
    latency_ms: float
    action: Any = None                 # DAgger: one teacher action chunk
    action_samples: Any = None         # forward KL: K sampled teacher action chunks (or logits)
    student_action_logprobs: Any = None  # reverse KL: teacher log-probs of the student's executed tokens


class TeacherClient(Protocol):
    def request_label(self, request_id: str, observation: Any, objective: str,
                      student_action: Any | None = None) -> None:
        """Non-blocking. objective in {dagger_mse, forward_kl, reverse_kl}."""

    def poll(self) -> list[TeacherLabel]:
        """Return labels that have arrived since the last poll."""
