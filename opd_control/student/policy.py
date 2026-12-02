"""Small VLA student: frozen vision-language encoder + trainable action head (MVP)."""
from __future__ import annotations

from typing import Any, Protocol


class StudentPolicy(Protocol):
    def act(self, observation: Any) -> tuple[Any, dict]:
        """Return (action_chunk, info). info should include a predictive-uncertainty proxy
        and the sampled action tokens/log-probs (needed for reverse-KL labels)."""

    def action_logprobs(self, observation: Any, actions: Any) -> Any:
        """log pi_theta(actions | observation), differentiable w.r.t. the action head."""

    def head_state_dict(self) -> dict: ...

    def load_head_state_dict(self, state: dict) -> None: ...
