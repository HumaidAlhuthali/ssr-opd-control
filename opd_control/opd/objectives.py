"""Distillation objectives (to be implemented by the OPD workstream).

String values match ``edge_scheduler`` cost-model objective names so the scheduler can
price a training step without importing this module.
"""
from __future__ import annotations

from enum import Enum
from typing import Any


class OPDObjective(str, Enum):
    DAGGER_MSE = "dagger_mse"    # regress/CE onto one teacher action label
    FORWARD_KL = "forward_kl"    # E_{o~d_pi_theta} KL(pi_T(.|o) || pi_theta(.|o)); needs K teacher samples or logits
    REVERSE_KL = "reverse_kl"    # E_{a~pi_theta} [log pi_theta - log pi_T]; needs teacher log-probs of student actions


def dagger_loss(student_out: Any, teacher_action: Any) -> Any:
    raise NotImplementedError


def forward_kl_loss(student_logprobs_of_teacher_samples: Any) -> Any:
    """Monte-Carlo forward KL: -mean_k log pi_theta(a_k | o), a_k ~ pi_T (teacher entropy is const)."""
    raise NotImplementedError


def reverse_kl_loss(student_logprobs: Any, teacher_logprobs: Any) -> Any:
    """Per-token reverse KL used as a (stop-grad) advantage, as in on-policy distillation."""
    raise NotImplementedError
