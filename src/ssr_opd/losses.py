"""Distribution matching on supplied observations, including replayed student states.

These losses differentiate conditional action distributions, not the distribution
of visited states. Historical replay therefore changes the state weighting; it is
not an importance-corrected estimate under the current student policy.
"""

import torch
from torch import Tensor
from torch.distributions import Distribution
from torch.nn import functional as F


def categorical_forward_kl(student_logits: Tensor, teacher_probs: Tensor) -> Tensor:
    if (
        student_logits.shape != teacher_probs.shape or student_logits.ndim != 2
        or student_logits.shape[0] == 0 or student_logits.shape[1] < 2
    ):
        raise ValueError("Expected matching [batch, actions] tensors")
    # Negative infinity represents a valid zero-probability action. Every row
    # must still contain a finite logit so log_softmax defines a distribution.
    if (
        torch.isnan(student_logits).any() or torch.isposinf(student_logits).any()
        or not torch.isfinite(student_logits).any(-1).all()
    ):
        raise ValueError("Invalid student logits")
    p = teacher_probs.detach()
    if not torch.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid teacher probabilities")
    if not torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)), atol=1e-5):
        raise ValueError("Teacher probabilities must sum to one")
    # Both 0 log 0 and 0 * (-inf) contribute zero. Mask before multiplying so
    # matching exact-zero modes remain finite without clamping either policy.
    log_q = F.log_softmax(student_logits, -1)
    supported_log_q = torch.where(p > 0, log_q, torch.zeros_like(log_q))
    return (torch.special.xlogy(p, p) - p * supported_log_q).sum(-1).mean()


def sampled_forward_cross_entropy(student: Distribution, teacher_samples: Tensor) -> Tensor:
    """Average teacher-sample negative log likelihood under the student.

    When the teacher has a density on the same action measure, this estimates
    cross-entropy and has the forward-KL student gradient, NOT its value. For
    empirical or quantized teacher actions this is a sample-likelihood objective;
    it does not manufacture a teacher density or a finite KL to empirical atoms.

    samples: [batch, K, action_dim]. Distribution batch shape: [batch].
    All K samples contribute; this does not regress to their mean.
    """
    if (
        teacher_samples.ndim != 3 or teacher_samples.shape[0] < 1
        or teacher_samples.shape[1] < 2 or teacher_samples.shape[2] < 1
    ):
        raise ValueError("Expected at least two teacher samples per observation [B, K, A]")
    if (
        student.batch_shape != torch.Size((teacher_samples.shape[0],))
        or student.event_shape != torch.Size((teacher_samples.shape[2],))
    ):
        raise ValueError("Student batch/event shapes must match teacher samples [B, K, A]")
    if not torch.isfinite(teacher_samples).all():
        raise ValueError("Non-finite teacher samples")
    log_prob = student.log_prob(teacher_samples.detach().transpose(0, 1))
    if log_prob.shape != torch.Size((teacher_samples.shape[1], teacher_samples.shape[0])):
        raise ValueError("Student log_prob must return [K, B] joint action log densities")
    return -log_prob.mean()
