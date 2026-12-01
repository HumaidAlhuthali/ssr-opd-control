"""Exact action-distribution distillation for a direct numerical teacher.

The runner must collect observations by executing the student, query the frozen
teacher at those same states, and keep evaluation starts separate. This module
only matches the resulting conditional distributions; it does not collect
teacher trajectories, manufacture a teacher variance, or execute any actions.

Both policies must use the same action coordinates. KL is invariant under a
shared bijection such as tanh, but clipping is not a bijection: this objective
then matches the underlying pre-clip Gaussians, not the clipped action law.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .losses import categorical_forward_kl
from .policy import Student
from .trainer import DistillationTrainer


def diagonal_gaussian_forward_kl(
    student_mean: Tensor,
    student_std: Tensor,
    teacher_mean: Tensor,
    teacher_std: Tensor,
) -> Tensor:
    """Mean state-wise KL(teacher || student), summing all action dimensions.

    All four tensors must have the identical nonempty shape [B, A]. Teacher
    means and standard deviations are detached; no sampled action or entropy
    approximation is needed. Standard deviations must be strictly positive.
    """
    tensors = (student_mean, student_std, teacher_mean, teacher_std)
    if (
        student_mean.ndim != 2 or min(student_mean.shape) < 1
        or any(value.shape != student_mean.shape for value in tensors)
    ):
        raise ValueError("Gaussian parameters require matching nonempty [B, A] tensors")
    if any(not value.is_floating_point() or not torch.isfinite(value).all() for value in tensors):
        raise ValueError("Gaussian parameters must be finite real floating-point tensors")
    if any(value.device != student_mean.device for value in tensors):
        raise ValueError("Gaussian parameters must be on the same device")
    if (student_std <= 0).any() or (teacher_std <= 0).any():
        raise ValueError("Gaussian standard deviations must be strictly positive")
    teacher_mean, teacher_std = teacher_mean.detach(), teacher_std.detach()
    log_ratio = teacher_std.log() - student_std.log()
    mean_difference = (teacher_mean - student_mean) / student_std
    # expm1 is accurate when the scale ratio is close to one. Unlike subtracting
    # two entropies, this also returns exact zero for identical parameters.
    per_coordinate = 0.5 * (
        torch.expm1(2 * log_ratio) - 2 * log_ratio + mean_difference.square()
    )
    return per_coordinate.sum(-1).mean()


def hybrid_gaussian_forward_kl(
    student_mean: Tensor,
    student_std: Tensor,
    student_gripper_logits: Tensor,
    teacher_mean: Tensor,
    teacher_std: Tensor,
    teacher_gripper_probs: Tensor,
) -> Tensor:
    """Exact KL for a product of a six-axis Gaussian and a ternary gripper.

    Each state has one Gaussian, not a mixture. Gripper classes are ordered
    CLOSE, HOLD, OPEN. All teacher tensors are detached by the two loss helpers.
    """
    if student_mean.ndim != 2 or student_mean.shape[-1] != 6:
        raise ValueError("Hybrid Gaussian OPD requires arm parameters [B, 6]")
    expected_gripper_shape = torch.Size((student_mean.shape[0], 3))
    if (
        student_gripper_logits.shape != expected_gripper_shape
        or teacher_gripper_probs.shape != expected_gripper_shape
    ):
        raise ValueError("Hybrid Gaussian OPD requires paired gripper parameters [B, 3]")
    return diagonal_gaussian_forward_kl(
        student_mean, student_std, teacher_mean, teacher_std,
    ) + categorical_forward_kl(student_gripper_logits, teacher_gripper_probs)


def _prepare_inputs(student: Student, features, *targets) -> tuple[Tensor, ...]:
    dtype = next(student.parameters()).dtype
    converted = []
    for value in (features, *targets):
        value = torch.as_tensor(value, device=student.device)
        if value.is_complex():
            raise ValueError("Gaussian OPD inputs must be real")
        # Visited states and frozen-teacher outputs are observations, not a
        # differentiable rollout graph. Only student parameters are optimized.
        converted.append(value.detach().to(dtype=dtype))
    features = converted[0]
    if (
        features.ndim != 2 or features.shape[0] == 0
        or features.shape[1] != student.spec["feature_dim"]
        or not torch.isfinite(features).all()
    ):
        raise ValueError("Expected finite nonempty features [B, feature_dim]")
    return tuple(converted)


def _check_learning_rate(learning_rate):
    if (
        isinstance(learning_rate, bool) or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be finite and positive")


def _apply_update(trainer: DistillationTrainer, loss: Tensor, gradient_groups=None) -> float:
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Gaussian distillation KL")
    trainer.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    groups = (trainer.student.parameters(),) if gradient_groups is None else gradient_groups
    for parameters in groups:
        torch.nn.utils.clip_grad_norm_(parameters, 5, error_if_nonfinite=True)
    trainer.optimizer.step()
    trainer.updates += 1
    return float(loss.detach())


class GaussianOPDTrainer(DistillationTrainer):
    """Reuse the small Student and Adam update state for analytic Gaussian KL.

    A single continuous component is required. Treating a mixture as one
    Gaussian, or a categorical gripper as continuous, would change the target
    objective. The caller supplies teacher means AND standard deviations.
    """

    def __init__(self, student: Student, learning_rate: float):
        if (
            student.kind != "samples" or student.components != 1
            or student.gripper_mode != "continuous"
        ):
            raise ValueError("Gaussian OPD requires a single continuous Student component")
        _check_learning_rate(learning_rate)
        super().__init__(student, learning_rate)

    def update(self, features, teacher_mean, teacher_std) -> float:
        """Update once on paired state features and exact teacher Gaussian parameters."""
        features, teacher_mean, teacher_std = _prepare_inputs(
            self.student, features, teacher_mean, teacher_std,
        )
        self.student.train()
        gaussian = self.student.distribution(features).component_distribution.base_dist
        loss = diagonal_gaussian_forward_kl(
            gaussian.loc.squeeze(1), gaussian.scale.squeeze(1), teacher_mean, teacher_std,
        )
        return _apply_update(self, loss)


class HybridGaussianOPDTrainer(DistillationTrainer):
    """Exact direct-action OPD for one Gaussian arm plus categorical gripper.

    Both learned and prescribed fixed covariance are supported. In fixed mode,
    the Gaussian KL still includes the teacher/student covariance discrepancy,
    but only means and gripper probabilities have trainable distribution terms.
    An opt-in separate gripper body retains this exact objective, while clipping
    its disjoint parameter gradients separately from the arm representation.
    """

    def __init__(self, student: Student, learning_rate: float):
        if (
            student.kind != "samples" or student.components != 1
            or student.gripper_mode != "categorical" or student.action_dim != 7
        ):
            raise ValueError("Hybrid Gaussian OPD requires one six-arm/ternary-gripper component")
        _check_learning_rate(learning_rate)
        super().__init__(student, learning_rate)

    def update(self, features, teacher_mean, teacher_std, teacher_gripper_probs) -> float:
        """Update on [B,F], [B,6], [B,6], [B,3]; return exact mean conditional KL."""
        features, teacher_mean, teacher_std, teacher_gripper_probs = _prepare_inputs(
            self.student, features, teacher_mean, teacher_std, teacher_gripper_probs,
        )
        self.student.train()
        distribution = self.student.distribution(features)
        loss = hybrid_gaussian_forward_kl(
            distribution.arm_loc[:, 0], distribution.arm_scale[:, 0],
            distribution.gripper_distribution.logits[:, 0],
            teacher_mean, teacher_std, teacher_gripper_probs,
        )
        groups = None
        if self.student.separate_gripper_body:
            # Small arm variances can give large arm gradients even when the
            # categorical decision is still wrong. The independent network must
            # not inherit their clipping multiplier. No loss weight is changed.
            groups = (
                (*self.student.body.parameters(), *self.student.head.parameters()),
                (*self.student.gripper_body.parameters(), *self.student.gripper_head.parameters()),
            )
        return _apply_update(self, loss, groups)
