"""Joint arm/gripper mixtures matching PEAR's discrete gripper semantics.

An action has six continuous arm deltas and one gripper command. The gripper
values -1, 0, and +1 mean close, hold, and open. Teacher width changes are mapped
by sign, exactly as PEAR's MotionController does; there is no numeric deadband.
"""

from __future__ import annotations

import torch
from torch.distributions import Categorical, Distribution, Independent, Normal, constraints


class HybridActionMixture(Distribution):
    """A mixture of joint Gaussian-arm and categorical-gripper components.

    Parameters have shapes ``[..., K]``, ``[..., K, 6]``, ``[..., K, 6]``, and
    ``[..., K, 3]``. Their batch dimensions broadcast. Each mixture component
    owns its gripper probabilities, preserving arm/gripper correlations.

    ``log_prob`` accepts raw normalized teacher width changes and uses their
    sign as the observed gripper class. It returns the joint arm density and
    gripper probability mass, not a seven-dimensional continuous density.
    """

    arg_constraints = {}
    support = constraints.real_vector
    has_rsample = False

    def __init__(self, mixture_logits, arm_loc, arm_scale, gripper_logits, validate_args=None):
        if mixture_logits.ndim < 1 or arm_loc.ndim < 2 or arm_scale.ndim < 2:
            raise ValueError("Mixture and arm parameters need component and event dimensions")
        if gripper_logits.ndim < 2:
            raise ValueError("Gripper logits need component and class dimensions")
        components = mixture_logits.shape[-1]
        if components < 1 or arm_loc.shape[-2:] != (components, 6):
            raise ValueError("Expected six arm coordinates per mixture component")
        if arm_scale.shape[-2:] != (components, 6):
            raise ValueError("Arm scales must match the six-coordinate components")
        if gripper_logits.shape[-2:] != (components, 3):
            raise ValueError("Expected close, hold, open logits per component")
        batch_shape = torch.broadcast_shapes(
            mixture_logits.shape[:-1], arm_loc.shape[:-2],
            arm_scale.shape[:-2], gripper_logits.shape[:-2],
        )
        self.arm_loc = arm_loc.expand(batch_shape + (components, 6))
        self.arm_scale = arm_scale.expand(batch_shape + (components, 6))
        self.mixture_distribution = Categorical(
            logits=mixture_logits.expand(batch_shape + (components,)),
            validate_args=validate_args,
        )
        self.arm_distribution = Independent(
            Normal(self.arm_loc, self.arm_scale, validate_args=validate_args), 1,
        )
        self.gripper_distribution = Categorical(
            logits=gripper_logits.expand(batch_shape + (components, 3)),
            validate_args=validate_args,
        )
        super().__init__(batch_shape, torch.Size((7,)), validate_args=validate_args)

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        arm_log_prob = self.arm_distribution.log_prob(value[..., :6].unsqueeze(-2))
        gripper_class = torch.sign(value[..., 6]).long() + 1
        gripper_log_prob = self.gripper_distribution.log_prob(gripper_class.unsqueeze(-1))
        return torch.logsumexp(
            self.mixture_distribution.logits + arm_log_prob + gripper_log_prob, dim=-1,
        )

    def sample(self, sample_shape=torch.Size()):
        sample_shape = torch.Size(sample_shape)
        with torch.no_grad():
            chosen = self.mixture_distribution.sample(sample_shape)
            arms = self.arm_distribution.sample(sample_shape)
            grippers = self.gripper_distribution.sample(sample_shape).to(arms.dtype) - 1
            components = torch.cat((arms, grippers.unsqueeze(-1)), dim=-1)
            index = chosen.unsqueeze(-1).unsqueeze(-1).expand(chosen.shape + (1, 7))
            return components.gather(-2, index).squeeze(-2)

    @property
    def mean(self):
        gripper_probs = self.gripper_distribution.probs
        gripper_mean = gripper_probs[..., 2] - gripper_probs[..., 0]
        component_means = torch.cat((self.arm_loc, gripper_mean.unsqueeze(-1)), dim=-1)
        return (self.mixture_distribution.probs.unsqueeze(-1) * component_means).sum(-2)

    @property
    def variance(self):
        gripper_probs = self.gripper_distribution.probs
        gripper_mean = gripper_probs[..., 2] - gripper_probs[..., 0]
        gripper_variance = (
            gripper_probs[..., 0] * (-1 - gripper_mean).square()
            + gripper_probs[..., 1] * gripper_mean.square()
            + gripper_probs[..., 2] * (1 - gripper_mean).square()
        )
        component_means = torch.cat((self.arm_loc, gripper_mean.unsqueeze(-1)), dim=-1)
        component_variances = torch.cat((
            self.arm_scale.square(), gripper_variance.unsqueeze(-1),
        ), dim=-1)
        # Law of total variance avoids catastrophic cancellation in E[X²]-E[X]²
        # for narrow components far from zero, which can falsely erase uncertainty.
        return (
            self.mixture_distribution.probs.unsqueeze(-1)
            * (component_variances + (component_means - self.mean.unsqueeze(-2)).square())
        ).sum(-2)
