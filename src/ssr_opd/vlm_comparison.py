"""Matched point-regression and conditional-density heads for frozen base VLMs.

Both heads factor p(arm, grip | observation) as p(grip | observation) times
p(arm | grip, observation). The gripper is close/hold/open, not a continuous
width regression. No task phase, simulator object state or teacher reasoning is
an input. This is a new experiment; old-head evidence does not transfer.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .feature_normalization import FeatureStandardizer


class ConditionalMacroHead(nn.Module):
    def __init__(self, feature_dim, objective, hidden=128, components=4):
        super().__init__()
        if objective not in ("mse", "forward_kl"):
            raise ValueError("Expected mse or forward_kl")
        if type(feature_dim) is not int or feature_dim < 1 or hidden < 1 or components < 1:
            raise ValueError("Positive head dimensions required")
        self.objective = objective
        self.components = 1 if objective == "mse" else components
        self.spec = dict(feature_dim=feature_dim, objective=objective,
                         hidden=hidden, components=components)
        self.input_normalizer = FeatureStandardizer(feature_dim)
        self.arm_body = nn.Sequential(nn.Linear(feature_dim, hidden), nn.Tanh(),
                                      nn.Linear(hidden, hidden), nn.Tanh())
        self.grip_body = nn.Sequential(nn.Linear(feature_dim, hidden), nn.Tanh(),
                                       nn.Linear(hidden, hidden), nn.Tanh())
        self.grip = nn.Linear(hidden, 3)
        k = self.components
        self.means = nn.Linear(hidden, 3 * k * 6)
        self.mix = nn.Linear(hidden, 3 * k)
        self.log_scales = nn.Linear(hidden, 3 * k * 3)
        self.register_buffer("arm_std", torch.tensor([.25, .25, .25, .001, .001, .001]))
        with torch.no_grad():
            self.means.weight.zero_()
            self.means.bias.zero_()
            # Different mixture probabilities break permutation symmetry without
            # adding arbitrary directional action offsets at initialization.
            self.log_scales.weight.zero_()
            self.log_scales.bias.fill_(math.log(.25))
        if objective == "mse":
            self.mix.requires_grad_(False)
            self.log_scales.requires_grad_(False)

    def parameters_for(self, features):
        x = self.input_normalizer(features)
        h = self.arm_body(x)
        b, k = len(x), self.components
        means = self.means(h).reshape(b, 3, k, 6)
        logits = self.mix(h).reshape(b, 3, k)
        scales = self.arm_std.reshape(1, 1, 1, 6).expand(b, 3, k, 6)
        if self.objective == "forward_kl":
            xyz = self.log_scales(h).reshape(b, 3, k, 3).clamp(math.log(.01), 0.).exp()
            scales = torch.cat((xyz, scales[..., 3:]), dim=-1)
        return self.grip(self.grip_body(x)), logits, means, scales

    def sample_losses(self, features, targets):
        """Return [state, teacher_sample]; do not average actions across modes."""
        if targets.ndim != 3 or targets.shape[0] != len(features) or targets.shape[-1] != 7:
            raise ValueError("Expected teacher targets [states, K, 7]")
        if targets.shape[1] < 1 or not torch.isfinite(targets).all():
            raise ValueError("Teacher targets must be nonempty and finite")
        grip_logits, mix_logits, means, scales = self.parameters_for(features)
        grip = targets[..., 6].sign().long() + 1
        state = torch.arange(len(features), device=features.device)[:, None]
        grip_loss = -F.log_softmax(grip_logits, -1)[state, grip]
        mu, sigma = means[state, grip], scales[state, grip]
        residual = (targets[..., None, :6] - mu) / sigma
        if self.objective == "mse":
            # Explicit weighted MSE; equivalent to fixed-Gaussian NLL up to
            # a constant, with the same categorical gripper cross entropy.
            arm_loss = .5 * residual[..., 0, :].square().sum(-1)
        else:
            log_density = -.5 * (residual.square() + math.log(2 * math.pi))
            log_density = (log_density - sigma.log()).sum(-1)
            weights = F.log_softmax(mix_logits[state, grip], -1)
            arm_loss = -torch.logsumexp(weights + log_density, -1)
        return arm_loss + grip_loss

    def state_losses(self, features, targets, valid):
        if valid.shape != targets.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("One boolean validity mask per actual teacher sample required")
        if not valid.any(1).all():
            raise ValueError("Every state needs at least one real teacher sample")
        losses = self.sample_losses(features, targets)
        return losses.masked_fill(~valid, 0).sum(1) / valid.sum(1)

    def deterministic_action_tensor(self, features):
        grip_logits, mix_logits, means, _ = self.parameters_for(features)
        state = torch.arange(len(features), device=features.device)
        grip = grip_logits.argmax(-1)
        component = mix_logits[state, grip].argmax(-1)
        arm = means[state, grip, component]
        return torch.cat((arm, (grip.to(arm.dtype) - 1).unsqueeze(-1)), -1)

    @torch.no_grad()
    def diagnostics(self, features):
        grip_logits, mix_logits, means, scales = self.parameters_for(features)
        gp, mp = grip_logits.softmax(-1), mix_logits.softmax(-1)
        weights = gp[:, :, None] * mp
        mean = (weights[..., None] * means).sum((1, 2))
        variance = (weights[..., None] * (scales.square()
                    + (means - mean[:, None, None]).square())).sum((1, 2))
        return dict(gripper_probabilities=gp, arm_variance=variance,
                    gripper_entropy=-(gp * gp.clamp_min(1e-9).log()).sum(-1))


def calibrate(head, features, manifest, semantic_gain=.05):
    """Fit once on TRAIN observations; preserve causal/shared history transforms."""
    if not 0 < semantic_gain <= 1:
        raise ValueError("Semantic gain must be in (0,1]")
    head.input_normalizer.fit(features, encoder_manifest=manifest)
    d = manifest["semantic_dim"]
    n = manifest["observation_feature_dim"]
    with torch.no_grad():
        for start in (0, n):
            head.input_normalizer.scale[start:start + d].div_(semantic_gain)
    head.input_normalizer.calibration_metadata.update(
        semantic_gain=semantic_gain, calibration_split="TRAIN",
        qualified_for_handoff=False,
    )


def equal_state_objective(head, features, targets, valid):
    """Equal states, then equal actual teacher draws within each state."""
    loss = head.state_losses(features, targets, valid).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite teacher fitting objective")
    return loss
