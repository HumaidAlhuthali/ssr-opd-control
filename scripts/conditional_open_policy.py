"""Zero-update modular PEAR policy; not an ordinary Student continuation.

The separated parent's CLOSE/HOLD joint densities are preserved. OPEN uses
that parent's total OPEN mass and the full parent's independent OPEN arm
conditional. No component alignment between parents is assumed.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from ssr_opd.hybrid_distribution import HybridActionMixture

KIND = 'pear-independent-conditional-open-v1'

class ConditionalOpenPolicy(nn.Module):
    def __init__(self, base, open_parent):
        super().__init__()
        if base.components != 4 or open_parent.components != 4:
            raise ValueError('This candidate requires the pinned four-component parents')
        if base.gripper_mode != 'categorical' or open_parent.gripper_mode != 'categorical':
            raise ValueError('Hybrid categorical gripper parents required')
        self.base, self.open_parent = base, open_parent
        self.kind, self.action_dim, self.gripper_mode = 'samples', 7, 'categorical'
        self.components = 12
        self.spec = dict(kind=KIND, base_spec=base.spec, open_spec=open_parent.spec,
                         joint_components=12, exact_gripper_classes=[-1, 0, 1],
                         deterministic_rule='base selected component/gripper; conditional OPEN mode')
        self.eval()
        self.requires_grad_(False)

    @property
    def device(self):
        return self.base.device

    def distribution(self, features):
        b, o = self.base.distribution(features), self.open_parent.distribution(features)
        base_joint = b.mixture_distribution.logits[..., :, None] + b.gripper_distribution.logits
        # Normalized log mass for each full-parent component given OPEN.
        open_joint = o.mixture_distribution.logits + o.gripper_distribution.logits[..., :, 2]
        open_log_norm = torch.logsumexp(open_joint, -1, keepdim=True)
        if not torch.isfinite(open_log_norm).all():
            raise ValueError('Full parent assigns no finite OPEN probability')
        open_conditional = open_joint - open_log_norm
        base_open_mass = torch.logsumexp(base_joint[..., :, 2], -1, keepdim=True)
        weights = torch.cat((base_joint[..., :, 0], base_joint[..., :, 1],
                             base_open_mass + open_conditional), -1)
        loc = torch.cat((b.arm_loc, b.arm_loc, o.arm_loc), -2)
        scale = torch.cat((b.arm_scale, b.arm_scale, o.arm_scale), -2)
        # Exact one-hot categorical components, including literal zero mass.
        grip = torch.full(weights.shape + (3,), -torch.inf, dtype=weights.dtype,
                          device=weights.device)
        grip[..., :4, 0] = 0
        grip[..., 4:8, 1] = 0
        grip[..., 8:, 2] = 0
        return HybridActionMixture(weights, loc, scale, grip)

    def selection_indices(self, features):
        """Trace both parent decisions; not a global joint-density maximizer."""
        b = self.base.distribution(features)
        o = self.open_parent.distribution(features)
        base_index = b.mixture_distribution.logits.argmax(-1)
        open_index = (o.mixture_distribution.logits +
                      o.gripper_distribution.logits[..., :, 2]).argmax(-1)
        return torch.stack((base_index, open_index), -1)

    def deterministic_action_tensor(self, features):
        original = self.base.deterministic_action_tensor(features)
        o = self.open_parent.distribution(features)
        selected = (o.mixture_distribution.logits +
                    o.gripper_distribution.logits[..., :, 2]).argmax(-1)
        arm = o.arm_loc.gather(-2, selected[..., None, None].expand(selected.shape + (1, 6))).squeeze(-2)
        result = original.clone()
        result[..., :6] = torch.where((original[..., 6] > 0)[..., None], arm, original[..., :6])
        return result

    @torch.no_grad()
    def act(self, features: np.ndarray, deterministic=False):
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device).unsqueeze(0)
        dist = self.distribution(x)
        action = self.deterministic_action_tensor(x) if deterministic else dist.sample()
        uncertainty = float(dist.variance.mean(-1).sqrt()[0].clamp(0, 1))
        return action[0].cpu().numpy(), uncertainty
