from __future__ import annotations

import numpy as np
import torch

from .losses import categorical_forward_kl, sampled_forward_cross_entropy
from .policy import Student
from .replay import ReplayBuffer


class DistillationTrainer:
    """One explicit conditional-distribution update on the supplied replay batch.

    The caller owns collection and replay sampling. Historical student rollouts
    are valid supervised targets, but their state weighting differs from that of
    the current policy; this update does not claim strict on-policy estimation.
    """

    def __init__(self, student: Student, learning_rate: float):
        self.student = student
        self.optimizer = torch.optim.Adam(student.parameters(), lr=learning_rate)
        self.updates = 0
        self.last_diagnostics = None

    def update(self, batch) -> float:
        if not batch:
            raise ValueError("Distillation requires a nonempty batch")
        self.student.train()
        features = torch.as_tensor(
            np.stack([x.features for x in batch]), dtype=torch.float32, device=self.student.device
        )
        if any(x.target.kind != self.student.kind for x in batch):
            raise ValueError("Teacher and student action representations differ")
        targets = torch.as_tensor(
            np.stack([x.target.values for x in batch]),
            dtype=torch.float32,
            device=self.student.device,
        )
        if self.student.kind == "categorical":
            loss = categorical_forward_kl(self.student(features), targets)
        else:
            loss = sampled_forward_cross_entropy(self.student.distribution(features), targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite distillation loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients = {}
        if self.student.gripper_mode == "categorical":
            k = self.student.components
            row_groups = {
                "mixture": slice(0, k), "arm_mean": slice(k, 7 * k),
                "arm_log_scale": slice(7 * k, 13 * k),
            }
            if not self.student.separate_gripper_body:
                row_groups["gripper"] = slice(13 * k, 16 * k)
            for name, rows in row_groups.items():
                parts = [parameter.grad[rows].detach().square().sum()
                         for parameter in self.student.head.parameters()
                         if parameter.grad is not None]
                gradients[name] = float(torch.stack(parts).sum().sqrt()) if parts else 0.0
            if self.student.separate_gripper_body:
                parts = [p.grad.detach().square().sum()
                         for p in self.student.gripper_head.parameters() if p.grad is not None]
                gradients["gripper"] = float(torch.stack(parts).sum().sqrt()) if parts else 0.0
        norm = torch.nn.utils.clip_grad_norm_(
            self.student.parameters(), 5, error_if_nonfinite=True,
        )
        self.last_diagnostics = {
            "update": self.updates + 1, "loss": float(loss.detach()),
            "preclip_total_gradient_norm": float(norm),
            "global_clip_factor": min(1.0, 5.0 / (float(norm) + 1e-6)),
            "preclip_head_gradient_norms": gradients,
            "covariance_mode": self.student.covariance_mode,
        }
        self.optimizer.step()
        self.updates += 1
        return float(loss.detach())


class SupportMonitor:
    """Simple feature-range OOD heuristic; explicitly not calibrated epistemic uncertainty."""

    def fit(self, replay: ReplayBuffer):
        x = np.stack([e.features for e in replay.items])
        self.low, self.high = x.min(0), x.max(0)

    def unfamiliar(self, features: np.ndarray) -> bool:
        if not np.isfinite(features).all():
            return True
        if not hasattr(self, "low"):
            return True
        margin = np.maximum(self.high - self.low, 0.1) * 0.2
        outside = (features < self.low - margin) | (features > self.high + margin)
        return bool(outside.mean() > 0.05)
