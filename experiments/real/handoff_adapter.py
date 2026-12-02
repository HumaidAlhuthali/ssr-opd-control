"""Bridge: adaptive handoff decisions -> the team's MacroActionHandoff (src/ssr_opd/macro_handoff.py).

At each paused macro boundary the live loop calls `step(task_id, features)` and gets back
(owner, label_mode, reason). Then, unchanged team API:

    owner, label, reason = policy.step(task_id, features)
    handoff.select_owner(owner, reason=reason)
    ticket = handoff.issue_ticket(owner, policy_id=...)
    raw = teacher_macro(ticket.observation) if owner == "teacher" else student_macro(ticket.observation)
    handoff.dispatch(ticket, raw)
    if label == "async":   queue a PEAR label for this observation (serialize with the student if co-located)
    on every PEAR label:   policy.on_label(task_id, student_action, teacher_draws, reason)
    at episode end:        n = policy.end_episode(task_id, success); label the last n student states

PEAR runs on a separate machine (never the 4090). With `teacher_live=True` (networked PEAR server, e.g.
through the SSH tunnel in docs/teacher-4090.md) a takeover pauses the simulator until PEAR answers.
With `teacher_live=False` (offline PEAR machine, labels exchanged as files per batch) nobody can take
over live: the policy returns owner "halt" for a takeover (stop the episode safely and queue the state)
and turns teacher-led phases into "student acts, every state queued for the next labeling batch".

The epistemic score is the last-layer Laplace variance of the *deployed* head (no extra fits, ~0.1 ms);
pass `ensemble_heads` to use the team's bootstrap-ensemble disagreement instead.
"""
from __future__ import annotations

import numpy as np
import torch

from opd_control.handoff.controller import HandoffConfig, HandoffController

from .common import kappa, last_layer, posterior_from


class AdaptiveOwnerPolicy:
    def __init__(self, head, train_features: torch.Tensor, n_tasks: int, cfg: HandoffConfig | None = None,
                 ensemble_heads=None, accept_tol_cm: float = 2.0, teacher_live: bool = True) -> None:
        self.teacher_live = teacher_live
        self.head = head
        self.ctrl = HandoffController(cfg or HandoffConfig(), n_tasks)
        self.post = posterior_from(head, train_features)
        self.ensemble = ensemble_heads
        self.tol = accept_tol_cm
        self.student_steps = {t: 0 for t in range(n_tasks)}

    @torch.no_grad()
    def scores(self, features: torch.Tensor) -> dict:
        x = features.reshape(1, -1).float()
        phi = last_layer(self.head, x)
        out = {"epistemic": float(self.post.variance(phi, np.ones(1))[0])}
        if self.ensemble:
            acts = torch.stack([h.deterministic_action_tensor(x)[0, :3] for h in self.ensemble])
            out["entropy"] = float(acts.var(0, unbiased=True).mean())
        else:
            grip, mix, mu, sigma = self.head.parameters_for(x)
            w = grip.softmax(-1)[:, :, None] * mix.softmax(-1)
            mean = (w[..., None] * mu).sum((1, 2))
            out["entropy"] = float((w[..., None] * (sigma.square() + (mu - mean[:, None, None]).square()))
                                   .sum((1, 2))[0, :3].mean())
        return out

    def step(self, task_id: int, features: torch.Tensor):
        d = self.ctrl.decide(task_id, self.scores(features))
        if not self.teacher_live and d.actor == "teacher":
            if d.reason == "gate_takeover":
                return "halt", "batch", d.reason
            self.student_steps[task_id] += 1
            return "student", "batch", d.reason
        if d.actor == "student":
            self.student_steps[task_id] += 1
        return d.actor, d.label, d.reason

    def on_label(self, task_id: int, student_action: torch.Tensor, teacher_draws: torch.Tensor, reason: str) -> None:
        """Acceptance = the student's action is within tol (cm, normalized x20) of the first PEAR draw in XYZ."""
        err_cm = float((student_action.detach()[:3] - teacher_draws[0, :3]).abs().max()) * 20.0
        self.ctrl.on_label(task_id, err_cm <= self.tol, reason)

    def end_episode(self, task_id: int, success: bool) -> int:
        n = self.ctrl.hindsight_budget(task_id, not success, self.student_steps[task_id])
        self.ctrl.end_episode(task_id, success, self.student_steps[task_id] > 0)
        self.student_steps[task_id] = 0
        return n
