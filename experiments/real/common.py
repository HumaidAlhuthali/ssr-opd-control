"""Shared pieces for the real (RTX 4090 / LIBERO / PEAR) scheduler experiments.

Everything here works on the team's canonical feature files ({features [N,D], targets [N,K,7],
valid [N,K], rows, encoder_manifest}) and portable heads (StableMacroHead). Decision logic comes from
edge_scheduler (lepig, gain_model) so the simulator and the real runs share one implementation.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from edge_scheduler.lepig import FisherPosterior, greedy_select, lepig_scores  # noqa: E402


def load_features(path) -> dict:
    d = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("features", "targets", "valid", "rows", "encoder_manifest"):
        if k not in d:
            raise ValueError(f"{path}: missing {k!r}; expected the canonical feature-file schema")
    return d


@torch.no_grad()
def last_layer(head, features: torch.Tensor) -> np.ndarray:
    """The head's last hidden layer (input to the mixture outputs): Laplace/LEPIG features."""
    head.eval()
    return head.arm_body(head.input_normalizer(features)).double().numpy()


@torch.no_grad()
def kappa(head, features: torch.Tensor) -> np.ndarray:
    """Effective precision of the mixture mean head (Fisher weight), mean over gripper branches."""
    head.eval()
    grip, mix, mu, sigma = head.parameters_for(features)
    w = grip.softmax(-1)[:, :, None] * mix.softmax(-1)                 # [N, 3, k]
    prec = (1.0 / sigma[..., :3].clamp_min(1e-3).square()).mean(-1)   # [N, 3, k]
    return (w * prec).sum((1, 2)).double().numpy()


@torch.no_grad()
def state_losses(head, features, targets, valid) -> np.ndarray:
    head.eval()
    return head.state_losses(features, targets, valid).double().numpy()


def posterior_from(head, features: torch.Tensor, prior: float = 1.0) -> FisherPosterior:
    phi = last_layer(head, features)
    post = FisherPosterior(phi.shape[1], prior_precision=prior)
    post.absorb(phi, kappa(head, features))
    post.refresh()
    return post


def lepig_rank(head, post: FisherPosterior, cand: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    return lepig_scores(post.S, last_layer(head, cand), kappa(head, cand), last_layer(head, target), kappa(head, target))


def paired_gate(parent_losses: np.ndarray, child_losses: np.ndarray, t_min: float = 1.0,
                mode: str = "noninferior") -> dict:
    """Deploy decision on FRESH labels neither model trained on (paired per-state losses).
    noninferior (default): deploy unless the child is reliably WORSE (t < -t_min) -- blocks regressions
                           without delaying ordinary progress (simulator E3b/E3c).
    superior:              deploy only if the child is reliably BETTER (t > t_min) -- stricter, slower."""
    d = np.asarray(parent_losses, float) - np.asarray(child_losses, float)   # > 0: child better
    if len(d) < 4:
        return dict(promote=False, reason="fewer than 4 fresh labels", n=len(d))
    se = d.std(ddof=1) / math.sqrt(len(d)) + 1e-12
    t = float(d.mean() / se)
    ok = t > t_min if mode == "superior" else t >= -t_min
    reason = ("fresh-label loss " + ("improved" if t > 0 else "not reliably worse")) if ok else \
             ("no reliable fresh-label improvement" if mode == "superior" else "child reliably worse on fresh labels")
    return dict(promote=ok, t=t, mean_improvement=float(d.mean()), n=len(d), mode=mode, reason=reason)


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


__all__ = ["load_features", "last_layer", "kappa", "state_losses", "posterior_from", "lepig_rank",
           "paired_gate", "greedy_select", "write_json", "ROOT"]
