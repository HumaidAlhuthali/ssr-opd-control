#!/usr/bin/env python3
"""Clean, minimal DAgger-MSE vs. Distributional-OPD trainer for frozen base VLMs.

Addresses all 3 verified bugs from the earlier runs WITHOUT touching pinned
src/ssr_opd/vlm_comparison.py:
  1. Consistent variance floor (sigma_min = 0.05 = 1.0 cm) enforced directly in
     parameters_for() so fitting, diagnostics(), and decoding all agree.
  2. Fresh Adam optimizer state on every training/refinement round (never
     inherits converged 400-step second moments v_t).
  3. Full head trainable for MSE (freezing arm_body destroys MSE capacity).
  4. Saves clean, portable checkpoints with encoder_manifest + calibration so
     the evaluation and scheduler teammates can load them directly.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ssr_opd.vlm_comparison import (  # noqa: E402
    ConditionalMacroHead,
    calibrate,
    equal_state_objective,
)


class StableMacroHead(ConditionalMacroHead):
    """ConditionalMacroHead with configurable XYZ variance floor enforced everywhere."""

    def __init__(
        self,
        feature_dim: int,
        objective: str,
        hidden: int = 128,
        components: int = 4,
        min_xyz_std: float = 0.05,
        rotation_std: float = 0.1,
        dropout: float = 0.0,
        input_jitter_std: float = 0.0,
        jitter_excluded_indices: list[int] | None = None,
    ):
        super().__init__(feature_dim, objective, hidden=hidden, components=components)
        if not 0.05 <= min_xyz_std <= 1 or not 0 < rotation_std <= 1:
            raise ValueError("Expected XYZ floor >= 0.05 and positive normalized rotation std")
        self.min_xyz_std = float(min_xyz_std)
        self.spec["min_xyz_std"] = self.min_xyz_std
        self.spec["rotation_std"] = float(rotation_std)
        self.arm_std[3:] = rotation_std
        if not 0 <= dropout < 1 or not math.isfinite(input_jitter_std) or input_jitter_std < 0:
            raise ValueError("Invalid dropout or input jitter")
        excluded = list(jitter_excluded_indices or [])
        if any(type(i) is not int or not 0 <= i < feature_dim for i in excluded):
            raise ValueError("Jitter exclusions must identify valid feature dimensions")
        self.spec.update(dropout=float(dropout), input_jitter_std=float(input_jitter_std),
                         jitter_excluded_indices=excluded)
        self.input_jitter_std = float(input_jitter_std)
        mask = torch.ones(feature_dim)
        mask[excluded] = 0
        self.register_buffer("jitter_mask", mask, persistent=False)
        if dropout:
            # Drop hidden activations only; never apply dropout to the inputs.
            for name in ("arm_body", "grip_body"):
                body = getattr(self, name)
                setattr(self, name, torch.nn.Sequential(
                    body[0], body[1], torch.nn.Dropout(dropout),
                    body[2], body[3], torch.nn.Dropout(dropout)))

    def parameters_for(self, features: torch.Tensor):
        x = self.input_normalizer(features)
        if self.training and self.input_jitter_std:
            x = x + torch.randn_like(x) * self.input_jitter_std * self.jitter_mask
        h = self.arm_body(x)
        b, k = len(x), self.components
        means = self.means(h).reshape(b, 3, k, 6)
        logits = self.mix(h).reshape(b, 3, k)
        scales = self.arm_std.reshape(1, 1, 1, 6).expand(b, 3, k, 6)
        if self.objective == "forward_kl":
            xyz = (
                self.log_scales(h)
                .reshape(b, 3, k, 3)
                .clamp(math.log(self.min_xyz_std), 0.0)
                .exp()
            )
            scales = torch.cat((xyz, scales[..., 3:]), dim=-1)
        return self.grip(self.grip_body(x)), logits, means, scales


def train_head(
    *,
    features: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    encoder_manifest: dict,
    objective: str,
    updates: int = 400,
    lr: float = 3e-4,
    min_xyz_std: float = 0.05,
    semantic_gain: float = 0.3,
    parent_head: StableMacroHead | None = None,
    seed: int = 7,
    weight_decay: float = 0.0,
    dropout: float = 0.0,
    input_jitter_std: float = 0.0,
    batch_size: int | None = None,
    optimizer_kind: str = "adam",
    min_lr: float | None = None,
    state_weights: torch.Tensor | None = None,
    before_update=None,
) -> tuple[StableMacroHead, list[float]]:
    """Train from scratch (warmstart) or refine from a parent with FRESH Adam."""
    torch.manual_seed(seed)
    if updates < 1 or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("Expected positive updates and nonnegative finite weight decay")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("Batch size must be a positive integer")
    if optimizer_kind not in ("adam", "adamw") or (min_lr is not None and not 0 < min_lr <= lr):
        raise ValueError("Invalid optimizer or cosine learning-rate bounds")
    weights = torch.ones(len(features), device=features.device)
    if state_weights is not None:
        weights = torch.as_tensor(state_weights, dtype=torch.float32, device=features.device)
        if (weights.shape != (len(features),) or not torch.isfinite(weights).all()
                or not (weights > 0).all()):
            raise ValueError("State weights must be finite and positive")
    weights = weights / weights.sum()
    if parent_head is None:
        excluded = []
        if input_jitter_std:
            if (encoder_manifest.get("history_mode") != "one_transition"
                    or encoder_manifest.get("state_encoding") != "continuous"):
                raise ValueError("Jitter requires the declared continuous history schema")
            n = encoder_manifest["observation_feature_dim"]
            # Prior/current native gripper command, prior signed macro command, validity mask.
            excluded = [n-1, 2*n-1, 2*n+6, 2*n+7]
        head = StableMacroHead(features.shape[1], objective, min_xyz_std=min_xyz_std,
            dropout=dropout, input_jitter_std=input_jitter_std,
            jitter_excluded_indices=excluded)
        head.to(features.device)
        calibrate(head, features, encoder_manifest, semantic_gain=semantic_gain)
    else:
        if (parent_head.objective != objective or
                parent_head.spec["feature_dim"] != features.shape[1]):
            raise ValueError("Parent objective or feature dimensions differ")
        head = copy.deepcopy(parent_head)
        head.to(features.device)
        head.requires_grad_(True)
        if objective == "mse":
            head.mix.requires_grad_(False)
            head.log_scales.requires_grad_(False)

    # Always fresh Adam — never inherit converged v_t across dataset expansions.
    optimizer = torch.optim.AdamW if optimizer_kind == "adamw" else torch.optim.Adam
    opt = optimizer([p for p in head.parameters() if p.requires_grad], lr=lr,
                    weight_decay=weight_decay)
    schedule = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=min_lr)
                if min_lr is not None else None)
    losses: list[float] = []
    head.train()
    for _ in range(updates):
        if before_update is not None:
            before_update()
        opt.zero_grad(set_to_none=True)
        if batch_size is None:
            loss = (head.state_losses(features, targets, valid) * weights).sum()
        else:
            selected = torch.multinomial(weights, batch_size, replacement=True)
            loss = equal_state_objective(
                head, features[selected], targets[selected], valid[selected])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        if schedule is not None:
            schedule.step()
        losses.append(float(loss.detach()))
    head.eval()
    return head, losses


def save_portable_checkpoint(
    path: Path,
    head: StableMacroHead,
    encoder_manifest: dict,
    *,
    label_count: int,
    round_name: str,
    objective: str,
    extra: dict | None = None,
) -> None:
    payload = {
        "kind": "simple-base-vlm-opd-checkpoint-v1",
        "spec": head.spec,
        "model": head.state_dict(),
        "encoder_manifest": encoder_manifest,
        "input_calibration": copy.deepcopy(head.input_normalizer.calibration_metadata),
        "objective": objective,
        "round_name": round_name,
        "unique_labeled_states": int(label_count),
    }
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_portable_checkpoint(path: Path, device: str = "cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    head = StableMacroHead(**payload["spec"]).to(device)
    head.load_state_dict(payload["model"], strict=True)
    head.input_normalizer.calibration_metadata = payload["input_calibration"]
    return head.eval(), payload


if __name__ == "__main__":
    # Quick local sanity test on cached 500M features (zero GPU, <2s)
    data = torch.load(
        ROOT / "docs/assets/base-vlm-opd500-demo/training-features.pt",
        map_location="cpu",
        weights_only=True,
    )
    x, y, v = data["features"][:8], data["targets"][:8], data["valid"][:8]
    for obj in ("mse", "forward_kl"):
        h, ls = train_head(
            features=x, targets=y, valid=v,
            encoder_manifest=data["encoder_manifest"],
            objective=obj, updates=100, lr=3e-4, min_xyz_std=0.05,
        )
        with torch.no_grad():
            _, _, _, scales = h.parameters_for(x)
            min_std_cm = float((scales[..., :3] * 20.0).min())
        print(f"{obj:10s}: loss {ls[0]:.3f} -> {ls[-1]:.3f}, min_xyz_std_cm={min_std_cm:.3f}")
