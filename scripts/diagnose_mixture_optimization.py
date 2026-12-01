"""Training-only optimization probes on archived teacher action samples.

No simulator, teacher query, action-label regression, or outer-holdout selection.
All objectives are the same sampled joint arm/gripper negative log likelihood.
Alternative parameterizations and fixed covariance are diagnostic candidates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from diagnose_student_conditioning import (
    action_errors,
    group_split,
    representative_tiny_indices,
    sha256,
)
from torch import nn

from ssr_opd.hybrid_distribution import HybridActionMixture
from ssr_opd.losses import sampled_forward_cross_entropy
from ssr_opd.policy import Student


class Probe(Student):
    """Identical likelihood; optionally reparameterize means/scales or share scales."""

    def __init__(self, spec, x, y, *, mode, seed):
        torch.manual_seed(seed)
        initialized = ({"mean_initialization": "zero",
                        "initial_action_std": [0.25] * 3 + [0.001] * 3}
                       if mode == "production-zero" else {})
        super().__init__(**{**spec, "gripper_mode": "categorical",
                           "feature_normalization": "standardize", "min_action_std": 0.001,
                           **initialized})
        self.fit_input_normalizer(x)
        self.mode = mode
        self.update = 0
        self.register_buffer("target_mean", torch.zeros(6))
        self.register_buffer("target_scale", torch.ones(6))
        self.register_buffer("fixed_scale", torch.full((self.components, 6), 0.1))
        self.global_log_scale = nn.Parameter(torch.full((self.components, 6), math.log(0.1)))
        if mode.startswith("native") or mode == "production-zero":
            return
        if mode.startswith("zero-"):
            # Data-independent initial means and uncertainty. Mixture/gripper
            # logits keep their random initialization to avoid identical heads.
            with torch.no_grad():
                k = self.components
                loc_weights = self.head.weight[k:k + 6 * k].view(k, 6, -1)
                loc_bias = self.head.bias[k:k + 6 * k].view(k, 6)
                first_dimension = 0 if mode.startswith("zero-mean") else 3
                loc_weights[:, first_dimension:].zero_()
                loc_bias[:, first_dimension:].zero_()
                self.head.weight[k + 6 * k:k + 12 * k].zero_()
                self.head.bias[k + 6 * k:k + 12 * k].fill_(math.log(0.25))
                self.fixed_scale.fill_(0.25)
                self.global_log_scale.fill_(math.log(0.25))
            return
        values = y[..., :6].reshape(-1, 6)
        if "scaled" in mode:
            self.target_mean.copy_(values.mean(0))
            self.target_scale.copy_(values.std(0, correction=0).clamp_min(0.03))
        standardized = (values - self.target_mean) / self.target_scale
        # Deterministic k-means initialization uses only fitting teacher samples.
        # Each output component initially represents a different empirical mode.
        centers = standardized[torch.randperm(len(standardized))[:self.components]].clone()
        for _ in range(20):
            labels = torch.cdist(standardized, centers).argmin(1)
            for component in range(self.components):
                assigned = standardized[labels == component]
                if len(assigned):
                    centers[component] = assigned.mean(0)
        spread = standardized.std(0, correction=0).clamp_min(0.15)
        if "scaled" not in mode:
            spread = spread.clamp_max(0.5)
        if "small" in mode:
            spread.fill_(0.15)
        with torch.no_grad():
            self.head.weight.mul_(0.05)
            self.head.bias.zero_()
            k = self.components
            self.head.bias[k:k + 6 * k] = centers.flatten()
            self.head.bias[k + 6 * k:k + 12 * k] = spread.log().repeat(k)
            # A balanced initial categorical avoids erasing the rare gripper class.
            self.fixed_scale.copy_(spread[None, :].expand(k, -1))
            self.global_log_scale.copy_(spread.log()[None, :].expand(k, -1))

    def parts(self, features):
        out = self(features)
        k = self.components
        logits, loc, log_scale, grip = torch.split(out, [k, k * 6, k * 6, k * 3], -1)
        loc = loc.reshape(-1, k, 6) * self.target_scale + self.target_mean
        if "anneal" in self.mode:
            fraction = min(1.0, max(0.0, (self.update - 250) / 1250))
            width = 0.25 * (0.1 ** fraction)
            scale = torch.full_like(loc, width)
        elif "global" in self.mode:
            scale = self.global_log_scale.clamp(-7, 1).exp().expand(len(features), -1, -1)
        elif "fixed" in self.mode or ("warmup" in self.mode and self.update < 1000):
            scale = self.fixed_scale.expand(len(features), -1, -1)
        else:
            scale = log_scale.reshape(-1, k, 6).clamp(-7, 1).exp()
        scale = (scale * self.target_scale).clamp_min(0.03 if "floor" in self.mode else 0.001)
        return logits, loc, scale, grip.reshape(-1, k, 3)

    def distribution(self, features):
        return HybridActionMixture(*self.parts(features))

    def deterministic_action_tensor(self, features):
        logits, loc, _, grip = self.parts(features)
        components = torch.cat((loc, (grip.argmax(-1) - 1).to(loc.dtype).unsqueeze(-1)), -1)
        return components[torch.arange(len(features)), logits.argmax(-1)]


@torch.no_grad()
def metrics(model, x, y, seed=7):
    logits, loc, scale, grip = model.parts(x)
    distribution = model.distribution(x)
    actions = model.deterministic_action_tensor(x)
    arm_nll = distribution.arm_distribution.log_prob(y.transpose(0, 1)[..., :6].unsqueeze(-2))
    grip_classes = torch.sign(y.transpose(0, 1)[..., 6]).long() + 1
    grip_nll = distribution.gripper_distribution.log_prob(grip_classes.unsqueeze(-1))
    responsibilities = (logits.log_softmax(-1) + arm_nll + grip_nll).softmax(-1)
    target_distance_cm = ((y[:, :, None, :3] - loc[:, None, :, :3]) * 20).square().mean(-1)
    # Expected target-to-component distance weights all empirical teacher samples.
    nearest_component_rmse = target_distance_cm.min(-1).values.mean().sqrt()
    mixture_probs = logits.softmax(-1)
    marginal_grip = (mixture_probs[..., None] * grip.softmax(-1)).sum(1)
    teacher_grip = torch.stack([
        (torch.sign(y[..., 6]) == sign).float().mean(1) for sign in (-1, 0, 1)
    ], -1)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    nll = -distribution.log_prob(y.transpose(0, 1)).mean(0)
    shuffled_nll = -model.distribution(x[perm]).log_prob(y.transpose(0, 1)).mean(0)
    return {
        **action_errors(actions, y),
        "matched_nll": float(nll.mean()), "permuted_nll": float(shuffled_nll.mean()),
        "mean_conditioning_gain": float((shuffled_nll - nll).mean()),
        "teacher_samples_to_nearest_component_xyz_rmse_cm": float(nearest_component_rmse),
        "mean_mixture_weights": mixture_probs.mean(0).tolist(),
        "mean_posterior_responsibilities": responsibilities.mean((0, 1)).tolist(),
        "component_argmax_counts": logits.argmax(-1).bincount(minlength=model.components).tolist(),
        "mean_arm_scales_normalized": scale.mean((0, 1)).tolist(),
        "posterior_weighted_arm_scales_normalized": (
            responsibilities.mean(0)[..., None] * scale).sum(1).mean(0).tolist(),
        "gripper_probability_mae": (marginal_grip - teacher_grip).abs().mean(0).tolist(),
        "gripper_probabilities_on_close_targets": marginal_grip[teacher_grip[:, 0] > 0].tolist(),
        "deterministic_gripper_counts": (torch.sign(actions[:, 6]).long() + 1).bincount(
            minlength=3).tolist(),
    }


def train_probe(model, x, y, updates, lr, batch_size, seed, clipping):
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    traces = []
    for update in range(updates):
        model.update = update
        ids = torch.randint(len(x), (batch_size,), generator=generator)
        loss = sampled_forward_cross_entropy(model.distribution(x[ids]), y[ids])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite diagnostic loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradnorm = nn.utils.clip_grad_norm_(model.parameters(), clipping, error_if_nonfinite=True)
        if update in (0, 10, 100, 500, updates - 1):
            k = model.components
            grad = model.head.weight.grad
            traces.append({
                "update": update, "loss": float(loss.detach()), "gradient_norm": float(gradnorm),
                "mean_head_gradient_norm": float(grad[k:k + 6 * k].norm()),
                "xyz_mean_head_gradient_norm": float(
                    grad[k:k + 6 * k].reshape(k, 6, -1)[:, :3].norm()),
                "rotation_mean_head_gradient_norm": float(
                    grad[k:k + 6 * k].reshape(k, 6, -1)[:, 3:].norm()),
                "scale_head_gradient_norm": float(grad[k + 6 * k:k + 12 * k].norm()),
                "gripper_head_gradient_norm": float(grad[k + 12 * k:].norm()),
            })
        optimizer.step()
    model.update = updates
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=1800)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--clip", type=float, default=5)
    parser.add_argument("--partition", choices=("tiny", "inner", "full-fit"), default="tiny")
    parser.add_argument("--features", choices=("full", "proprio", "pca8", "pca16"),
                        default="full")
    parser.add_argument("--modes", nargs="+", default=[
        "native", "initialized", "global", "fixed", "scaled", "scaled-global", "scaled-fixed",
    ])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Fresh output directory required")
    torch.set_num_threads(1)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    examples = state["replay"]
    x = torch.stack([row["features"] for row in examples]).float()
    y = torch.stack([row["values"] for row in examples]).float()
    train_ids, outer_ids, episode_ids = group_split(
        examples, 0.2, 20261130, config=state["config"],
    )
    outer_train = [examples[i] for i in train_ids]
    inner_fit, inner_validation, _ = group_split(
        outer_train, 0.2, 20261201, config=state["config"],
    )
    fit_ids = [train_ids[i] for i in inner_fit]
    validation_ids = [train_ids[i] for i in inner_validation]
    if args.partition == "tiny":
        fit_ids = representative_tiny_indices(y, episode_ids, fit_ids)
    elif args.partition == "full-fit":
        fit_ids, validation_ids = train_ids, []
    transform = {"kind": args.features, "fit_ids": fit_ids}
    if args.features == "proprio":
        x = x[:, -7:]
    elif args.features.startswith("pca"):
        visual_mean = x[fit_ids, :-7].mean(0)
        visual_scale = x[fit_ids, :-7].std(0, correction=0).clamp_min(0.05)
        normalized_visual = (x[:, :-7] - visual_mean) / visual_scale
        _, _, vectors = torch.linalg.svd(normalized_visual[fit_ids], full_matrices=False)
        basis = vectors[:int(args.features[3:])].T
        x = torch.cat((normalized_visual @ basis, x[:, -7:]), -1)
        transform.update(mean=visual_mean, scale=visual_scale, basis=basis)
    model_spec = {**state["model_spec"], "feature_dim": x.shape[-1]}
    args.output.mkdir(parents=True)
    report = {
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "fit_ids": fit_ids, "inner_validation_ids": validation_ids,
        "outer_holdout_ids_not_evaluated": outer_ids,
        "outer_holdout_evaluated": False,
        "teacher_samples_per_observation": y.shape[1],
        "objective": "Sampled joint forward cross entropy; every teacher sample contributes",
        "candidates": {},
    }
    for mode in args.modes:
        model = Probe(model_spec, x[fit_ids], y[fit_ids], mode=mode, seed=20261130)
        initial = metrics(model, x[fit_ids], y[fit_ids])
        traces = train_probe(model, x[fit_ids], y[fit_ids], args.updates, args.lr,
                             args.batch_size, 20261131, args.clip)
        result = {"initial": initial, "trace": traces,
                  "fit": metrics(model, x[fit_ids], y[fit_ids])}
        if validation_ids and args.partition != "tiny":
            result["inner_validation"] = metrics(model, x[validation_ids], y[validation_ids])
        report["candidates"][mode] = result
        torch.save({"model_spec": model.spec, "mode": mode, "state_dict": model.state_dict(),
                    "fit_ids": fit_ids, "offline_updates": args.updates,
                    "feature_transform": transform,
                    "source_checkpoint_sha256": report["source_checkpoint_sha256"],
                    "diagnostic_only": True}, args.output / f"{mode}.pt")
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"mode": mode, "fit": result["fit"],
                          "inner_validation": result.get("inner_validation")}), flush=True)


if __name__ == "__main__":
    main()
