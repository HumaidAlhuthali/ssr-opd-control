"""Fixed calibration statistics for a frozen observation encoder.

Fit only on training observations before optimization. Statistics are checkpoint
buffers, not a moving average: replay and deployed observations use the same
transform throughout a policy's lifetime.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class FeatureStandardizer(nn.Module):
    def __init__(self, feature_dim: int, min_scale: float = 0.05):
        super().__init__()
        if not isinstance(feature_dim, int) or isinstance(feature_dim, bool) or feature_dim < 1:
            raise ValueError("feature_dim must be a positive integer")
        if not math.isfinite(min_scale) or min_scale <= 0:
            raise ValueError("min_scale must be finite and positive")
        self.feature_dim = feature_dim
        self.min_scale = float(min_scale)
        self.register_buffer("mean", torch.zeros(feature_dim))
        self.register_buffer("scale", torch.ones(feature_dim))
        self.register_buffer("fitted", torch.tensor(False))
        # A Python readiness guard is traceable, unlike bool(a Tensor). The
        # serialized buffer remains authoritative after every state-dict load.
        self._ready = False
        self.calibration_metadata = None
        self.register_load_state_dict_post_hook(self._after_load)

    def _after_load(self, _module, _incompatible_keys) -> None:
        # Tensor-only loads cannot establish provenance for the incoming statistics.
        self.calibration_metadata = None
        self._ready = bool(self.fitted)
        if self._ready and (
            not torch.isfinite(self.mean).all()
            or not torch.isfinite(self.scale).all()
            or not (self.scale > 0).all()
        ):
            self._ready = False
            raise ValueError("Checkpoint contains invalid feature calibration statistics")

    def _check(self, features: torch.Tensor) -> None:
        if features.ndim not in (1, 2) or features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Expected [{self.feature_dim}] or [batch, {self.feature_dim}] features"
            )
        if features.numel() == 0 or (
            not torch.compiler.is_compiling() and not torch.isfinite(features).all()
        ):
            raise ValueError("Features must be nonempty and finite")

    @torch.no_grad()
    def configure_fixed(self, mean, scale, *, feature_schema: str) -> "FeatureStandardizer":
        """Install declared physical units, without estimating dataset statistics."""
        if bool(self.fitted):
            raise RuntimeError("Feature statistics already fitted; never refit a trained policy")
        mean = torch.as_tensor(mean, dtype=self.mean.dtype, device=self.mean.device)
        scale = torch.as_tensor(scale, dtype=self.scale.dtype, device=self.scale.device)
        if (mean.shape != self.mean.shape or scale.shape != self.scale.shape
                or not torch.isfinite(mean).all() or not torch.isfinite(scale).all()
                or not (scale > 0).all() or not isinstance(feature_schema, str)
                or not feature_schema):
            raise ValueError(
                "Fixed calibration requires finite matched mean/positive scale and schema"
            )
        self.mean.copy_(mean)
        self.scale.copy_(scale)
        self.fitted.fill_(True)
        self._ready = True
        self.calibration_metadata = dict(
            kind="declared-physical-scales-v1", feature_schema=feature_schema,
            mean=mean.cpu().tolist(), scale=scale.cpu().tolist(),
            estimated_from_data=False,
        )
        return self

    @torch.no_grad()
    def fit(self, training_features, encoder_manifest=None) -> "FeatureStandardizer":
        if bool(self.fitted):
            raise RuntimeError("Feature statistics already fitted; never refit a trained policy")
        features = torch.as_tensor(
            training_features, dtype=self.mean.dtype, device=self.mean.device
        )
        self._check(features)
        if features.ndim != 2 or features.shape[0] < 2:
            raise ValueError("Calibration requires at least two training observations")
        mean = features.mean(0)
        scale = features.std(0, correction=0).clamp_min(self.min_scale)
        unique = int(torch.unique(features.detach().cpu(), dim=0).shape[0])
        metadata = dict(
            kind="training-feature-standardization-v1", observations=len(features),
            unique_observations=unique, min_scale=self.min_scale,
            rules={"all_features": "training mean and population std, floored at min_scale"},
        )
        if encoder_manifest is not None:
            from .vlm import encoder_preprocessing_manifest

            if encoder_manifest.get("state_encoding") != "continuous":
                raise ValueError("Block calibration requires the continuous-v4 encoder manifest")
            history_mode = encoder_manifest.get("history_mode", "none")
            expected = encoder_preprocessing_manifest(
                encoder_manifest["model_id"], encoder_manifest["revision"],
                encoder_manifest["semantic_dim"], encoder_manifest["spatial_side"], "continuous",
                history_mode, encoder_manifest.get("action_contract", "bounded"),
            )
            if (
                expected["feature_dim"] != self.feature_dim
                or any(encoder_manifest.get(key) != value for key, value in expected.items())
            ):
                raise ValueError(
                    "Calibration manifest differs from continuous-v4 feature schema or v5 history"
                )
            if unique < 3:
                raise ValueError("Continuous calibration needs three unique observations")
            semantic = expected["semantic_dim"]
            proprio = semantic + 6 * expected["spatial_side"]**2
            if history_mode == "one_transition":
                observation_dim = expected["observation_feature_dim"]
                previous = features[:, :observation_dim]
                current = features[:, observation_dim:2 * observation_dim]
                actions, valid = features[:, -8:-1], features[:, -1]
                if (
                    not ((valid == 0) | (valid == 1)).all()
                    or (expected.get("action_contract", "bounded") != "upstream"
                        and not (actions.abs() <= 1 + 1e-6).all())
                    or not (actions[valid == 0] == 0).all()
                    or not torch.equal(previous[valid == 0], current[valid == 0])
                ):
                    raise ValueError("Invalid confirmed-action/history-mask or reset features")
                # Resets contribute once; confirmed previous observations share
                # exactly the same transform as current observations. Do not fit
                # different scales solely because one block represents the past.
                calibration = torch.cat((current, previous[valid == 1]), dim=0)
                unique_frames = int(torch.unique(calibration.detach().cpu(), dim=0).shape[0])
                if unique_frames < 3:
                    raise ValueError("Continuous history calibration needs three unique frames")
                mean = calibration.mean(0)
                scale = calibration.std(0, correction=0).clamp_min(self.min_scale)
            # Known bounded blocks must not inherit near-zero reset variance.
            # Only semantic features estimate a population standard deviation.
            mean[semantic:proprio], scale[semantic:proprio] = 0.5, 0.5
            scale[proprio:proprio + 3] = 1.0  # XYZ remain centered on training resets.
            mean[proprio + 3:proprio + 9], scale[proprio + 3:proprio + 9] = 0.0, 1.0
            mean[proprio + 9], scale[proprio + 9] = 0.5, 0.5
            mean[proprio + 10], scale[proprio + 10] = 0.0, 1.0
            metadata.update(
                kind="continuous-v4-fixed-physical-v1", feature_schema=expected["feature_schema"],
                semantic_dim=semantic, spatial_side=expected["spatial_side"],
                rules={
                    "semantic": "training mean and population std, floored at min_scale",
                    "rgb": {"mean": 0.5, "scale": 0.5},
                    "xyz_div_20": {"mean": "training calibration mean", "scale": 1.0},
                    "sin_cos_rpy": {"mean": 0.0, "scale": 1.0},
                    "width_div_8": {"mean": 0.5, "scale": 0.5},
                    "gripper_command": {"mean": 0.0, "scale": 1.0},
                },
            )
            if history_mode == "one_transition":
                mean = torch.cat((mean, mean, mean.new_zeros(8)))
                scale = torch.cat((scale, scale, scale.new_ones(8)))
                metadata.update(
                    kind="continuous-history-v5-fixed-physical-v1",
                    history_mode=history_mode,
                    observation_feature_dim=observation_dim,
                    calibration_frames=len(calibration), unique_frames=unique_frames,
                    shared_observation_transform=True,
                )
                if expected.get("action_contract") == "upstream":
                    metadata["action_contract"] = "upstream"
                metadata["rules"].update(
                    observation_statistics="pooled current and valid previous training frames",
                    previous_executed_action={"mean": 0.0, "scale": 1.0},
                    history_valid={"mean": 0.0, "scale": 1.0},
                )
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all():
            raise ValueError("Calibration statistics are not finite")
        self.mean.copy_(mean)
        self.scale.copy_(scale)
        self.fitted.fill_(True)
        self._ready = True
        self.calibration_metadata = metadata
        return self

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not self._ready:
            raise RuntimeError("Fit feature statistics on training observations before use")
        self._check(features)
        return (features - self.mean) / self.scale
