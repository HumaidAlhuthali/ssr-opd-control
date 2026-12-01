from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal

from .feature_normalization import FeatureStandardizer
from .hybrid_distribution import HybridActionMixture


class Student(nn.Module):
    """Small state MLP or two-camera CNN, with a categorical or Gaussian mixture head.

    Continuous actions and standard deviations are in normalized macro-action units.
    The environment applies the shared execution bounds to both teacher and student.
    """

    def __init__(
        self,
        feature_dim: int,
        action_dim: int,
        kind: str = "categorical",
        hidden: int = 128,
        components: int = 4,
        image_side: int = 0,
        gripper_mode: str = "continuous",
        feature_normalization: str = "none",
        min_action_std: float | None = None,
        mean_initialization: str = "default",
        initial_action_std: list[float] | tuple[float, ...] | None = None,
        covariance_mode: str = "learned",
        fixed_action_std: list[float] | tuple[float, ...] | None = None,
        separate_gripper_body: bool = False,
    ):
        super().__init__()
        if kind not in ("categorical", "samples"):
            raise ValueError("Unknown action kind")
        if gripper_mode not in ("continuous", "categorical"):
            raise ValueError("Unknown gripper mode")
        if gripper_mode == "categorical" and (kind != "samples" or action_dim != 7):
            raise ValueError("Categorical gripper requires six arm dimensions plus one gripper")
        if type(separate_gripper_body) is not bool:
            raise ValueError("separate_gripper_body must be a boolean")
        if separate_gripper_body and (gripper_mode != "categorical" or image_side):
            raise ValueError("Separate gripper body requires vector hybrid arm/gripper features")
        if feature_normalization not in ("none", "standardize"):
            raise ValueError("Unknown feature normalization")
        if feature_normalization == "standardize" and image_side:
            raise ValueError("Standardization applies to vector features, not raw image tensors")
        if min_action_std is None:
            # Legacy continuous checkpoints retain their old floor. The hybrid
            # robot head can concentrate well below the controller's tolerances.
            min_action_std = 1e-3 if gripper_mode == "categorical" else math.exp(-4)
        if (
            isinstance(min_action_std, bool)
            or not math.isfinite(min_action_std)
            or not 0 < min_action_std <= math.e
        ):
            raise ValueError("min_action_std must be finite, positive, and no greater than exp(1)")
        self.min_action_std = float(min_action_std)
        self.min_log_action_std = math.log(self.min_action_std)
        if mean_initialization not in ("default", "zero"):
            raise ValueError("Unknown mean_initialization")
        if kind != "samples" and (
            mean_initialization != "default" or initial_action_std is not None
        ):
            raise ValueError("Arm initialization requires sampled continuous actions")
        continuous_dim = 6 if gripper_mode == "categorical" else action_dim
        if initial_action_std is not None:
            if (
                not isinstance(initial_action_std, (list, tuple))
                or len(initial_action_std) != continuous_dim
                or any(
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not self.min_action_std <= value <= math.e
                    for value in initial_action_std
                )
            ):
                raise ValueError(
                    "initial_action_std must contain one finite value per continuous dimension "
                    "between min_action_std and exp(1)"
                )
            initial_action_std = [float(value) for value in initial_action_std]
        if covariance_mode not in ("learned", "fixed"):
            raise ValueError("Unknown covariance_mode")
        if covariance_mode == "fixed":
            if gripper_mode != "categorical":
                raise ValueError("Fixed covariance requires the hybrid arm/gripper policy")
            fixed_action_std = self._checked_fixed_action_std(fixed_action_std).tolist()
        elif fixed_action_std is not None:
            raise ValueError("fixed_action_std requires covariance_mode='fixed'")
        self.covariance_mode = covariance_mode
        # None is omitted from state_dict, preserving strict legacy checkpoint loads.
        self.register_buffer(
            "fixed_action_std",
            torch.tensor(fixed_action_std) if covariance_mode == "fixed" else None,
        )
        self.register_load_state_dict_post_hook(self._check_loaded_covariance)
        self.spec = dict(
            feature_dim=feature_dim,
            action_dim=action_dim,
            kind=kind,
            hidden=hidden,
            components=components,
            image_side=image_side,
            gripper_mode=gripper_mode,
            feature_normalization=feature_normalization,
            min_action_std=self.min_action_std,
            mean_initialization=mean_initialization,
            initial_action_std=initial_action_std,
            covariance_mode=covariance_mode,
            fixed_action_std=fixed_action_std,
        )
        # Omit the disabled option so existing specs/state dictionaries retain
        # their exact structure and strict legacy checkpoint loading still works.
        if separate_gripper_body:
            self.spec["separate_gripper_body"] = True
        self.separate_gripper_body = separate_gripper_body
        self.action_dim, self.kind, self.components = action_dim, kind, components
        self.image_side = image_side
        self.gripper_mode = gripper_mode
        self.feature_normalization = feature_normalization
        self.input_normalizer = (
            FeatureStandardizer(feature_dim, min_scale=0.05)
            if feature_normalization == "standardize" else nn.Identity()
        )
        if image_side:
            if feature_dim != 6 * image_side**2 + 7:
                raise ValueError(
                    "Vision features must contain two RGB images and seven state values"
                )
            self.vision = nn.Sequential(
                nn.Conv2d(6, 16, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
            )
            input_dim = 32 * 4 * 4 + 7
        else:
            input_dim = feature_dim
        self.body = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()
        )
        output_dim = action_dim if kind == "categorical" else components * (1 + 2 * action_dim)
        if gripper_mode == "categorical":
            output_dim = components * (1 + 2 * 6 + (0 if separate_gripper_body else 3))
        self.head = nn.Linear(hidden, output_dim)
        if separate_gripper_body:
            self.gripper_body = nn.Sequential(
                nn.Linear(input_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()
            )
            self.gripper_head = nn.Linear(hidden, components * 3)
        if kind == "samples":
            mean_rows = slice(components, components * (1 + continuous_dim))
            scale_rows = slice(components * (1 + continuous_dim),
                               components * (1 + 2 * continuous_dim))
            with torch.no_grad():
                if mean_initialization == "zero":
                    # Coordinates whose targets are all zero start at that exact
                    # optimum, avoiding spurious inverse-variance gradients.
                    self.head.weight[mean_rows].zero_()
                    self.head.bias[mean_rows].zero_()
                if initial_action_std is not None:
                    self.head.weight[scale_rows].zero_()
                    self.head.bias[scale_rows].copy_(
                        torch.tensor(initial_action_std).log().repeat(components)
                    )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_normalizer(x)
        if self.image_side:
            images = x[:, :-7].reshape(-1, 6, self.image_side, self.image_side)
            x = torch.cat((self.vision(images), x[:, -7:]), -1)
        output = self.head(self.body(x))
        if self.separate_gripper_body:
            # Keep the existing serialized output ordering and distribution
            # semantics; only the categorical feature representation is separate.
            output = torch.cat((output, self.gripper_head(self.gripper_body(x))), dim=-1)
        return output

    def fit_input_normalizer(self, features: torch.Tensor, encoder_manifest=None):
        """Fit once on training observations; evaluation never updates these buffers."""
        if self.feature_normalization != "standardize":
            raise ValueError("This policy does not use a fitted input normalizer")
        self.input_normalizer.fit(features, encoder_manifest=encoder_manifest)
        return self

    def _checked_fixed_action_std(self, values) -> torch.Tensor:
        if not isinstance(values, (list, tuple, torch.Tensor)):
            raise ValueError("fixed_action_std must be a six-axis vector")
        if isinstance(values, torch.Tensor):
            if values.dtype == torch.bool or values.is_complex():
                raise ValueError("fixed_action_std must contain real numbers")
        elif any(
            isinstance(value, bool) or not isinstance(value, (int, float)) for value in values
        ):
            raise ValueError("fixed_action_std must contain real numbers")
        if isinstance(values, torch.Tensor):
            scales = values.detach().to(device="cpu", dtype=torch.float64)
            # Check saved buffers against bounds in their stored precision.
            # E.g. float32(0.03) is slightly below the real number 0.03.
            bound_dtype = values.dtype if values.is_floating_point() else torch.float64
            lower = float(torch.tensor(self.min_action_std, dtype=bound_dtype))
            upper = float(torch.tensor(math.e, dtype=bound_dtype))
        else:
            scales = torch.as_tensor(values, dtype=torch.float64)
            lower, upper = self.min_action_std, math.e
        if (
            scales.shape != (6,) or not torch.isfinite(scales).all()
            or not ((scales >= lower) & (scales <= upper)).all()
        ):
            raise ValueError(
                "fixed_action_std requires six finite values between min_action_std and exp(1)"
            )
        return scales

    def _check_loaded_covariance(self, _module, _incompatible_keys) -> None:
        if self.covariance_mode == "fixed":
            self._checked_fixed_action_std(self.fixed_action_std)

    @torch.no_grad()
    def set_fixed_action_std(self, values) -> "Student":
        """Set prescribed training covariance; the checkpoint stores its current value.

        This changes no learned parameters or initial model specification. A caller
        may supply a bounded variance schedule; inference never advances a schedule.
        """
        if self.covariance_mode != "fixed":
            raise ValueError("set_fixed_action_std requires covariance_mode='fixed'")
        scales = self._checked_fixed_action_std(values)
        self.fixed_action_std.copy_(scales.to(self.fixed_action_std))
        return self

    def distribution(self, x: torch.Tensor):
        out = self(x)
        if self.kind == "categorical":
            return Categorical(logits=out)
        k, a = self.components, self.action_dim
        if self.gripper_mode == "categorical":
            logits, loc, log_scale, gripper_logits = torch.split(out, [k, k * 6, k * 6, k * 3], -1)
            scales = (
                self.fixed_action_std.reshape(1, 1, 6).expand(out.shape[0], k, 6)
                if self.covariance_mode == "fixed"
                else log_scale.reshape(-1, k, 6).clamp(self.min_log_action_std, 1).exp()
            )
            return HybridActionMixture(
                logits, loc.reshape(-1, k, 6), scales,
                gripper_logits.reshape(-1, k, 3),
            )
        logits, loc, log_scale = torch.split(out, [k, k * a, k * a], -1)
        loc = loc.reshape(-1, k, a)
        scale = log_scale.reshape(-1, k, a).clamp(self.min_log_action_std, 1).exp()
        return MixtureSameFamily(Categorical(logits=logits), Independent(Normal(loc, scale), 1))

    def deterministic_action_tensor(self, features: torch.Tensor) -> torch.Tensor:
        """The exact deterministic action rule shared by runtime and exported policies."""
        output = self(features)
        if self.kind == "categorical":
            return output.argmax(-1)
        k, a = self.components, self.action_dim
        if self.gripper_mode == "categorical":
            logits, loc, _, gripper_logits = torch.split(output, [k, k * 6, k * 6, k * 3], -1)
            loc = loc.reshape(-1, k, 6)
            gripper = gripper_logits.reshape(-1, k, 3).argmax(-1).to(loc.dtype) - 1
            components = torch.cat((loc, gripper.unsqueeze(-1)), dim=-1)
        else:
            logits, loc, _ = torch.split(output, [k, k * a, k * a], -1)
            components = loc.reshape(-1, k, a)
        selected = logits.argmax(-1).reshape(-1, 1, 1).expand(-1, 1, a)
        return components.gather(1, selected).squeeze(1)

    @torch.no_grad()
    def act(self, features: np.ndarray, deterministic: bool = False):
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device).unsqueeze(0)
        dist = self.distribution(x)
        action = self.deterministic_action_tensor(x) if deterministic else dist.sample()
        if self.kind == "categorical":
            uncertainty = float(dist.entropy()[0] / math.log(self.action_dim))
            return int(action.item()), uncertainty
        uncertainty = float(dist.variance.mean(-1).sqrt()[0].clamp(0, 1))
        return action[0].cpu().numpy(), uncertainty
