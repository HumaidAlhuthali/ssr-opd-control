"""Camera-specific controls for frozen continuous-state vision features.

These are diagnostic input interventions, not training augmentations. The caller
must obtain instructions from the same verified raw records as the features.
Semantic embeddings contain task text, so shuffling across tasks is forbidden.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from .vlm import encoder_preprocessing_manifest


def camera_feature_ranges(manifest):
    """Return image-derived [start, stop) blocks, excluding every state field."""
    if manifest.get("state_encoding") != "continuous":
        raise ValueError("Camera-only control requires a state-free continuous VLM prompt")
    expected = encoder_preprocessing_manifest(
        manifest["model_id"], manifest["revision"], manifest["semantic_dim"],
        manifest["spatial_side"], manifest["state_encoding"],
        manifest.get("history_mode", "none"), manifest.get("action_contract", "bounded"),
    )
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Camera-only control needs an exact preprocessing manifest")
    image_dim = expected["semantic_dim"] + 6 * expected["spatial_side"]**2
    if expected.get("history_mode") == "one_transition":
        offset = expected["observation_feature_dim"]
        return ((0, image_dim), (offset, offset + image_dim))
    return ((0, image_dim),)


def _instructions(instructions, size):
    if (
        not isinstance(instructions, (list, tuple)) or len(instructions) != size
        or any(not isinstance(value, str) or not value for value in instructions)
    ):
        raise ValueError("One nonempty verified task instruction is required per observation")
    return list(instructions)


def camera_permutation(instructions, *, history_valid=None, seed=7):
    """Make a reproducible derangement within task and history-validity groups.

    A singleton group cannot support the control and raises instead of silently
    leaving its cameras matched. The same permutation moves both temporal frames.
    """
    if not isinstance(instructions, (list, tuple)):
        raise ValueError("Task instructions must be a list or tuple")
    instructions = _instructions(instructions, len(instructions))
    if type(seed) is not int:
        raise ValueError("Permutation seed must be an integer")
    valid = np.zeros(len(instructions)) if history_valid is None else np.asarray(history_valid)
    if valid.shape != (len(instructions),) or not np.isin(valid, [0, 1]).all():
        raise ValueError("history_valid must contain one binary value per observation")
    groups = defaultdict(list)
    for index, (task, mask) in enumerate(zip(instructions, valid, strict=True)):
        groups[(task, int(mask))].append(index)
    if len(instructions) < 2 or any(len(indices) < 2 for indices in groups.values()):
        raise ValueError("Camera control needs at least two rows in every task/history group")
    rng = np.random.default_rng(seed)
    permutation = np.empty(len(instructions), dtype=np.int64)
    for indices in groups.values():
        order = rng.permutation(indices)
        permutation[order] = np.roll(order, 1)
    return permutation


def shuffle_camera_features(features, manifest, *, instructions, permutation):
    """Swap only image-derived features; keep both states, action and mask exact.

    Supports NumPy arrays and Torch tensors without changing dtype or device.
    This control is not a physically valid alternate observation. It measures
    whether camera information helps predict genuine held-out teacher targets.
    """
    ranges = camera_feature_ranges(manifest)
    if not isinstance(features, (np.ndarray, torch.Tensor)):
        raise ValueError("Expected a NumPy array or Torch tensor of vision features")
    if features.ndim != 2 or features.shape[1] != manifest["feature_dim"]:
        raise ValueError("Camera feature matrix differs from the declared feature layout")
    finite = torch.isfinite(features).all() if isinstance(features, torch.Tensor) else (
        np.isfinite(features).all()
    )
    if not finite:
        raise ValueError("Camera features must be finite")
    size = len(features)
    tasks = _instructions(instructions, size)
    permutation = np.asarray(permutation)
    if (
        size < 2 or permutation.shape != (size,) or permutation.dtype.kind not in "iu"
        or not np.array_equal(np.sort(permutation), np.arange(size))
        or np.any(permutation == np.arange(size))
    ):
        raise ValueError("Camera permutation must be a bijection with no fixed points")
    if any(tasks[index] != tasks[source] for index, source in enumerate(permutation)):
        raise ValueError("Camera permutation must preserve the exact task instruction")
    if manifest.get("history_mode") == "one_transition":
        valid = features[:, -1]
        valid = valid.detach().cpu().numpy() if isinstance(valid, torch.Tensor) else valid
        if not np.isin(valid, [0, 1]).all() or not np.array_equal(valid, valid[permutation]):
            raise ValueError("Camera permutation must preserve binary history validity")
    result = features.clone() if isinstance(features, torch.Tensor) else features.copy()
    indices = torch.as_tensor(permutation, device=features.device) if isinstance(
        features, torch.Tensor,
    ) else permutation
    for start, stop in ranges:
        result[:, start:stop] = features[indices, start:stop]
    return result
