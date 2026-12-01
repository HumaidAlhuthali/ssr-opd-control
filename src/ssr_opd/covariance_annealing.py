"""Pure, prescribed covariance interpolation for bounded policy diagnostics.

This interpolates statistical action uncertainty. It does not schedule compute,
resources, teacher queries, simulator steps, or inference-time updates.
"""

from __future__ import annotations

import math
from numbers import Real


def annealed_action_std(start, end, fraction: float) -> list[float]:
    """Geometrically interpolate six positive axis scales at fraction in [0, 1].

    The caller explicitly determines the training-update fraction. Endpoints are
    returned exactly, and the policy setter separately enforces its noise floor.
    """
    if (
        isinstance(fraction, bool) or not isinstance(fraction, Real)
        or not math.isfinite(fraction) or not 0 <= fraction <= 1
    ):
        raise ValueError("fraction must be finite and between zero and one")
    endpoints = []
    for name, values in (("start", start), ("end", end)):
        if not isinstance(values, (list, tuple)) or len(values) != 6:
            raise ValueError(f"{name} must contain six axis scales")
        if any(
            isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or not 0 < value <= math.e
            for value in values
        ):
            raise ValueError(f"{name} scales must be finite, positive, and at most exp(1)")
        endpoints.append([float(value) for value in values])
    if fraction == 0:
        return endpoints[0]
    if fraction == 1:
        return endpoints[1]
    return [
        left if left == right else
        math.exp((1 - fraction) * math.log(left) + fraction * math.log(right))
        for left, right in zip(*endpoints, strict=True)
    ]
