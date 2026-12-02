"""Calibrated "is this training step worth it?" model.

Predicts the held-out gain of one atomic training job from cheap pre-step features of the job
(e.g. the batch's current teacher-student KL gap, its KL x LEPIG mass, a constant), with a handful
of coefficients shared by *every* job and fitted online by recursive least squares with
forgetting. Pooling across all jobs is what makes the signal usable: one paired probe delta is
mostly noise, but a few shared coefficients fitted on hundreds of them are not.

Decision rule (see `should_train`): train iff  mean - z * sd > price * cost_ms.
  price = 0  when GPU slack is otherwise wasted (only skip steps predicted to *hurt*),
  price > 0  when compute is budgeted (set by a dual price, see budgets.HorizonBudget).
"""
from __future__ import annotations

import math

import numpy as np


class GainCalibrator:
    def __init__(self, n_features: int, ridge: float = 1.0, forget: float = 0.995,
                 prior_mean: np.ndarray | None = None) -> None:
        self.n = n_features
        self.theta = np.zeros(n_features) if prior_mean is None else np.asarray(prior_mean, float).copy()
        self.P = np.eye(n_features) / ridge
        self.forget = forget
        self.resid_var = None
        self.n_updates = 0

    def predict(self, f: np.ndarray) -> tuple[float, float]:
        f = np.asarray(f, float)
        mean = float(f @ self.theta)
        rv = self.resid_var if self.resid_var is not None else (abs(mean) + 1e-9) ** 2
        sd = math.sqrt(max(rv * (1.0 + float(f @ self.P @ f)), 0.0))
        return mean, sd

    def update(self, f: np.ndarray, y: float) -> None:
        if not math.isfinite(y):
            return
        f = np.asarray(f, float)
        Pf = self.P @ f
        denom = self.forget + float(f @ Pf)
        k = Pf / denom
        err = y - float(f @ self.theta)
        self.theta = self.theta + k * err
        self.P = (self.P - np.outer(k, Pf)) / self.forget
        self.P = 0.5 * (self.P + self.P.T)
        e2 = err * err
        self.resid_var = e2 if self.resid_var is None else 0.97 * self.resid_var + 0.03 * e2
        self.n_updates += 1


def should_train(mean: float, sd: float, cost_ms: float, price: float, z: float = 0.0) -> bool:
    return (mean - z * sd) > price * cost_ms
