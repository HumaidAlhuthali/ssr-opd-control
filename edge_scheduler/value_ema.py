"""Hierarchical EMA learning-value estimator (spec 6.2).

Three levels, each shrunk toward the next coarser one:
  L2 full key   (strategy, source_cluster, batch, steps, component, objective)  -- absolute delta
  L1 reduced    (strategy, source_cluster, component, objective)                -- per unit of work
  L0 global     per probe cluster                                               -- per unit of work
Work units w(j) = (batch*steps/ref_work)^work_exponent give a diminishing-returns prior for
unseen (batch, steps) combinations; observed full-key data overrides it as counts grow.

Targets are measured, signed, normalized probe-loss changes delta_c (positive = improvement).
Negative values are kept as-is (no positive clipping). The forgetting term is F_hat = sum_c rho(c) *
max(0, -mu_hat_c - z*sd_c): only regression that is credible under the estimate's own uncertainty
counts; E[max(0, -delta)] or max(0, -mu_hat) of noisy estimates are biased upward by probe noise. Observed per-job forgetting vectors are still logged. Uncertainty is a heuristic
(residual dispersion / sqrt(n+1) + floor), NOT a calibrated posterior.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import ValuePlannerConfig
from .types import CandidateTrainingJob


@dataclass
class EmaStat:
    n: float = 0.0
    mean: float = 0.0
    var: float = 0.0

    def update(self, x: float, eta: float, prior_var: float) -> None:
        if not math.isfinite(x):
            raise ValueError(f"non-finite observation {x!r}")
        if self.n == 0:
            self.mean, self.var = x, prior_var
        else:
            d = x - self.mean
            self.mean += eta * d
            self.var = (1.0 - eta) * (self.var + eta * d * d)
        self.n += 1


def _shrink(stat: EmaStat | None, prior_mean: float, prior_var: float, kappa: float) -> tuple[float, float]:
    """Return (mean, variance-of-estimate) shrunk toward a prior."""
    if stat is None or stat.n <= 0:
        return prior_mean, prior_var
    a = stat.n / (stat.n + kappa)
    return a * stat.mean + (1 - a) * prior_mean, a * a * stat.var / (stat.n + 1) + (1 - a) ** 2 * prior_var


@dataclass
class ValuePrediction:
    gain_by_cluster: dict[str, float]
    forget_by_cluster: dict[str, float]
    unc_by_cluster: dict[str, float]
    G: float
    F: float
    uncertainty: float
    n_full: float
    n_reduced: float

    def as_dict(self) -> dict:
        r = lambda d: {k: round(v, 6) for k, v in d.items()}
        return {"G": round(self.G, 6), "F": round(self.F, 6), "uncertainty": round(self.uncertainty, 6),
                "n_full": self.n_full, "n_reduced": self.n_reduced,
                "gain_by_cluster": r(self.gain_by_cluster), "forget_by_cluster": r(self.forget_by_cluster)}


@dataclass
class _Level:
    gain: dict[str, EmaStat] = field(default_factory=dict)


class HierarchicalEMAEstimator:
    def __init__(self, clusters: list[str], cfg: ValuePlannerConfig) -> None:
        self.clusters = list(clusters)
        self.cfg = cfg
        self._full: dict[tuple, _Level] = {}
        self._reduced: dict[tuple, _Level] = {}
        self._global = _Level({c: EmaStat() for c in clusters})
        self.n_updates = 0
        self.prediction_log: list[tuple[float, float]] = []  # (predicted G, realized G)

    def work(self, job: CandidateTrainingJob) -> float:
        return (job.batch_size * job.requested_steps / self.cfg.ref_work_samples) ** self.cfg.work_exponent

    def n_obs(self, job: CandidateTrainingJob) -> tuple[float, float]:
        full = self._full.get(job.key())
        red = self._reduced.get(job.reduced_key())
        nf = max((s.n for s in full.gain.values()), default=0.0) if full else 0.0
        nr = max((s.n for s in red.gain.values()), default=0.0) if red else 0.0
        return nf, nr

    def is_cold(self) -> bool:
        return self.n_updates == 0

    def predict(self, job: CandidateTrainingJob, p: dict[str, float], rho: dict[str, float]) -> ValuePrediction:
        cfg, w = self.cfg, self.work(job)
        prior_var = cfg.prior_uncertainty ** 2
        full = self._full.get(job.key())
        red = self._reduced.get(job.reduced_key())
        gains, forgets, uncs = {}, {}, {}
        for c in self.clusters:
            g0 = self._global.gain[c]
            m0, v0 = (g0.mean, g0.var / (g0.n + 1)) if g0.n else (0.0, prior_var)
            m1, v1 = _shrink(red.gain.get(c) if red else None, m0, v0, cfg.shrinkage_kappa)
            m2, v2 = _shrink(full.gain.get(c) if full else None, m1 * w, v1 * w * w, cfg.shrinkage_kappa)
            # Forgetting uses the de-noised mean: E[max(0,-delta)] estimated from noisy probes is
            # biased upward by symmetric probe noise alone, which would penalize every job.
            sd = math.sqrt(max(v2, 0.0))
            gains[c] = m2
            forgets[c] = max(0.0, -m2 - cfg.forgetting_confidence_z * sd)  # only credible regression
            uncs[c] = sd + cfg.uncertainty_floor
        G = sum(p.get(c, 0.0) * gains[c] for c in self.clusters)
        F = sum(rho.get(c, 0.0) * forgets[c] for c in self.clusters)
        U = math.sqrt(sum((p.get(c, 0.0) * uncs[c]) ** 2 for c in self.clusters)) + cfg.uncertainty_floor
        nf, nr = self.n_obs(job)
        return ValuePrediction(gains, forgets, uncs, G, F, U, nf, nr)

    def update(self, job: CandidateTrainingJob, deltas: dict[str, float]) -> None:
        """deltas: normalized signed probe improvement per reliable probe cluster."""
        if not deltas:
            return
        cfg, w = self.cfg, self.work(job)
        eta, pv = cfg.ema_rate, cfg.prior_uncertainty ** 2
        full = self._full.setdefault(job.key(), _Level())
        red = self._reduced.setdefault(job.reduced_key(), _Level())
        for c, d in deltas.items():
            if c not in self._global.gain:
                continue
            full.gain.setdefault(c, EmaStat()).update(d, eta, pv)
            red.gain.setdefault(c, EmaStat()).update(d / w, eta, pv)
            self._global.gain[c].update(d / w, eta, pv)
        self.n_updates += 1

    def record_prediction(self, predicted_G: float, realized_G: float) -> None:
        self.prediction_log.append((predicted_G, realized_G))

    def decay_counts(self, factor: float) -> None:
        """Shrink evidence after a large distribution shift so new outcomes dominate (spec 6.4)."""
        levels = list(self._full.values()) + list(self._reduced.values()) + [self._global]
        for lv in levels:
            for s in lv.gain.values():
                s.n *= factor
