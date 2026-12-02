"""Spec tests 7 (value sign), 8 (forgetting), 9 (cold start)."""
import math

from edge_scheduler.config import ValuePlannerConfig
from edge_scheduler.types import CandidateTrainingJob
from edge_scheduler.value_ema import HierarchicalEMAEstimator

CL = ["A", "B", "C"]
P = {"A": 0.5, "B": 0.3, "C": 0.2}


def job(strategy="focus_cluster", cluster="A", b=16, k=4):
    return CandidateTrainingJob("j", cluster, strategy, b, k)


def test_cold_start_is_finite_and_uncertain():
    est = HierarchicalEMAEstimator(CL, ValuePlannerConfig())
    pred = est.predict(job(), P, P)
    assert est.is_cold()
    assert all(math.isfinite(v) for v in (pred.G, pred.F, pred.uncertainty))
    assert pred.G == 0.0 and pred.uncertainty >= ValuePlannerConfig().prior_uncertainty * min(P.values())
    est.update(job(), {})                       # empty probe vector: no-op
    est.update(job(), {"Z": 0.5, "A": 0.01})    # unknown cluster ignored
    assert math.isfinite(est.predict(job(cluster="Z"), P, P).G)


def test_negative_outcomes_lower_value_no_positive_clipping():
    est = HierarchicalEMAEstimator(CL, ValuePlannerConfig(shrinkage_kappa=1.0))
    bad, good = job(cluster="B"), job(cluster="A")
    est.update(bad, {"A": 0.01, "B": 0.02, "C": 0.0})
    first = est.predict(bad, P, P).G
    for _ in range(15):
        est.update(bad, {"A": -0.01, "B": -0.02, "C": -0.01})
        est.update(good, {"A": 0.02, "B": 0.0, "C": 0.0})
    assert est.predict(bad, P, P).G < 0 < first
    assert est.predict(good, P, P).G > est.predict(bad, P, P).G


def test_forgetting_penalized():
    est = HierarchicalEMAEstimator(CL, ValuePlannerConfig(shrinkage_kappa=1.0))
    harmful, clean = job(cluster="A"), job(strategy="balanced", cluster="all")
    for _ in range(20):
        est.update(harmful, {"A": 0.04, "B": 0.0, "C": -0.03})   # helps A, damages old task C
        est.update(clean, {"A": 0.016, "B": 0.0, "C": 0.0})
    rho = {"A": 0.2, "B": 0.2, "C": 0.6}   # C historically important
    ph, pc = est.predict(harmful, P, rho), est.predict(clean, P, rho)
    assert ph.F > 0.01 and pc.F == 0.0
    lam = 1.0
    assert (ph.G - lam * ph.F) < (pc.G - lam * pc.F)


def test_noise_alone_does_not_create_forgetting_penalty():
    est = HierarchicalEMAEstimator(CL, ValuePlannerConfig(shrinkage_kappa=1.0))
    j = job()
    noise = [0.002, -0.002, 0.001, -0.001, 0.0015, -0.0015] * 3
    for e in noise:
        est.update(j, {"A": 0.01, "B": e, "C": -e})
    assert est.predict(j, P, P).F < 1e-4


def test_shrinkage_pulls_sparse_full_key_toward_reduced_estimate():
    cfg = ValuePlannerConfig(shrinkage_kappa=8.0)
    est = HierarchicalEMAEstimator(CL, cfg)
    for _ in range(30):
        est.update(job(b=16, k=4), {"A": 0.04, "B": 0.0, "C": 0.0})
    est.update(job(b=8, k=1), {"A": -0.05, "B": 0.0, "C": 0.0})   # one outlier on a sparse key
    assert est.predict(job(b=8, k=1), P, P).gain_by_cluster["A"] > -0.01


def test_distribution_shift_decay_reduces_evidence():
    est = HierarchicalEMAEstimator(CL, ValuePlannerConfig())
    for _ in range(10):
        est.update(job(), {"A": 0.01, "B": 0.0, "C": 0.0})
    n_before = est.n_obs(job())[0]
    est.decay_counts(0.5)
    assert est.n_obs(job())[0] == n_before * 0.5
