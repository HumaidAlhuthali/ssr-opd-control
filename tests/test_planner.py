"""Spec 4.3 toy decision: never choose the highest-scoring infeasible candidate; SKIP semantics."""
import random

import pytest

from edge_scheduler.config import ValuePlannerConfig
from edge_scheduler.experiences import ExperienceIndex
from edge_scheduler.planner import FixedFrequencyPolicy, PlanningContext, ValueAwarePolicy
from edge_scheduler.types import CandidateTrainingJob, PlannerError, SampleMeta
from edge_scheduler.value_ema import ValuePrediction

A = CandidateTrainingJob("cand-0", "A", "focus_cluster", 16, 1)
B = CandidateTrainingJob("cand-1", "B", "focus_cluster", 8, 1)
UB = {16: 50.0, 8: 20.0}
MED = {16: 100.0, 8: 50.0}     # with lambda_time=1e-4: cost penalty 0.01 (A) and 0.005 (B)


class FakeEstimator:
    def __init__(self, gains):
        self.gains = gains

    def predict(self, job, p, rho):
        return ValuePrediction({}, {}, {}, self.gains[job.source_cluster], 0.0, 0.0, 1, 1)

    def n_obs(self, job):
        return (1, 1)


class FakeGenerator:
    def generate(self, index, version, strategies=None):
        return [A, B]


def index():
    idx = ExperienceIndex(["A", "B"])
    for i in range(80):
        c = "A" if i % 2 else "B"
        idx.add_sample(SampleMeta(f"s{i}", c, c, 0, 0, True, i, "train", "valid"))
    return idx


def ctx(slack_ms, obs_count=0):
    return PlanningContext(
        now_ns=0, shadow_version=0, index=index(), visitation={"A": 0.5, "B": 0.5},
        longrun={"A": 0.5, "B": 0.5}, slack_ms=slack_ms, step_ub_ms=lambda j: UB[j.batch_size],
        step_median_ms=lambda j: MED[j.batch_size], timing_fits=lambda ub, s: s is not None and ub < s,
        memory_ok=lambda j: True, probe_cost_ms=0.0, budget_capacity_ms=1e9, obs_count=obs_count,
        deadline_pressure=False, probe_losses_norm=None, rng=random.Random(0),
        new_job_id=lambda: "j1")


def policy(gains, **cfg):
    c = ValuePlannerConfig(time_cost_coefficient=1e-4, exploration_enabled=False,
                           cold_start_round_robin=False, **cfg)
    return ValueAwarePolicy(c, FakeEstimator(gains), FakeGenerator())


def test_highest_net_value_chosen_when_feasible():
    d = policy({"A": 0.04, "B": 0.02}).propose(ctx(slack_ms=100))
    assert d.job.source_cluster == "A" and d.reason == "best_value"
    assert d.chosen.score_net == pytest.approx(0.03)
    other = [s for s in d.scores if s.job.source_cluster == "B"][0]
    assert other.score_net == pytest.approx(0.015)


def test_infeasible_best_is_vetoed_and_feasible_b_chosen():
    d = policy({"A": 0.04, "B": 0.02}).propose(ctx(slack_ms=30))
    assert d.job.source_cluster == "B"
    a = [s for s in d.scores if s.job.source_cluster == "A"][0]
    assert not a.feasible and a.infeasible_reason == "insufficient_slack"


def test_skip_when_nothing_beats_skip():
    d = policy({"A": 0.005, "B": 0.001}).propose(ctx(slack_ms=100))
    assert d.job is None and d.reason == "skip_low_value"


def test_no_feasible_candidate():
    d = policy({"A": 0.04, "B": 0.02}).propose(ctx(slack_ms=5))
    assert d.job is None and d.reason == "no_feasible_candidate"


def test_ratio_objective_is_logged_separately():
    d = policy({"A": 0.04, "B": 0.03}, objective="ratio").propose(ctx(slack_ms=100))
    assert d.job.source_cluster == "B"   # 0.03/50 > 0.04/100 under the ratio objective
    assert all(s.score_ratio is not None and s.score_net is not None for s in d.scores)


def test_nan_score_raises_planner_error():
    p = policy({"A": float("nan"), "B": 0.02})
    with pytest.raises(PlannerError):
        p.propose(ctx(slack_ms=100))


def test_fixed_frequency_collapses_missed_triggers():
    cfg = ValuePlannerConfig(fixed_every_n_obs=10, baseline_batch_size=8, baseline_requested_steps=1)
    p = FixedFrequencyPolicy(cfg, "action_head", "forward_kl")
    assert p.propose(ctx(100, obs_count=5)).reason == "waiting_for_trigger"
    assert p.propose(ctx(100, obs_count=35)).job is not None   # 3 triggers due, 1 served
    assert p.skipped_triggers == 2
    assert p.propose(ctx(100, obs_count=36)).reason == "waiting_for_trigger"
    assert p.propose(ctx(5, obs_count=40)).reason.startswith("deferred:")
