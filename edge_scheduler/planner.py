"""Training policies behind one interface (spec Sec. 4, 13). No CUDA here.

Every policy, including baselines, only *proposes*; the ResourceGate still admits each atomic step.

Net-value score (primary by default):
    score(j) = H*G_hat - lambda_F*F_hat - lambda_time*C_ms_hat - lambda_E*E_hat + beta*U_hat
Ratio score (ablation):  G_hat / (C_ms_hat + eps). Both are logged; `objective` picks the primary.
SKIP has score 0; a candidate is chosen only if feasible and its primary score > min_score_to_train.
"""
from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass, field
from typing import Callable

from .candidates import CandidateGenerator
from .config import ValuePlannerConfig
from .experiences import ExperienceIndex
from .types import CandidateTrainingJob, PlannerError
from .value_ema import HierarchicalEMAEstimator, ValuePrediction


@dataclass
class PlanningContext:
    now_ns: int
    shadow_version: int
    index: ExperienceIndex
    visitation: dict[str, float]
    longrun: dict[str, float]
    slack_ms: float | None
    step_ub_ms: Callable[[CandidateTrainingJob], float | None]
    step_median_ms: Callable[[CandidateTrainingJob], float | None]
    timing_fits: Callable[[float, float | None], bool]
    memory_ok: Callable[[CandidateTrainingJob], bool]
    probe_cost_ms: float
    budget_capacity_ms: float
    obs_count: int
    deadline_pressure: bool
    probe_losses_norm: dict[str, float] | None
    rng: random.Random
    new_job_id: Callable[[], str]
    oracle: Callable[[CandidateTrainingJob], dict[str, float]] | None = None


@dataclass
class CandidateScore:
    job: CandidateTrainingJob
    feasible: bool
    infeasible_reason: str | None
    step_ub_ms: float | None
    cost_ms: float | None
    prediction: ValuePrediction | None = None
    score_net: float | None = None
    score_ratio: float | None = None

    def as_dict(self) -> dict:
        j = self.job
        d = {"strategy": j.replay_strategy, "cluster": j.source_cluster, "batch": j.batch_size,
             "steps": j.requested_steps, "feasible": self.feasible, "why_not": self.infeasible_reason,
             "step_ub_ms": None if self.step_ub_ms is None else round(self.step_ub_ms, 3),
             "cost_ms": None if self.cost_ms is None else round(self.cost_ms, 3),
             "score_net": None if self.score_net is None else round(self.score_net, 6),
             "score_ratio": None if self.score_ratio is None else round(self.score_ratio, 8)}
        if self.prediction is not None:
            d["pred"] = self.prediction.as_dict()
        return d


@dataclass
class PlanDecision:
    job: CandidateTrainingJob | None
    reason: str
    policy: str
    scores: list[CandidateScore] = field(default_factory=list)
    explored: bool = False
    chosen: CandidateScore | None = None


def check_feasible(job: CandidateTrainingJob, ctx: PlanningContext) -> tuple[str | None, float | None]:
    ub = ctx.step_ub_ms(job)
    if ub is None:
        return "unprofiled", None
    if ub > ctx.budget_capacity_ms:
        return "exceeds_budget_capacity", ub
    if not ctx.timing_fits(ub, ctx.slack_ms):
        return "insufficient_slack", ub
    if not ctx.memory_ok(job):
        return "memory", ub
    cl = None if job.source_cluster == "all" else job.source_cluster
    if not ctx.index.can_sample(job.replay_strategy, job.batch_size, cl):
        return "insufficient_data", ub
    return None, ub


def expected_cost_ms(job: CandidateTrainingJob, ctx: PlanningContext) -> float | None:
    med = ctx.step_median_ms(job)
    return None if med is None else job.requested_steps * med + ctx.probe_cost_ms


def _finalize(job: CandidateTrainingJob, ctx: PlanningContext) -> CandidateTrainingJob:
    return dataclasses.replace(job, job_id=ctx.new_job_id(), planned_policy_version=ctx.shadow_version)


class TrainingPolicy:
    name = "base"

    def propose(self, ctx: PlanningContext) -> PlanDecision:  # pragma: no cover - interface
        raise NotImplementedError


class OfflineOnlyPolicy(TrainingPolicy):
    name = "offline_only"

    def propose(self, ctx: PlanningContext) -> PlanDecision:
        return PlanDecision(None, "offline_only", self.name)


class FixedJobPolicy(TrainingPolicy):
    """Shared logic: build one fixed job; propose it only if feasible."""

    def __init__(self, name: str, cfg: ValuePlannerConfig, component: str, objective: str,
                 strategy: str | None = None) -> None:
        self.name = name
        self.cfg = cfg
        self.component = component
        self.objective = objective
        self.strategy = strategy or cfg.baseline_strategy

    def _job(self, ctx: PlanningContext, strategy: str, cluster: str = "all") -> CandidateTrainingJob:
        return CandidateTrainingJob("cand", cluster, strategy, self.cfg.baseline_batch_size,
                                    self.cfg.baseline_requested_steps, self.component, ctx.shadow_version,
                                    self.objective)

    def _try(self, ctx: PlanningContext, job: CandidateTrainingJob, reason: str) -> PlanDecision:
        why, ub = check_feasible(job, ctx)
        sc = CandidateScore(job, why is None, why, ub, expected_cost_ms(job, ctx))
        if why is not None:
            return PlanDecision(None, f"infeasible:{why}", self.name, [sc])
        sc.job = _finalize(job, ctx)
        return PlanDecision(sc.job, reason, self.name, [sc], chosen=sc)

    def propose(self, ctx: PlanningContext) -> PlanDecision:
        return self._try(ctx, self._job(ctx, self.strategy), "idle_slot")


class IdleOnlyPolicy(FixedJobPolicy):
    def __init__(self, cfg, component, objective):
        super().__init__("idle_only", cfg, component, objective)


class FixedFrequencyPolicy(FixedJobPolicy):
    """One fixed job every N observations. Triggers that pass while the device is busy are counted
    as skipped (not queued), so a backlog can never build up."""

    def __init__(self, cfg, component, objective, strategy: str | None = None, name: str = "fixed_frequency"):
        super().__init__(name, cfg, component, objective, strategy)
        self.every = cfg.fixed_every_n_obs
        self.served = 0
        self.skipped_triggers = 0

    def propose(self, ctx: PlanningContext) -> PlanDecision:
        due = ctx.obs_count // self.every
        if due <= self.served:
            return PlanDecision(None, "waiting_for_trigger", self.name)
        d = self._try(ctx, self._job(ctx, self.strategy), "fixed_trigger")
        if d.job is not None:
            self.skipped_triggers += due - self.served - 1
            self.served = due
        else:
            d.reason = "deferred:" + d.reason
        return d


class UncertaintyPriorityPolicy(FixedJobPolicy):
    """Focus the replay group with the highest mean student predictive uncertainty (recent labels)."""

    def __init__(self, cfg, component, objective):
        super().__init__("uncertainty_priority", cfg, component, objective)

    def propose(self, ctx: PlanningContext) -> PlanDecision:
        stats = ctx.index.cluster_stats()
        scored = [(s["mean_uncertainty"], c) for c, s in stats.items()
                  if s["mean_uncertainty"] is not None and s["n_labeled"] > 0]
        if not scored:
            return self._try(ctx, self._job(ctx, "balanced"), "fallback_balanced")
        _, c = max(scored)
        return self._try(ctx, self._job(ctx, "focus_cluster", c), f"max_uncertainty:{c}")


class ErrorPriorityPolicy(FixedJobPolicy):
    """Focus the cluster with the largest latest normalized diagnostic (probe) imitation loss."""

    def __init__(self, cfg, component, objective):
        super().__init__("error_priority", cfg, component, objective)

    def propose(self, ctx: PlanningContext) -> PlanDecision:
        if not ctx.probe_losses_norm:
            return self._try(ctx, self._job(ctx, "balanced"), "fallback_balanced")
        ranked = sorted(ctx.probe_losses_norm.items(), key=lambda kv: (-kv[1], kv[0]))
        for c, _ in ranked:
            if ctx.index.n_labeled(c) > 0:
                return self._try(ctx, self._job(ctx, "focus_cluster", c), f"max_error:{c}")
        return self._try(ctx, self._job(ctx, "balanced"), "fallback_balanced")


class ValueAwarePolicy(TrainingPolicy):
    """Learning-value-aware planner. `timing='fixed'` + trigger gives the fixed-timing ablation;
    `allowed_strategies=['uniform_replay']` gives the uniform-data ablation."""

    def __init__(self, cfg: ValuePlannerConfig, estimator: HierarchicalEMAEstimator,
                 generator: CandidateGenerator, *, name: str = "value_aware", timing: str = "adaptive",
                 allowed_strategies: list[str] | None = None, use_oracle: bool = False) -> None:
        self.cfg = cfg
        self.estimator = estimator
        self.generator = generator
        self.name = name
        self.timing = timing
        self.allowed = allowed_strategies
        self.use_oracle = use_oracle
        self.served = 0
        self.n_plans = 0
        self.fault_crash_at: int | None = None   # fault injection (tests)
        self.fault_nan_at: int | None = None

    def _score(self, sc: CandidateScore, ctx: PlanningContext) -> None:
        cfg = self.cfg
        if self.use_oracle:
            if ctx.oracle is None:
                raise PlannerError("oracle_value policy requires a simulator oracle")
            g = ctx.oracle(sc.job)
            pred = ValuePrediction(g, {c: max(0.0, -v) for c, v in g.items()}, {c: 0.0 for c in g},
                                   sum(ctx.visitation.get(c, 0) * v for c, v in g.items()),
                                   sum(ctx.longrun.get(c, 0) * max(0.0, -v) for c, v in g.items()), 0.0, 0, 0)
        else:
            pred = self.estimator.predict(sc.job, ctx.visitation, ctx.longrun)
        sc.prediction = pred
        cost = sc.cost_ms if sc.cost_ms is not None else math.inf
        sc.score_net = (cfg.horizon_weight * pred.G - cfg.forgetting_penalty * pred.F
                        - cfg.time_cost_coefficient * cost - cfg.energy_cost_coefficient * 0.0
                        + cfg.exploration_bonus_beta * pred.uncertainty)
        sc.score_ratio = pred.G / (cost + 1e-9)

    def _primary(self, sc: CandidateScore) -> float:
        return sc.score_net if self.cfg.objective == "net_value" else sc.score_ratio

    def propose(self, ctx: PlanningContext) -> PlanDecision:
        self.n_plans += 1
        if self.fault_crash_at is not None and self.n_plans == self.fault_crash_at:
            raise PlannerError("injected planner crash")
        if self.timing == "fixed":
            due = ctx.obs_count // self.cfg.fixed_every_n_obs
            if due <= self.served:
                return PlanDecision(None, "waiting_for_trigger", self.name)

        scores: list[CandidateScore] = []
        for job in self.generator.generate(ctx.index, ctx.shadow_version, self.allowed):
            why, ub = check_feasible(job, ctx)
            sc = CandidateScore(job, why is None, why, ub, expected_cost_ms(job, ctx))
            if sc.feasible:
                self._score(sc, ctx)
                if self.fault_nan_at is not None and self.n_plans == self.fault_nan_at:
                    sc.score_net = float("nan")
                if not (math.isfinite(sc.score_net) and math.isfinite(sc.score_ratio)):
                    raise PlannerError(f"non-finite score for {sc.job.key()}")
            scores.append(sc)

        feasible = [s for s in scores if s.feasible]
        if not feasible:
            return PlanDecision(None, "no_feasible_candidate", self.name, scores)

        chosen, reason, explored = None, "", False
        if self.cfg.cold_start_round_robin and not self.use_oracle:
            untried = [s for s in feasible if self.estimator.n_obs(s.job)[1] == 0]
            if untried:
                untried.sort(key=lambda s: (s.job.replay_strategy, s.job.source_cluster,
                                            s.job.batch_size, s.job.requested_steps))
                chosen, reason, explored = untried[0], "cold_start_explore", True
        if chosen is None:
            best = max(feasible, key=lambda s: (self._primary(s), -s.job.batch_size * s.job.requested_steps))
            skip = self.timing == "adaptive" and self._primary(best) <= self.cfg.min_score_to_train
            # Epsilon-greedy mostly *redistributes* compute: with prob eps a chosen job is replaced by a
            # random feasible one. When the greedy choice is SKIP, explore only with eps*skip_fraction
            # so pessimistic estimates can recover without exploration adding much compute.
            eps = self.cfg.exploration_epsilon * (self.cfg.skip_exploration_fraction if skip else 1.0)
            if (self.cfg.exploration_enabled and not self.use_oracle and not ctx.deadline_pressure
                    and ctx.rng.random() < eps):
                chosen, reason, explored = ctx.rng.choice(feasible), "epsilon_explore", True
            elif skip:
                return PlanDecision(None, "skip_low_value", self.name, scores, chosen=best)
            else:
                chosen, reason = best, "best_value"

        chosen.job = _finalize(chosen.job, ctx)
        if self.timing == "fixed":
            self.served = ctx.obs_count // self.cfg.fixed_every_n_obs
        return PlanDecision(chosen.job, reason, self.name, scores, explored, chosen)


POLICY_NAMES = ("offline_only", "fixed_frequency", "idle_only", "uncertainty_priority", "error_priority",
                "value_aware", "oracle_value", "fixed_uniform", "fixed_value", "adaptive_uniform",
                "adaptive_value")
MAIN_COMPARISON = ("offline_only", "fixed_frequency", "idle_only", "uncertainty_priority",
                   "error_priority", "value_aware")
ABLATIONS = ("fixed_uniform", "fixed_value", "adaptive_uniform", "adaptive_value")


def make_policy(name: str, cfg: ValuePlannerConfig, estimator: HierarchicalEMAEstimator,
                generator: CandidateGenerator, component: str, objective: str) -> TrainingPolicy:
    if name == "offline_only":
        return OfflineOnlyPolicy()
    if name == "fixed_frequency":
        return FixedFrequencyPolicy(cfg, component, objective)
    if name == "fixed_uniform":
        return FixedFrequencyPolicy(cfg, component, objective, strategy="uniform_replay", name=name)
    if name == "idle_only":
        return IdleOnlyPolicy(cfg, component, objective)
    if name == "uncertainty_priority":
        return UncertaintyPriorityPolicy(cfg, component, objective)
    if name == "error_priority":
        return ErrorPriorityPolicy(cfg, component, objective)
    if name in ("value_aware", "adaptive_value"):
        return ValueAwarePolicy(cfg, estimator, generator, name=name)
    if name == "fixed_value":
        return ValueAwarePolicy(cfg, estimator, generator, name=name, timing="fixed")
    if name == "adaptive_uniform":
        return ValueAwarePolicy(cfg, estimator, generator, name=name, allowed_strategies=["uniform_replay"])
    if name == "oracle_value":
        return ValueAwarePolicy(cfg, estimator, generator, name=name, use_oracle=True)
    raise ValueError(f"unknown policy {name!r}; choose from {POLICY_NAMES}")
