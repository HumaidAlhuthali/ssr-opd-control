"""Validated configuration. Every numeric default is an EXAMPLE / PROXY, not a measured capability.

YAML files only override fields; unknown keys are rejected so typos cannot silently fall back.
"""
from __future__ import annotations

import copy
import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


OBJECTIVES = ("dagger_mse", "forward_kl", "reverse_kl")
STRATEGIES = ("uniform_replay", "recent_only", "balanced", "focus_cluster", "error_priority")


@dataclass
class RuntimeConfig:
    execution_mode: str = "serialized"
    clock: str = "virtual"                  # virtual (mock) | monotonic (live)
    action_period_ms: float = 100.0         # EXAMPLE; set from the student-only profiling run
    action_deadline_ms: float = 80.0
    inference_release_guard_ms: float = 10.0
    release_jitter_ms: float = 0.0          # conservative early-arrival bound
    release_prediction: str = "announced"   # announced (known schedule) | observed (inter-arrival min)
    default_behavior_on_miss: str = "notify_external_fallback"
    max_inference_queue: int = 2
    max_job_wait_ms: float = 3000.0         # abandon a job that cannot be admitted for this long
    max_poll_ms: float = 5.0                # live mode bounded sleep
    allow_training_without_release_bound: bool = False


@dataclass
class StudentTrainingConfig:
    component: str = "action_head"
    objective: str = "forward_kl"
    candidate_batch_sizes: list[int] = field(default_factory=lambda: [8, 16])
    candidate_requested_steps: list[int] = field(default_factory=lambda: [1, 4])
    recent_replay_ratio: float = 0.5
    recent_window: int = 256
    focus_min_replay_fraction: float = 0.25
    max_replay_size: int = 50_000
    max_trainable_sample_age_s: float | None = None
    gradient_clip_norm: float = 1.0


@dataclass
class ResourceGateConfig:
    train_gpu_ms_per_minute: float | None = 12_000.0   # None = unlimited
    train_burst_ms: float = 300.0
    max_budget_debt_ms: float = 50.0
    charge_probes_to_training_budget: bool = True
    upper_bound_quantile: float = 0.99
    runtime_safety_multiplier: float = 1.3
    min_profile_samples: int = 20
    profile_window: int = 256
    recent_max_window: int = 8
    gpu_memory_reserved_headroom_mb: float = 1024.0
    cpu_memory_headroom_mb: float = 512.0
    thermal_cutoff_c: float | None = None
    thermal_cooldown_s: float = 10.0
    on_invalid_telemetry: str = "deny"       # deny | ignore
    max_recent_deadline_miss_fraction: float = 0.02
    miss_window_size: int = 100
    min_inferences_for_miss_check: int = 20
    training_cooldown_after_miss_s: float = 5.0
    bound_violation_limit: int = 3
    bound_violation_cooldown_s: float = 2.0
    enforce_energy_budget: bool = False
    energy_mj_per_minute: float | None = None


@dataclass
class ValuePlannerConfig:
    policy: str = "value_aware"
    method: str = "hierarchical_ema"
    objective: str = "net_value"             # net_value | ratio
    planning_interval_ms: float = 1000.0     # re-plan cooldown after SKIP / nothing feasible
    max_candidates: int = 20
    candidate_strategies: list[str] = field(default_factory=lambda: ["balanced", "recent_only", "focus_cluster"])
    visitation_window: int = 1000
    visitation_alpha: float = 1.0
    longrun_halflife_obs: float = 20_000.0
    ema_rate: float = 0.2
    shrinkage_kappa: float = 8.0
    ref_work_samples: int = 16
    work_exponent: float = 0.85
    prior_uncertainty: float = 0.02
    uncertainty_floor: float = 0.002
    exploration_epsilon: float = 0.10
    skip_exploration_fraction: float = 0.1   # explore at eps*this when the greedy decision is SKIP
    exploration_enabled: bool = True
    exploration_bonus_beta: float = 0.0
    exploration_max_miss_fraction: float = 0.01
    cold_start_round_robin: bool = True
    forgetting_penalty: float = 1.0
    forgetting_confidence_z: float = 1.0   # penalize regression only beyond z * estimate sd
    time_cost_coefficient: float = 0.0001
    energy_cost_coefficient: float = 0.0
    horizon_weight: float = 1.0
    min_score_to_train: float = 0.0
    shift_tv_threshold: float = 0.3
    shift_count_decay: float = 0.5
    min_labeled_for_training: int = 16
    # baselines (fixed_frequency / idle_only / *_priority)
    baseline_strategy: str = "balanced"
    baseline_batch_size: int = 16
    baseline_requested_steps: int = 4
    fixed_every_n_obs: int = 10


@dataclass
class ProbeConfig:
    min_per_cluster: int = 16
    max_per_cluster: int = 64
    replay_probe_isolation: bool = True
    allow_stale_before_snapshot: bool = False


@dataclass
class PromotionConfig:
    enabled: bool = True
    max_allowed_old_task_normalized_loss_regression: float = 0.02
    min_promotion_gain: float = 0.0
    validate_at_safe_boundary: bool = True
    cooldown_s_after_rejection: float = 10.0


@dataclass
class TeacherConfig:
    """Fixed teacher-query policy, identical across scheduler baselines (spec Sec. 13)."""

    query_every_n_obs: int = 2
    max_queries_per_minute: float = 600.0
    invalid_label_prob: float = 0.01


@dataclass
class CostModelConfig:
    """PROXY costs for OPD on a reference device (RTX 5090). Replace via `cli profile`.

    The device multipliers are rough placeholders for relative small-batch latency, not benchmarks.
    """

    source: str = "proxy"                    # proxy | profile (resample measured durations)
    device: str = "rtx5090"
    device_scale: dict[str, float] = field(default_factory=lambda: {
        "rtx5090": 1.0, "rtx4090": 1.35, "jetson_agx_thor": 4.0, "jetson_agx_orin": 8.0})
    device_memory_mb: dict[str, float] = field(default_factory=lambda: {
        "rtx5090": 32_768, "rtx4090": 24_576, "jetson_agx_thor": 100_000, "jetson_agx_orin": 56_000})
    # student inference: full observation -> usable action chunk
    inference_p50_ms: float = 22.0
    inference_sigma: float = 0.08
    inference_tail_prob: float = 0.005
    inference_tail_mult: float = 1.5
    # one atomic optimizer step on the action head: H2D + fwd + bwd + optimizer + sync
    train_fixed_ms: float = 4.0
    train_per_sample_ms: float = 0.8
    train_sigma: float = 0.10
    train_tail_prob: float = 0.005
    train_tail_mult: float = 1.4
    feature_cache: bool = True               # frozen-encoder features cached in replay
    encoder_per_sample_ms: float = 1.5       # no-grad encoder recompute when cache is off
    # objective-dependent per-sample multipliers
    dagger_factor: float = 1.0
    forward_kl_mode: str = "samples"         # samples (K teacher action samples) | logits (full dist.)
    forward_kl_teacher_samples: int = 4
    forward_kl_per_extra_sample: float = 0.35
    forward_kl_logits_factor: float = 1.2
    reverse_kl_factor: float = 1.25
    reverse_kl_extra_student_samples: int = 0
    student_decode_ms_per_sample: float = 6.0
    # diagnostics
    probe_fixed_ms: float = 2.0
    probe_per_sample_ms: float = 0.3
    promotion_ms: float = 1.0
    # memory
    resident_model_mb: float = 6_000.0
    train_activation_mb_per_sample: float = 40.0
    # remote teacher latency (separate ledger; never local GPU time)
    teacher_rtt_ms: float = 80.0
    teacher_generate_ms: float = 1_200.0
    teacher_extra_sample_factor: float = 0.25
    teacher_score_ms: float = 250.0
    teacher_sigma: float = 0.3
    # learning-effect proxies used ONLY by the mock simulator (not measured)
    efficiency: dict[str, float] = field(default_factory=lambda: {o: 1.0 for o in OBJECTIVES})
    staleness_tau_promotions: dict[str, float] = field(default_factory=lambda: {
        "dagger_mse": 40.0, "forward_kl": 40.0, "reverse_kl": 10.0})


@dataclass
class ClusterSpec:
    name: str
    initial_loss: float
    floor_loss: float
    rate: float                 # per effective sample-update
    initial_demos: int = 64


@dataclass
class VisitationPhase:
    start_s: float
    probs: dict[str, float]


@dataclass
class LoadPhase:
    start_s: float
    period_ms: float
    deadline_ms: float


@dataclass
class ThermalConfig:
    start_s: float | None = None
    ramp_s: float = 60.0
    max_multiplier: float = 1.5
    base_temp_c: float = 55.0
    max_temp_c: float = 85.0


@dataclass
class FaultConfig:
    oom_at_train_step: int | None = None
    invalid_telemetry_from_s: float | None = None
    invalid_telemetry_to_s: float | None = None
    planner_crash_at_plan: int | None = None
    nan_score_at_plan: int | None = None


@dataclass
class MockConfig:
    duration_s: float = 900.0
    clusters: list[ClusterSpec] = field(default_factory=lambda: [
        ClusterSpec("A", 1.0, 0.20, 2.0e-4),
        ClusterSpec("B", 1.2, 0.60, 1.5e-4),
        ClusterSpec("C", 0.9, 0.10, 3.0e-4),
    ])
    transfer: dict[str, dict[str, float]] = field(default_factory=lambda: {
        "A": {"A": 1.0, "B": 0.3, "C": -0.15},
        "B": {"A": 0.2, "B": 1.0, "C": 0.0},
        "C": {"A": -0.1, "B": 0.05, "C": 1.0},
    })
    visitation_phases: list[VisitationPhase] = field(default_factory=lambda: [
        VisitationPhase(0.0, {"A": 0.7, "B": 0.2, "C": 0.1}),
        VisitationPhase(300.0, {"A": 0.2, "B": 0.2, "C": 0.6}),
        VisitationPhase(600.0, {"A": 0.55, "B": 0.35, "C": 0.1}),
    ])
    load_phases: list[LoadPhase] = field(default_factory=lambda: [LoadPhase(0.0, 100.0, 80.0)])
    release_jitter_ms: float = 2.0
    probe_size_per_cluster: int = 32
    eval_size_per_cluster: int = 64
    probe_pair_noise_sd: float = 0.002
    probe_bias_sd: float = 0.03
    eval_noise_sd: float = 0.0
    step_noise_sd: float = 0.1
    reuse_decay_exponent: float = 0.5
    staleness_floor: float = 0.2
    uncertainty_noise_sd: float = 0.15
    eval_interval_s: float = 10.0
    thermal: ThermalConfig = field(default_factory=ThermalConfig)
    faults: FaultConfig = field(default_factory=FaultConfig)


@dataclass
class LoggingConfig:
    jsonl_path: str | None = "runs/events.jsonl"
    summary_path: str | None = "runs/summary.json"
    include_candidate_scores: bool = True
    log_admissions: bool = True
    deterministic_seed: int = 42


@dataclass
class Config:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    student_training: StudentTrainingConfig = field(default_factory=StudentTrainingConfig)
    resource_gate: ResourceGateConfig = field(default_factory=ResourceGateConfig)
    value_planner: ValuePlannerConfig = field(default_factory=ValuePlannerConfig)
    probes: ProbeConfig = field(default_factory=ProbeConfig)
    promotion: PromotionConfig = field(default_factory=PromotionConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    cost_model: CostModelConfig = field(default_factory=CostModelConfig)
    mock: MockConfig = field(default_factory=MockConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    profile_path: str | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def copy(self) -> "Config":
        return copy.deepcopy(self)


# ------------------------------------------------------------------ loading
def _build(cls: type, data: Any, path: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        kwargs[name] = _coerce(hints[name], value, f"{path}.{name}")
    return cls(**kwargs)


def _coerce(tp: Any, value: Any, path: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, path)
    if origin is list and args and dataclasses.is_dataclass(args[0]):
        return [_build(args[0], v, f"{path}[{i}]") for i, v in enumerate(value)]
    return value


def _merge(base: Any, overrides: dict, path: str = "config") -> Any:
    """Apply overrides onto an existing dataclass instance (nested dataclasses merge field-wise)."""
    hints = typing.get_type_hints(type(base))
    names = {f.name for f in dataclasses.fields(base)}
    unknown = set(overrides) - names
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}")
    for name, value in overrides.items():
        current = getattr(base, name)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _merge(current, value, f"{path}.{name}")
        else:
            setattr(base, name, _coerce(hints[name], value, f"{path}.{name}"))
    return base


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    cfg = Config()
    if path is not None:
        data = yaml.safe_load(Path(path).read_text()) or {}
        _merge(cfg, data)
    if overrides:
        _merge(cfg, overrides)
    validate(cfg)
    return cfg


def apply_dotted_overrides(cfg: Config, pairs: list[str]) -> Config:
    """CLI helper: ["value_planner.policy=idle_only", "mock.duration_s=60"]."""
    for pair in pairs:
        if "=" not in pair:
            raise ConfigError(f"override must be key=value: {pair}")
        key, raw = pair.split("=", 1)
        value = yaml.safe_load(raw)
        node: dict = {}
        cur = node
        parts = key.split(".")
        for p in parts[:-1]:
            cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = value
        _merge(cfg, node)
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    errs: list[str] = []
    r, st, g, vp = cfg.runtime, cfg.student_training, cfg.resource_gate, cfg.value_planner
    if r.execution_mode != "serialized":
        errs.append("runtime.execution_mode: only 'serialized' is implemented (streams_experimental is future work)")
    if r.clock not in ("virtual", "monotonic"):
        errs.append("runtime.clock must be virtual|monotonic")
    if r.action_deadline_ms > r.action_period_ms:
        errs.append("runtime.action_deadline_ms must be <= action_period_ms")
    if r.release_prediction not in ("announced", "observed"):
        errs.append("runtime.release_prediction must be announced|observed")
    for name in ("action_period_ms", "inference_release_guard_ms", "max_job_wait_ms"):
        if getattr(r, name) < 0:
            errs.append(f"runtime.{name} must be >= 0")
    if r.max_inference_queue < 1:
        errs.append("runtime.max_inference_queue must be >= 1")
    if st.objective not in OBJECTIVES:
        errs.append(f"student_training.objective must be one of {OBJECTIVES}")
    if not 0 <= st.recent_replay_ratio <= 1 or not 0 <= st.focus_min_replay_fraction <= 1:
        errs.append("student_training ratios must be in [0,1]")
    if not st.candidate_batch_sizes or min(st.candidate_batch_sizes) < 1:
        errs.append("student_training.candidate_batch_sizes must be positive")
    if not st.candidate_requested_steps or min(st.candidate_requested_steps) < 1:
        errs.append("student_training.candidate_requested_steps must be positive")
    if g.train_gpu_ms_per_minute is not None and g.train_gpu_ms_per_minute < 0:
        errs.append("resource_gate.train_gpu_ms_per_minute must be >= 0")
    if g.train_burst_ms <= 0 or g.max_budget_debt_ms < 0:
        errs.append("resource_gate.train_burst_ms > 0 and max_budget_debt_ms >= 0 required")
    if not 0 < g.upper_bound_quantile <= 1 or g.runtime_safety_multiplier < 1:
        errs.append("resource_gate.upper_bound_quantile in (0,1], runtime_safety_multiplier >= 1")
    if g.on_invalid_telemetry not in ("deny", "ignore"):
        errs.append("resource_gate.on_invalid_telemetry must be deny|ignore")
    if not 0 <= g.max_recent_deadline_miss_fraction <= 1:
        errs.append("resource_gate.max_recent_deadline_miss_fraction in [0,1]")
    if g.enforce_energy_budget and g.energy_mj_per_minute is None:
        errs.append("resource_gate.energy_mj_per_minute required when enforce_energy_budget")
    if vp.objective not in ("net_value", "ratio"):
        errs.append("value_planner.objective must be net_value|ratio")
    if not 0 <= vp.exploration_epsilon <= 1 or not 0 < vp.ema_rate <= 1:
        errs.append("value_planner.exploration_epsilon in [0,1], ema_rate in (0,1]")
    for s in vp.candidate_strategies + [vp.baseline_strategy]:
        if s not in STRATEGIES:
            errs.append(f"unknown replay strategy {s!r}; choose from {STRATEGIES}")
    cm = cfg.cost_model
    if cm.device not in cm.device_scale:
        errs.append(f"cost_model.device {cm.device!r} missing from device_scale")
    if cm.source not in ("proxy", "profile"):
        errs.append("cost_model.source must be proxy|profile")
    if cm.source == "profile" and not cfg.profile_path:
        errs.append("cost_model.source=profile requires profile_path")
    if cm.forward_kl_mode not in ("samples", "logits"):
        errs.append("cost_model.forward_kl_mode must be samples|logits")
    m = cfg.mock
    names = [c.name for c in m.clusters]
    if len(set(names)) != len(names) or not names:
        errs.append("mock.clusters must have unique names")
    for ph in m.visitation_phases:
        if set(ph.probs) - set(names) or abs(sum(ph.probs.values()) - 1.0) > 1e-6:
            errs.append(f"mock.visitation_phases at {ph.start_s}s must sum to 1 over known clusters")
    for lp in m.load_phases:
        if lp.deadline_ms > lp.period_ms:
            errs.append(f"mock.load_phases at {lp.start_s}s: deadline_ms must be <= period_ms")
    for src, row in m.transfer.items():
        if src not in names or set(row) - set(names):
            errs.append(f"mock.transfer row {src!r} references unknown clusters")
    if m.probe_size_per_cluster < cfg.probes.min_per_cluster:
        errs.append("mock.probe_size_per_cluster < probes.min_per_cluster (unreliable probes)")
    if errs:
        raise ConfigError("invalid configuration:\n  - " + "\n  - ".join(errs))
