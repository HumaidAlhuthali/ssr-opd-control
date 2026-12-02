"""Deterministic CPU mock of the whole edge loop (spec Sec. 16). ENGINEERING TEST ONLY.

Neural training is replaced by known per-cluster learning curves
    loss_c(n_c) = floor_c + (initial_c - floor_c) * exp(-rate_c * n_c)
where n_c is accumulated *effective* sample-updates. A training step on batch composition w adds
    n_dst += sum_src w_src * T[src][dst]          (T: +/- cross-cluster transfer)
and each sample's contribution is discounted by reuse ((1+uses)^-gamma) and by staleness
(exp(-promotions_since_collection / tau_objective)), so fresh on-policy labels matter more and
replaying the same example has diminishing value. Durations come from the OPD cost model.

Nothing here is evidence about robot task success. The planner never sees ground truth; only the
`oracle_value` analysis baseline and `eval_snapshot` (analysis_only) do.
"""
from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from .budgets import TeacherLedger
from .candidates import CandidateGenerator
from .clock import VirtualClock, ms_to_ns
from .config import Config, MockConfig
from .experiences import ExperienceIndex, VisitationEstimator
from .metrics import EventLogger
from .opd_cost import OPDCostModel, build_cost_model
from .config import ValuePlannerConfig
from .planner import make_policy
from .probes import ProbeManager
from .runner import INFERENCE_KEY, SchedulerRuntime
from .telemetry import MockTelemetry
from .types import (BatchSelection, CandidateTrainingJob, InferenceRequest, InferenceResult, OpKind,
                    ProfileKey, SampleMeta, TrainingFailure, TrainStepResult)
from .value_ema import HierarchicalEMAEstimator
from .versions import PolicyVersionManager


def _rng(seed: int, stream: int) -> random.Random:
    return random.Random(seed * 1_000_003 + stream)


# ===================================================================== ground-truth learning
class MockLearningSim:
    def __init__(self, mcfg: MockConfig, rng: random.Random) -> None:
        self.cfg = mcfg
        self.spec = {c.name: c for c in mcfg.clusters}
        self.clusters = list(self.spec)
        self.transfer = mcfg.transfer
        self.shadow = {c: 0.0 for c in self.clusters}
        self.active = {c: 0.0 for c in self.clusters}
        self.promotions = 0
        self.rng = rng
        self.probe_bias = {c: rng.gauss(0.0, mcfg.probe_bias_sd) for c in self.clusters}

    def loss(self, c: str, which: str = "shadow", state: dict | None = None) -> float:
        s = self.spec[c]
        n = (state if state is not None else (self.shadow if which == "shadow" else self.active))[c]
        return s.floor_loss + (s.initial_loss - s.floor_loss) * math.exp(-s.rate * n)

    def _apply(self, state: dict[str, float], weights: dict[str, float], noise: float) -> None:
        for dst in self.clusters:
            d = sum(w * self.transfer.get(src, {}).get(dst, 0.0) for src, w in weights.items())
            state[dst] = max(0.0, state[dst] + d * noise)

    def apply_step(self, weights: dict[str, float]) -> None:
        noise = max(0.0, 1.0 + self.rng.gauss(0.0, self.cfg.step_noise_sd))
        self._apply(self.shadow, weights, noise)

    def probe(self, c: str) -> float:
        return self.loss(c) * (1.0 + self.probe_bias[c]) + self.rng.gauss(0.0, self.cfg.probe_pair_noise_sd)

    def promote(self) -> None:
        self.active = dict(self.shadow)
        self.promotions += 1

    def rollback(self) -> None:
        self.shadow = dict(self.active)

    def expected_delta(self, weights: dict[str, float], steps: int) -> dict[str, float]:
        """Noise-free normalized improvement of `steps` identical steps (oracle analysis only)."""
        state = dict(self.shadow)
        before = {c: self.loss(c, state=state) for c in self.clusters}
        for _ in range(steps):
            self._apply(state, weights, 1.0)
        return {c: (before[c] - self.loss(c, state=state)) / self.spec[c].initial_loss for c in self.clusters}


# ===================================================================== GPU executor (virtual time)
class MockGpuExecutor:
    def __init__(self, cfg: Config, cost: OPDCostModel, sim: MockLearningSim, clock: VirtualClock,
                 seed: int) -> None:
        self.cfg = cfg
        self.cost = cost
        self.sim = sim
        self.clock = clock
        self.rng_inf = _rng(seed, 8)
        self.rng_train = _rng(seed, 9)
        self.rng_profile = _rng(seed, 10)
        self.rng_probe = _rng(seed, 11)
        self.probe_size = {c.name: cfg.mock.probe_size_per_cluster for c in cfg.mock.clusters}
        self.n_train_calls = 0
        self.fault_oom_at = cfg.mock.faults.oom_at_train_step
        self.extra_slowdown = 1.0  # tests can inject degradation directly
        th = cfg.mock.thermal
        self._th_start = None if th.start_s is None else ms_to_ns(th.start_s * 1000)
        self._th_ramp = ms_to_ns(max(th.ramp_s, 1e-9) * 1000)
        self._th_max = th.max_multiplier

    def thermal_fraction(self, now_ns: int) -> float:
        if self._th_start is None or now_ns <= self._th_start:
            return 0.0
        return min(1.0, (now_ns - self._th_start) / self._th_ramp)

    def _mult(self) -> float:
        return (1.0 + (self._th_max - 1.0) * self.thermal_fraction(self.clock.now_ns())) * self.extra_slowdown

    def _run(self, key: ProfileKey, rng: random.Random) -> float:
        ms = self.cost.sample_ms(key, rng) * self._mult()
        self.clock.advance(ms_to_ns(ms))
        return ms

    def run_inference(self, request: InferenceRequest) -> tuple[object, float]:
        ms = self._run(INFERENCE_KEY, self.rng_inf)
        c = request.observation_ref["cluster"]
        unc = self.sim.loss(c, "active") * math.exp(self.cfg.mock.uncertainty_noise_sd * self.rng_inf.gauss(0, 1))
        return {"cluster": c, "student_uncertainty": unc}, ms

    def batch_weights(self, batch: BatchSelection, objective: str) -> dict[str, float]:
        m = self.cfg.mock
        tau = self.cfg.cost_model.staleness_tau_promotions.get(objective, 40.0)
        eff = self.cfg.cost_model.efficiency.get(objective, 1.0)
        w: dict[str, float] = {}
        for s in batch.samples:
            reuse = (1.0 + s.use_count) ** (-m.reuse_decay_exponent)
            stale = max(m.staleness_floor, math.exp(-(self.sim.promotions - s.source_promotions) / tau))
            w[s.cluster_id] = w.get(s.cluster_id, 0.0) + reuse * stale * eff
        return w

    def run_train_step(self, job: CandidateTrainingJob, batch: BatchSelection, step_index: int) -> TrainStepResult:
        self.n_train_calls += 1
        key = job.step_profile_key()
        if self.fault_oom_at is not None and self.n_train_calls == self.fault_oom_at:
            self.clock.advance(ms_to_ns(self.cost.nominal_ms(key) * 0.5))
            raise TrainingFailure("CUDA out of memory (injected by mock fault)")
        ms = self._run(key, self.rng_train)
        self.sim.apply_step(self.batch_weights(batch, job.objective))
        loss = sum(self.sim.loss(s.cluster_id) for s in batch.samples) / max(len(batch.samples), 1)
        return TrainStepResult(job.job_id, step_index, ms, loss, True, self.cost.memory_bytes(key),
                               dict(batch.effective_distribution))

    def run_probe(self, cluster: str) -> tuple[float, float]:
        key = ProfileKey(OpKind.PROBE.value, self.cfg.student_training.component, "-", self.probe_size[cluster])
        ms = self._run(key, self.rng_probe)
        return self.sim.probe(cluster), ms

    def promote(self) -> float:
        key = ProfileKey(OpKind.PROMOTION.value, self.cfg.student_training.component)
        ms = self._run(key, self.rng_probe)
        self.sim.promote()
        return ms

    def rollback(self) -> float:
        self.sim.rollback()
        return 0.0

    def profile_op(self, key: ProfileKey, n: int) -> list[float]:
        return [self.cost.sample_ms(key, self.rng_profile) for _ in range(n)]

    def predicted_memory_bytes(self, key: ProfileKey) -> int | None:
        return self.cost.memory_bytes(key)


# ===================================================================== workload + teacher driver
@dataclass
class _PendingLabel:
    arrival_ns: int
    seq: int
    request_id: str
    valid: bool
    latency_ms: float
    cluster: str

    def __lt__(self, other: "_PendingLabel") -> bool:
        return (self.arrival_ns, self.seq) < (other.arrival_ns, other.seq)


class MockDriver:
    """Periodic inference releases (phase-dependent rate, bounded jitter), cluster visitation drift,
    a FIXED teacher-query policy (identical across scheduler policies), async teacher labels."""

    def __init__(self, cfg: Config, cost: OPDCostModel, sim: MockLearningSim, index: ExperienceIndex,
                 visitation: VisitationEstimator, versions: PolicyVersionManager, start_ns: int, seed: int) -> None:
        self.cfg = cfg
        self.m = cfg.mock
        self.cost = cost
        self.sim = sim
        self.index = index
        self.visitation = visitation
        self.versions = versions
        self.start_ns = start_ns
        self.end_ns = start_ns + ms_to_ns(self.m.duration_s * 1000)
        self.rng_work = _rng(seed, 2)
        self.rng_teacher = _rng(seed, 3)
        self.rng_eval = _rng(seed, 4)
        self.jitter_ns = ms_to_ns(self.m.release_jitter_ms)
        self.teacher_ledger = TeacherLedger()
        self._i = 0
        self._nominal_ns = start_ns
        self._next_actual = self._draw_release()
        self._last_release: int | None = None
        self._intervals: deque[int] = deque(maxlen=8)
        self._labels: list[_PendingLabel] = []
        self._label_seq = 0
        self._query_times: deque[int] = deque()
        self._next_eval = start_ns
        self.objective = cfg.student_training.objective

    # ---------------------------------------------------------------- schedule
    def _phase(self, phases, t_ns: int):
        t_s = (t_ns - self.start_ns) / 1e9
        cur = phases[0]
        for ph in phases:
            if ph.start_s <= t_s:
                cur = ph
        return cur

    def _draw_release(self) -> tuple[int, int]:
        jit = int(round(self.rng_work.uniform(-1.0, 1.0) * self.jitter_ns)) if self.jitter_ns else 0
        return self._nominal_ns, max(self.start_ns, self._nominal_ns + jit)

    def _advance_nominal(self) -> None:
        lp = self._phase(self.m.load_phases, self._nominal_ns)
        self._nominal_ns += ms_to_ns(lp.period_ms)
        self._next_actual = self._draw_release()

    def predicted_next_release_ns(self, now_ns: int) -> int | None:
        nominal, _ = self._next_actual
        if self.cfg.runtime.release_prediction == "announced":
            return nominal - ms_to_ns(self.cfg.runtime.release_jitter_ms)
        if self._last_release is None or not self._intervals:
            return None
        return self._last_release + min(self._intervals) - ms_to_ns(self.cfg.runtime.release_jitter_ms)

    def next_event_ns(self, now_ns: int) -> int | None:
        cands = [self._next_actual[1], self._next_eval]
        if self._labels:
            cands.append(self._labels[0].arrival_ns)
        if self.end_ns > now_ns:
            cands.append(self.end_ns)
        fut = [c for c in cands if c > now_ns]
        return min(fut) if fut else None

    def finished(self, now_ns: int) -> bool:
        return now_ns >= self.end_ns

    # ---------------------------------------------------------------- events
    def poll(self, now_ns: int):
        reqs = []
        while self._next_actual[1] <= now_ns and self._next_actual[1] < self.end_ns:
            _, rel = self._next_actual
            lp = self._phase(self.m.load_phases, rel)
            vp = self._phase(self.m.visitation_phases, rel)
            r = self.rng_work.random()
            acc, cluster = 0.0, self.sim.clusters[-1]
            for c in self.sim.clusters:
                acc += vp.probs.get(c, 0.0)
                if r < acc:
                    cluster = c
                    break
            reqs.append(InferenceRequest(f"r{self._i}", rel, rel + ms_to_ns(lp.deadline_ms),
                                         {"cluster": cluster, "index": self._i}))
            if self._last_release is not None:
                self._intervals.append(rel - self._last_release)
            self._last_release = rel
            self._i += 1
            self._advance_nominal()
        labels = []
        while self._labels and self._labels[0].arrival_ns <= now_ns:
            pl = heapq.heappop(self._labels)
            err = self.sim.loss(pl.cluster, "active") * math.exp(0.15 * self.rng_teacher.gauss(0, 1))
            labels.append((pl.request_id, pl.valid, pl.latency_ms, err))
            self.teacher_ledger.labels_arrived += 1
            self.teacher_ledger.total_latency_ms += pl.latency_ms
            self.teacher_ledger.labels_invalid += int(not pl.valid)
        return reqs, labels

    def on_inference_completed(self, request: InferenceRequest, result: InferenceResult) -> None:
        obs = request.observation_ref
        c = obs["cluster"]
        self.visitation.observe(c)
        i = obs["index"]
        t = self.cfg.teacher
        if i % t.query_every_n_obs != 0:
            return
        now = result.completion_ns
        while self._query_times and now - self._query_times[0] > 60e9:
            self._query_times.popleft()
        if len(self._query_times) >= t.max_queries_per_minute:
            self.teacher_ledger.rate_limited += 1
            return
        self._query_times.append(now)
        sid, rid = f"s{i}", f"q{i}"
        unc = result.output.get("student_uncertainty") if isinstance(result.output, dict) else None
        self.index.add_sample(SampleMeta(sid, c, c, result.policy_version, self.sim.promotions, True,
                                         request.release_ns, "train", "pending", rid, student_uncertainty=unc))
        latency = self.cost.sample_teacher_latency_ms(self.objective, self.rng_teacher)
        valid = self.rng_teacher.random() >= t.invalid_label_prob
        heapq.heappush(self._labels, _PendingLabel(now + ms_to_ns(latency), self._label_seq, rid, valid, latency, c))
        self._label_seq += 1
        self.teacher_ledger.queries += 1

    def evaluate_due(self, now_ns: int) -> list[dict]:
        """Ground-truth evaluation of the ACTIVE model (analysis only, not charged, not visible to planner)."""
        out = []
        while self._next_eval <= now_ns and self._next_eval <= self.end_ns:
            p = self._phase(self.m.visitation_phases, self._next_eval).probs
            losses = {c: self.sim.loss(c, "active") + self.rng_eval.gauss(0, self.m.eval_noise_sd)
                      if self.m.eval_noise_sd > 0 else self.sim.loss(c, "active") for c in self.sim.clusters}
            norm = {c: losses[c] / self.sim.spec[c].initial_loss for c in losses}
            out.append({"t_s": round((self._next_eval - self.start_ns) / 1e9, 3),
                        "weighted_eval_loss": round(sum(p.get(c, 0) * norm[c] for c in norm), 6),
                        "mean_eval_loss": round(sum(norm.values()) / len(norm), 6),
                        "eval_loss_by_cluster": {c: round(v, 6) for c, v in norm.items()},
                        "true_visitation": p})
            self._next_eval += ms_to_ns(self.m.eval_interval_s * 1000)
        return out


# ===================================================================== builder
def build_mock_runtime(cfg: Config, policy_name: str | None = None, seed: int | None = None,
                       out_dir: str | Path | None = None, keep_events: bool = False,
                       skip_profile_keys: set[str] | None = None) -> SchedulerRuntime:
    policy_name = policy_name or cfg.value_planner.policy
    seed = cfg.logging.deterministic_seed if seed is None else seed
    st, m = cfg.student_training, cfg.mock
    clusters = [c.name for c in m.clusters]
    clock = VirtualClock(0)
    cost = build_cost_model(cfg.cost_model, cfg.profile_path)
    sim = MockLearningSim(m, _rng(seed, 1))

    index = ExperienceIndex(clusters, recent_window=st.recent_window, recent_ratio=st.recent_replay_ratio,
                            focus_min_replay_fraction=st.focus_min_replay_fraction,
                            max_replay_size=st.max_replay_size)
    for spec in m.clusters:
        c = spec.name
        for i in range(spec.initial_demos):  # teacher demonstrations (off-policy), valid labels
            index.add_sample(SampleMeta(f"demo-{c}-{i}", c, c, 0, 0, False, 0, "train", "valid"))
        for i in range(m.probe_size_per_cluster):
            index.add_sample(SampleMeta(f"probe-{c}-{i}", c, c, 0, 0, False, 0, "probe", "valid"))
        for i in range(m.eval_size_per_cluster):
            index.add_sample(SampleMeta(f"eval-{c}-{i}", c, c, 0, 0, False, 0, "eval", "valid"))
    if cfg.probes.replay_probe_isolation:
        index.assert_isolation()

    vp: ValuePlannerConfig = cfg.value_planner
    visitation = VisitationEstimator(clusters, vp.visitation_window, vp.visitation_alpha, vp.longrun_halflife_obs)
    estimator = HierarchicalEMAEstimator(clusters, vp)
    generator = CandidateGenerator(clusters, vp.candidate_strategies, st.candidate_batch_sizes,
                                   st.candidate_requested_steps, st.component, st.objective, vp.max_candidates)
    policy = make_policy(policy_name, vp, estimator, generator, st.component, st.objective)
    if hasattr(policy, "fault_crash_at"):
        policy.fault_crash_at = m.faults.planner_crash_at_plan
        policy.fault_nan_at = m.faults.nan_score_at_plan

    probes = ProbeManager(clusters, {c: m.probe_size_per_cluster for c in clusters}, cfg.probes.min_per_cluster)
    executor = MockGpuExecutor(cfg, cost, sim, clock, seed)
    th = m.thermal
    faults = m.faults

    def temperature(now_ns: int) -> float:
        return th.base_temp_c + (th.max_temp_c - th.base_temp_c) * executor.thermal_fraction(now_ns)

    def invalid(now_ns: int) -> bool:
        if faults.invalid_telemetry_from_s is None:
            return False
        t = now_ns / 1e9
        return faults.invalid_telemetry_from_s <= t < (faults.invalid_telemetry_to_s or math.inf)

    telemetry = MockTelemetry(cost.gpu_total_bytes(), cost.resident_bytes(), temperature, invalid)
    run_id = f"{policy_name}-s{seed}"
    path = Path(out_dir) / f"{run_id}.events.jsonl" if out_dir else None
    logger = EventLogger(run_id, seed, f"mock:{cfg.cost_model.device}", path, wall_time=False,
                         keep_events=keep_events)

    oracle = None
    if policy_name == "oracle_value":
        rng_oracle = _rng(seed, 7)

        def oracle(job: CandidateTrainingJob) -> dict[str, float]:
            sel = index.sample_batch(job.replay_strategy, job.batch_size, rng_oracle,
                                     None if job.source_cluster == "all" else job.source_cluster)
            if sel is None:
                return {c: 0.0 for c in clusters}
            return sim.expected_delta(executor.batch_weights(sel, job.objective), job.requested_steps)

    rt = SchedulerRuntime(cfg, clock=clock, executor=executor, telemetry=telemetry, policy=policy, index=index,
                          visitation=visitation, estimator=estimator, probes=probes, logger=logger,
                          rng_policy=_rng(seed, 5), rng_batch=_rng(seed, 6), oracle=oracle, run_id=run_id)
    logger.emit("run_started", clock.now_ns(), 0, policy=policy_name, config=cfg.to_dict(),
                cost_model=cost.table(sorted(set(st.candidate_batch_sizes) | {vp.baseline_batch_size})),
                note="mock simulator: engineering test, not evidence of robot task success")

    meta = getattr(cost, "meta", None)
    if meta is not None:
        logger.emit("profile_source", clock.now_ns(), path=cfg.profile_path,
                    target_device_valid=bool(meta.get("target_device_valid")),
                    device=meta.get("gpu_name") or meta.get("device_type"),
                    warning=None if meta.get("target_device_valid") else
                    "profile was not measured on a CUDA target device; numbers are NOT target measurements")
    batch_sizes = sorted(set(st.candidate_batch_sizes) | {vp.baseline_batch_size})
    keys = [INFERENCE_KEY, ProfileKey(OpKind.PROMOTION.value, st.component)]
    keys += [ProfileKey(OpKind.TRAIN_STEP.value, st.component, st.objective, b) for b in batch_sizes]
    keys += sorted({ProfileKey(OpKind.PROBE.value, st.component, "-", m.probe_size_per_cluster)},
                   key=lambda k: k.as_str())
    skip = skip_profile_keys or set()
    if cfg.profile_path and cfg.cost_model.source == "profile":
        rt.profile.load_json(cfg.profile_path)
    rt.offline_profile([k for k in keys if k.as_str() not in skip])
    rt.offline_initial_probe()
    rt.attach_driver(MockDriver(cfg, cost, sim, index, visitation, rt.versions, clock.now_ns(), seed))
    return rt
