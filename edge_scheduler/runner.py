"""Serialized GPU-owner control loop (spec Sec. 2.2, 9).

Priority per loop iteration:
  1. any ready inference (EDF)                    -- always wins, never gated
  2. a validated pending promotion                -- gated, at a safe boundary between ops
  3. the current job's next atomic op             -- probe or ONE optimizer step, gated + budgeted
  4. plan a new job (only at an inference-window start, after any SKIP cooldown)
Otherwise wait until the next event (virtual: jump the clock; live: bounded sleep).
"""
from __future__ import annotations

import random
import time
from collections import Counter

from .budgets import ResourceLedger, TokenBucket
from .clock import Clock, ms_to_ns
from .config import Config
from .experiences import ExperienceIndex, VisitationEstimator, total_variation
from .metrics import EventLogger, latency_summary, spearman, trapezoid_auc
from .planner import PlanDecision, PlanningContext, TrainingPolicy
from .probes import ProbeManager, ProbeSnapshot
from .profiles import RuntimeProfile
from .queues import InferenceQueue, JobExecution, TrainingQueue
from .resource_gate import CircuitBreaker, MissTracker, ResourceGate
from .types import (AdmissionDecision, CandidateTrainingJob, Driver, GpuExecutor, GpuOp, HardwareSnapshot,
                    InferenceRequest, InferenceResult, OpKind, ProfileKey, TrainingFailure, TrainingOutcome)
from .value_ema import HierarchicalEMAEstimator
from .versions import PolicyVersionManager

INFERENCE_KEY = ProfileKey(OpKind.INFERENCE.value, "full", "-", 1)


class SchedulerStalled(RuntimeError):
    pass


class SchedulerRuntime:
    def __init__(self, cfg: Config, *, clock: Clock, executor: GpuExecutor, telemetry, policy: TrainingPolicy,
                 index: ExperienceIndex, visitation: VisitationEstimator, estimator: HierarchicalEMAEstimator,
                 probes: ProbeManager, logger: EventLogger, rng_policy: random.Random,
                 rng_batch: random.Random, oracle=None, run_id: str = "run") -> None:
        self.cfg = cfg
        self.clock = clock
        self.executor = executor
        self.telemetry = telemetry
        self.policy = policy
        self.index = index
        self.visitation = visitation
        self.estimator = estimator
        self.probes = probes
        self.log = logger
        self.rng_policy = rng_policy
        self.rng_batch = rng_batch
        self.oracle = oracle
        self.run_id = run_id
        self.driver: Driver | None = None
        self.clusters = list(probes.clusters)

        g = cfg.resource_gate
        self.profile = RuntimeProfile(g.upper_bound_quantile, g.runtime_safety_multiplier, g.min_profile_samples,
                                      g.profile_window, g.recent_max_window)
        self.budget = TokenBucket(g.train_gpu_ms_per_minute, g.train_burst_ms, g.max_budget_debt_ms, clock.now_ns())
        self.energy_budget = (TokenBucket(g.energy_mj_per_minute, g.energy_mj_per_minute / 6, 0.0, clock.now_ns())
                              if g.enforce_energy_budget else None)
        self.breaker = CircuitBreaker()
        self.gate = ResourceGate(g, cfg.runtime.inference_release_guard_ms, self.profile, self.budget, self.breaker,
                                 allow_without_release_bound=cfg.runtime.allow_training_without_release_bound,
                                 energy_budget=self.energy_budget)
        self.versions = PolicyVersionManager()
        self.inference_queue = InferenceQueue(cfg.runtime.max_inference_queue)
        self.training = TrainingQueue()
        self.ledger = ResourceLedger()
        self.misses = MissTracker(g.miss_window_size)

        self.e2e_ms: list[float] = []
        self.queue_wait_ms: list[float] = []
        self.inf_gpu_ms: list[float] = []
        self.n_missed = 0
        self.n_dropped = 0
        self.obs_count = 0
        self.train_steps = 0
        self.jobs_started = 0
        self.jobs_completed = 0
        self.jobs_abandoned: Counter = Counter()
        self.plan_reasons: Counter = Counter()
        self.eval_curve: list[dict] = []
        self.pending_promotion: dict | None = None
        self._window_open = True
        self._plan_cooldown_until = 0
        self._job_counter = 0
        self._last_denial: AdmissionDecision | None = None
        self._bound_violations = 0
        self._shift_ref: dict[str, float] | None = None
        self._start_ns = clock.now_ns()

    # ================================================================ setup
    def attach_driver(self, driver: Driver) -> None:
        self.driver = driver
        self._start_ns = self.clock.now_ns()

    def offline_profile(self, keys: list[ProfileKey], n_warmup: int = 10, n_samples: int = 100) -> None:
        """profile_only phase: not live, so nothing here is gated."""
        for key in keys:
            xs = self.executor.profile_op(key, n_warmup + n_samples)[n_warmup:]
            for ms in xs:
                self.profile.record(key, ms)
            self.log.emit("profile_completed", self.clock.now_ns(), **self.profile.stats(key))

    def offline_initial_probe(self) -> None:
        snap = ProbeSnapshot(*self.versions.shadow_state())
        for c in self.clusters:
            loss, ms = self.executor.run_probe(c)
            snap.losses[c] = loss
            snap.gpu_ms += ms
        snap.taken_ns = self.clock.now_ns()
        self.probes.set_initial(snap)
        self.log.emit("probe_evaluation", snap.taken_ns, 0, phase="initial", losses=snap.losses,
                      scale=self.probes.scale, gpu_ms=round(snap.gpu_ms, 3))

    # ================================================================ public API (spec Sec. 7)
    def submit_inference(self, request: InferenceRequest) -> None:
        self.log.emit("inference_submitted", self.clock.now_ns(), self.versions.active_version,
                      request_id=request.request_id, release_ns=request.release_ns,
                      deadline_ns=request.deadline_ns,
                      task_id=_get(request.observation_ref, "cluster"))
        dropped = self.inference_queue.push(request)
        if dropped is not None:
            now = self.clock.now_ns()
            self._record_inference(InferenceResult(dropped.request_id, dropped.release_ns, dropped.deadline_ns,
                                                   now, now, 0.0, self.versions.active_version, None, True))

    def on_new_labeled_samples(self, labels: list[tuple[str, bool, float, float | None]]) -> None:
        for rid, valid, latency_ms, error in labels:
            meta = self.index.attach_label(rid, valid, latency_ms, error)
            self.log.emit("teacher_label_arrived", self.clock.now_ns(), self.versions.active_version,
                          request_id=rid, response_latency_ms=round(latency_ms, 3), valid=valid,
                          joined=meta is not None,
                          origin_version=None if meta is None else meta.source_policy_version,
                          sample_id=None if meta is None else meta.sample_id)

    def plan_training(self, now_ns: int) -> PlanDecision:
        return self._plan(now_ns)

    def run(self, max_iterations: int | None = None) -> dict:
        if self.driver is None:
            raise RuntimeError("attach_driver() first")
        it = 0
        while not self.driver.finished(self.clock.now_ns()):
            self.step()
            it += 1
            if max_iterations is not None and it >= max_iterations:
                break
        summary = self.summary()
        self.log.emit("run_completed", self.clock.now_ns(), self.versions.active_version,
                      digest_before_close=self.log.digest())
        return summary

    # ================================================================ loop
    def step(self) -> None:
        now = self.clock.now_ns()
        self._ingest(now)
        if self.inference_queue.has_ready():
            self._run_inference()
            return
        if self.pending_promotion is not None:
            self._try_promotion(now)
            return
        op = self._next_training_op(now)
        if op is None:
            self._wait(now)
            return
        self._admit_and_run(op, now)

    def _ingest(self, now: int) -> None:
        reqs, labels = self.driver.poll(now)
        for r in reqs:
            self.submit_inference(r)
        if labels:
            self.on_new_labeled_samples(labels)
        for snap in getattr(self.driver, "evaluate_due", lambda _n: [])(now):
            snap.update(cum_train_gpu_ms=round(self.ledger.train_gpu_ms, 3),
                        cum_probe_gpu_ms=round(self.ledger.probe_gpu_ms, 3),
                        active_version=self.versions.active_version, promotions=self.versions.promotions)
            self.eval_curve.append(snap)
            self.log.emit("eval_snapshot", now, self.versions.active_version, analysis_only=True, **snap)

    def snapshot(self, now: int) -> HardwareSnapshot:
        r = self.telemetry.read(now)
        return HardwareSnapshot(now, self.driver.predicted_next_release_ns(now), False, len(self.inference_queue),
                                r.memory_available_bytes, r.memory_used_bytes, r.temperature_c, r.power_mw, r.valid)

    def _wait(self, now: int) -> None:
        cands = [self.driver.next_event_ns(now), self.breaker.reopen_ns(now)]
        # Plans happen at inference-window starts (max slack). Only without a release bound (idle
        # training intervals) does the SKIP cooldown itself become a wake-up event.
        if (self._window_open and self._plan_cooldown_until > now
                and self.driver.predicted_next_release_ns(now) is None):
            cands.append(self._plan_cooldown_until)
        je = self.training.current
        if je is not None:
            cands.append(je.last_progress_ns + ms_to_ns(self.cfg.runtime.max_job_wait_ms) + 1)
        d = self._last_denial
        if d is not None and d.reason in ("budget", "energy_budget") and d.reserved_runtime_ms > 0:
            dt = self.budget.time_until_available_ns(d.reserved_runtime_ms, now)
            if dt is not None:
                cands.append(now + max(dt, 1))
        future = [c for c in cands if c is not None and c > now]
        if self.clock.is_virtual:
            if not future:
                if self.driver.finished(now):
                    return
                raise SchedulerStalled(f"no future event at t={now}")
            self.clock.advance_to(min(future))
        else:
            target = min(future) if future else now + ms_to_ns(self.cfg.runtime.max_poll_ms)
            self.clock.advance_to(min(target, now + ms_to_ns(self.cfg.runtime.max_poll_ms)))

    # ================================================================ inference
    def _run_inference(self) -> None:
        req = self.inference_queue.pop_earliest_deadline()
        start = self.clock.now_ns()
        self.versions.inference_in_progress = True
        try:
            output, gpu_ms = self.executor.run_inference(req)
        finally:
            self.versions.inference_in_progress = False
        end = self.clock.now_ns()
        res = InferenceResult(req.request_id, req.release_ns, req.deadline_ns, start, end, gpu_ms,
                              self.versions.active_version, output)
        self.profile.record(INFERENCE_KEY, gpu_ms)
        self._record_inference(res)
        self.driver.on_inference_completed(req, res)
        self.obs_count += 1
        self._window_open = True

    def _record_inference(self, res: InferenceResult) -> None:
        missed = res.missed
        self.misses.add(missed)
        self.n_missed += int(missed)
        self.n_dropped += int(res.dropped)
        if not res.dropped:
            self.e2e_ms.append(res.e2e_ms)
            self.queue_wait_ms.append(res.queue_wait_ms)
            self.inf_gpu_ms.append(res.gpu_ms)
            self.ledger.inference_gpu_ms += res.gpu_ms
        self.log.emit("inference_completed", res.completion_ns, res.policy_version, request_id=res.request_id,
                      queue_wait_ms=round(res.queue_wait_ms, 3), gpu_ms=round(res.gpu_ms, 3),
                      e2e_ms=round(res.e2e_ms, 3), slack_ms=round(res.slack_ms, 3), missed=missed,
                      dropped=res.dropped,
                      fallback_invoked=missed and self.cfg.runtime.default_behavior_on_miss != "none")
        g = self.cfg.resource_gate
        if (len(self.misses) >= g.min_inferences_for_miss_check
                and self.misses.fraction() > g.max_recent_deadline_miss_fraction
                and self.breaker.open_reason(res.completion_ns) is None):
            rec = self.breaker.trip("deadline_misses", res.completion_ns,
                                    ms_to_ns(g.training_cooldown_after_miss_s * 1000))
            self.log.emit("circuit_breaker", res.completion_ns, state="open",
                          miss_fraction=round(self.misses.fraction(), 4), **rec)

    # ================================================================ planning
    def _planning_context(self, now: int) -> PlanningContext:
        p = self.visitation.distribution()
        snap = self.snapshot(now)
        avail = snap.memory_available_bytes
        head = self.cfg.resource_gate.gpu_memory_reserved_headroom_mb * 1024 * 1024

        def mem_ok(job: CandidateTrainingJob) -> bool:
            m = self.executor.predicted_memory_bytes(job.step_profile_key())
            return m is None or avail is None or m + head <= avail

        probe_cost = 0.0
        for c in self.clusters:
            med = self.profile.median_ms(self._probe_key(c))
            probe_cost += med if med is not None else 0.0
        return PlanningContext(
            now_ns=now, shadow_version=self.versions.shadow_version, index=self.index, visitation=p,
            longrun=self.visitation.longrun_distribution(), slack_ms=self.gate.slack_ms(snap),
            step_ub_ms=lambda j: self.profile.upper_bound_ms(j.step_profile_key()),
            step_median_ms=lambda j: self.profile.median_ms(j.step_profile_key()),
            timing_fits=self.gate.timing_fits, memory_ok=mem_ok, probe_cost_ms=probe_cost,
            budget_capacity_ms=self.budget.capacity if not self.budget.unlimited else float("inf"),
            obs_count=self.obs_count,
            deadline_pressure=self.misses.fraction() > self.cfg.value_planner.exploration_max_miss_fraction,
            probe_losses_norm=self.probes.normalized_losses(self.probes.latest), rng=self.rng_policy,
            new_job_id=self._new_job_id, oracle=self.oracle)

    def _new_job_id(self) -> str:
        self._job_counter += 1
        return f"j{self._job_counter}"

    def _plan(self, now: int) -> PlanDecision:
        vp = self.cfg.value_planner
        p = self.visitation.distribution()
        if self._shift_ref is None:
            self._shift_ref = p
        elif total_variation(p, self._shift_ref) > vp.shift_tv_threshold:
            self.estimator.decay_counts(vp.shift_count_decay)
            self.log.emit("distribution_shift", now, tv=round(total_variation(p, self._shift_ref), 4),
                          old=self._shift_ref, new=p, count_decay=vp.shift_count_decay)
            self._shift_ref = p
        t0 = time.perf_counter_ns()
        try:
            decision = self.policy.propose(self._planning_context(now))
        except Exception as exc:  # noqa: BLE001 - any planner failure disables training, keeps inference
            rec = self.breaker.trip(f"planner_failure:{type(exc).__name__}", now, None)
            self.log.emit("circuit_breaker", now, state="open", error=str(exc), **rec)
            decision = PlanDecision(None, "planner_failure", self.policy.name)
        cpu_ms = (time.perf_counter_ns() - t0) / 1e6
        self.ledger.scheduling_cpu_ms += cpu_ms
        self.plan_reasons[decision.reason.split(":")[0]] += 1
        fields = {"policy": decision.policy, "decision": decision.reason, "explored": decision.explored,
                  "visitation": {c: round(v, 4) for c, v in p.items()}}
        if decision.chosen is not None:
            fields["chosen"] = decision.chosen.as_dict()
        if self.cfg.logging.include_candidate_scores and decision.scores:
            fields["candidates"] = [s.as_dict() for s in decision.scores]
        self.log.emit("candidate_scored", now, self.versions.shadow_version, **fields)
        return decision

    def _planning_allowed(self, now: int) -> bool:
        return (self._window_open and now >= self._plan_cooldown_until
                and self.breaker.open_reason(now) is None)

    # ================================================================ training ops
    def _probe_key(self, cluster: str) -> ProfileKey:
        return ProfileKey(OpKind.PROBE.value, self.cfg.student_training.component, "-",
                          self.probes.probe_sizes[cluster])

    def _next_training_op(self, now: int) -> GpuOp | None:
        je = self.training.current
        if je is None:
            if not self._planning_allowed(now):
                return None
            decision = self._plan(now)
            self._window_open = False
            if decision.job is None:
                if decision.reason == "skip_low_value":
                    self._plan_cooldown_until = now + ms_to_ns(self.cfg.value_planner.planning_interval_ms)
                return None
            je = self._start_job(decision, now)
        if je.lineage != self.versions.shadow_lineage:
            self._abandon(je, "invalidated_by_rollback", now)
            return None
        if now - je.last_progress_ns > ms_to_ns(self.cfg.runtime.max_job_wait_ms):
            self._abandon(je, "admission_timeout", now)
            return None
        if je.phase == "train" and (je.pending_batch is None or
                                    not all(self.index.is_trainable(s) for s in je.pending_batch.sample_ids)):
            j = je.job
            sel = self.index.sample_batch(j.replay_strategy, j.batch_size, self.rng_batch,
                                          None if j.source_cluster == "all" else j.source_cluster)
            if sel is None:
                self._abandon(je, "insufficient_data", now)
                return None
            je.pending_batch = sel
        return je.next_op(self.probes.probe_sizes, self.executor.predicted_memory_bytes)

    def _start_job(self, decision: PlanDecision, now: int) -> JobExecution:
        lineage, version = self.versions.shadow_state()
        pred = decision.chosen.prediction if decision.chosen is not None else None
        je = JobExecution(decision.job, self.clusters, lineage, version, now,
                          prediction=pred.as_dict() if pred else None, predicted_G=pred.G if pred else None,
                          plan_visitation=self.visitation.distribution())
        je.start(self.probes.valid_before(lineage, version, self.cfg.probes.allow_stale_before_snapshot))
        self.training.set_current(je)
        self.jobs_started += 1
        j = decision.job
        self.log.emit("training_job_started", now, version, job_id=j.job_id, strategy=j.replay_strategy,
                      cluster=j.source_cluster, batch=j.batch_size, steps=j.requested_steps,
                      objective=j.objective, reused_before_probe=je.phase == "train", reason=decision.reason)
        return je

    def _abandon(self, je: JobExecution, reason: str, now: int) -> None:
        self.training.clear()
        self.jobs_abandoned[reason] += 1
        self.log.emit("training_job_completed", now, self.versions.shadow_version, job_id=je.job.job_id,
                      status=reason, completed_steps=je.completed_steps, valid=False)

    def _admit_and_run(self, op: GpuOp, now: int) -> None:
        dec = self.gate.admit_atomic_step(op, self.snapshot(now))
        if self.cfg.logging.log_admissions:
            self.log.emit("admission", now, self.versions.shadow_version, job_id=op.job_id, op=op.kind.value,
                          cluster=op.cluster, allowed=dec.admitted, reason=dec.reason,
                          bound_ms=round(dec.reserved_runtime_ms, 3), slack_ms=round(dec.available_slack_ms, 3),
                          tokens_ms=round(min(self.budget.available(now), 1e12), 3))
        if not dec.admitted:
            self._last_denial = dec
            self._wait(now)
            return
        self._last_denial = None
        charge = op.charge_budget and (op.kind == OpKind.TRAIN_STEP or
                                       self.cfg.resource_gate.charge_probes_to_training_budget)
        res = self.budget.reserve(dec.reserved_runtime_ms, now) if charge else None
        if charge and res is None:
            self.log.emit("admission", now, job_id=op.job_id, op=op.kind.value, allowed=False,
                          reason="budget_reservation_failed")
            self._wait(now)
            return
        if op.kind == OpKind.TRAIN_STEP:
            self._run_train_step(op, dec, res)
        elif op.kind == OpKind.PROBE:
            self._run_probe(op, dec, res)

    def _check_bound(self, op: GpuOp, actual_ms: float, bound_ms: float, now: int) -> None:
        if actual_ms > bound_ms:
            self._bound_violations += 1
            self.ledger.bump("bound_violations")
            self.log.emit("bound_violation", now, op=op.kind.value, key=op.profile_key.as_str(),
                          actual_ms=round(actual_ms, 3), bound_ms=round(bound_ms, 3))
            if self._bound_violations >= self.cfg.resource_gate.bound_violation_limit:
                rec = self.breaker.trip("bound_violations", now,
                                        ms_to_ns(self.cfg.resource_gate.bound_violation_cooldown_s * 1000))
                self.log.emit("circuit_breaker", now, state="open", **rec)
                self._bound_violations = 0
        else:
            self._bound_violations = 0

    def _run_train_step(self, op: GpuOp, dec: AdmissionDecision, res) -> None:
        je = self.training.current
        batch = je.pending_batch
        t0 = self.clock.now_ns()
        try:
            out = self.executor.run_train_step(je.job, batch, je.completed_steps)
        except Exception as exc:  # noqa: BLE001 - OOM / corruption: never masked
            t1 = self.clock.now_ns()
            if res is not None:
                self.budget.reconcile_failed(res, (t1 - t0) / 1e6, t1)
            latched = isinstance(exc, TrainingFailure)
            rec = self.breaker.trip(f"training_failure:{type(exc).__name__}", t1, None if latched else
                                    ms_to_ns(self.cfg.resource_gate.training_cooldown_after_miss_s * 1000))
            self.log.emit("circuit_breaker", t1, state="open", error=str(exc), **rec)
            self._abandon(je, "training_failure", t1)
            return
        t1 = self.clock.now_ns()
        wall_ms = (t1 - t0) / 1e6
        if res is not None:
            self.budget.reconcile(res, out.gpu_ms, t1)
        self.ledger.train_gpu_ms += out.gpu_ms
        self.ledger.train_wall_ms += wall_ms
        self.profile.record(op.profile_key, out.gpu_ms)
        self._check_bound(op, out.gpu_ms, dec.reserved_runtime_ms, t1)
        if not out.grads_finite:
            self.executor.rollback()
            self.versions.rollback(t1, ms_to_ns(self.cfg.promotion.cooldown_s_after_rejection * 1000))
            self._reset_probe_to_active(t1)
            self._abandon(je, "non_finite_gradients", t1)
            return
        new_v = self.versions.on_train_step()
        self.index.mark_used(batch.sample_ids)
        self.train_steps += 1
        je.record_step(out.gpu_ms, wall_ms, out.loss, batch.effective_distribution, new_v, t1)
        self.log.emit("training_step_completed", t1, new_v, job_id=je.job.job_id, step_index=out.step_index,
                      gpu_ms=round(out.gpu_ms, 3), wall_ms=round(wall_ms, 3), bound_ms=round(dec.reserved_runtime_ms, 3),
                      loss=round(out.loss, 6), grads_finite=out.grads_finite,
                      batch_composition={c: round(v, 3) for c, v in batch.effective_distribution.items()},
                      fallback=batch.fallback_used, peak_memory_bytes=out.peak_memory_bytes)

    def _run_probe(self, op: GpuOp, dec: AdmissionDecision, res) -> None:
        je = self.training.current
        phase = je.phase
        t0 = self.clock.now_ns()
        loss, gpu_ms = self.executor.run_probe(op.cluster)
        t1 = self.clock.now_ns()
        if res is not None:
            self.budget.reconcile(res, gpu_ms, t1)
        self.ledger.probe_gpu_ms += gpu_ms
        self.profile.record(op.profile_key, gpu_ms)
        self._check_bound(op, gpu_ms, dec.reserved_runtime_ms, t1)
        je.record_probe(op.cluster, loss, gpu_ms, t1)
        self.log.emit("probe_evaluation", t1, self.versions.shadow_version, job_id=je.job.job_id, phase=phase,
                      cluster=op.cluster, loss=round(loss, 6), gpu_ms=round(gpu_ms, 3),
                      n_samples=self.probes.probe_sizes[op.cluster], wall_ms=round((t1 - t0) / 1e6, 3))
        if phase == "probe_before" and je.phase == "train":
            self.probes.latest = je.before
        if je.phase == "done":
            self._complete_job(je, t1)

    def _reset_probe_to_active(self, now: int) -> None:
        ref = self.probes.active_reference
        lineage, version = self.versions.shadow_state()
        self.probes.latest = ProbeSnapshot(lineage, version, dict(ref.losses), now, 0.0)

    def _complete_job(self, je: JobExecution, now: int) -> None:
        self.training.clear()
        self.probes.latest = je.after
        ok, why = self.versions.outcome_attributable(je.lineage, je.version_before, je.completed_steps,
                                                     je.before, je.after)
        deltas = self.probes.normalized_deltas(je.before, je.after) if ok else {}
        p = je.plan_visitation or self.visitation.distribution()
        rho = self.visitation.longrun_distribution()
        G = sum(p.get(c, 0.0) * d for c, d in deltas.items())
        F = sum(rho.get(c, 0.0) * max(0.0, -d) for c, d in deltas.items())
        outcome = TrainingOutcome(je.job.job_id, je.version_before, je.after.version, je.completed_steps,
                                  je.train_gpu_ms, je.train_wall_ms, None, dict(je.before.losses),
                                  dict(je.after.losses), ok, "completed" if ok else f"unattributable:{why}",
                                  je.lineage, je.probe_gpu_ms, je.mean_composition())
        if ok:
            self.estimator.update(je.job, deltas)
            if je.predicted_G is not None:
                self.estimator.record_prediction(je.predicted_G, G)
        self.jobs_completed += 1
        j = je.job
        self.log.emit("training_job_completed", now, je.after.version, job_id=j.job_id, status=outcome.status,
                      valid=ok, strategy=j.replay_strategy, cluster=j.source_cluster, batch=j.batch_size,
                      steps=j.requested_steps, completed_steps=je.completed_steps,
                      train_gpu_ms=round(je.train_gpu_ms, 3), probe_gpu_ms=round(je.probe_gpu_ms, 3),
                      gain_vector={c: round(d, 6) for c, d in deltas.items()},
                      forgetting_vector={c: round(max(0.0, -d), 6) for c, d in deltas.items()},
                      realized_G=round(G, 6), realized_F=round(F, 6),
                      predicted_G=None if je.predicted_G is None else round(je.predicted_G, 6),
                      prediction_error=None if je.predicted_G is None else round(je.predicted_G - G, 6),
                      batch_composition=outcome.batch_composition)
        if self.cfg.promotion.enabled and ok:
            self._consider_promotion(je.after, now)

    def _consider_promotion(self, after: ProbeSnapshot, now: int) -> None:
        chk = self.versions.check_promotion(after, self.probes.active_reference, self.probes.scale,
                                            self.visitation.distribution(), self.cfg.promotion, now)
        if chk.verdict == "promote":
            self.pending_promotion = {"snapshot": after, "check": chk}
        elif chk.verdict == "reject":
            self.executor.rollback()
            lineage = self.versions.rollback(now, ms_to_ns(self.cfg.promotion.cooldown_s_after_rejection * 1000))
            self._reset_probe_to_active(now)
            self.log.emit("policy_rejection", now, self.versions.shadow_version, reason=chk.reason,
                          max_regression=round(chk.max_regression, 6), weighted_gain=round(chk.weighted_gain, 6),
                          new_lineage=lineage, rolled_back_to=self.versions.active_version)
        else:
            self.versions.deferrals += 1

    def _try_promotion(self, now: int) -> None:
        snap: ProbeSnapshot = self.pending_promotion["snapshot"]
        if (snap.lineage, snap.version) != self.versions.shadow_state():
            self.pending_promotion = None
            return
        key = ProfileKey(OpKind.PROMOTION.value, self.cfg.student_training.component)
        op = GpuOp(OpKind.PROMOTION, key, charge_budget=False,
                   predicted_memory_bytes=self.executor.predicted_memory_bytes(key))
        dec = self.gate.admit_atomic_step(op, self.snapshot(now))
        if not dec.admitted:
            self._last_denial = dec
            if dec.reason.startswith("circuit_open") and self.breaker.reopen_ns(now) is None:
                self.pending_promotion = None  # latched: training is off; keep the active model
                return
            self._wait(now)
            return
        ms = self.executor.promote()
        old, new = self.versions.promote()
        self.ledger.promotion_gpu_ms += ms
        self.profile.record(key, ms)
        self.probes.active_reference = snap
        chk = self.pending_promotion["check"]
        self.pending_promotion = None
        self.log.emit("policy_promotion", self.clock.now_ns(), new, old_version=old, new_version=new,
                      swap_ms=round(ms, 3), max_regression=round(chk.max_regression, 6),
                      weighted_gain=round(chk.weighted_gain, 6))

    # ================================================================ summary
    def summary(self) -> dict:
        now = self.clock.now_ns()
        dur_s = (now - self._start_ns) / 1e9
        n_inf = len(self.e2e_ms) + self.n_dropped
        preds = self.estimator.prediction_log
        mae = sum(abs(a - b) for a, b in preds) / len(preds) if preds else None
        curve = self.eval_curve
        auc = None
        if len(curve) >= 2:
            ts = [c["t_s"] for c in curve]
            auc = trapezoid_auc(ts, [c["weighted_eval_loss"] for c in curve])
            auc = auc / (ts[-1] - ts[0]) if ts[-1] > ts[0] else None
        teacher = getattr(self.driver, "teacher_ledger", None)
        skipped = getattr(self.policy, "skipped_triggers", None)
        return {
            "run_id": self.run_id, "policy": self.policy.name, "seed": self.log.seed, "device": self.log.device_id,
            "objective": self.cfg.student_training.objective, "duration_s": round(dur_s, 3),
            "inference": {"n": n_inf, "missed": self.n_missed, "dropped": self.n_dropped,
                          "miss_fraction": round(self.n_missed / n_inf, 6) if n_inf else None,
                          "e2e_ms": latency_summary(self.e2e_ms), "queue_wait_ms": latency_summary(self.queue_wait_ms),
                          "gpu_ms": latency_summary(self.inf_gpu_ms)},
            "training": {"steps": self.train_steps, "jobs_started": self.jobs_started,
                         "jobs_completed": self.jobs_completed, "jobs_abandoned": dict(self.jobs_abandoned),
                         "train_gpu_s": round(self.ledger.train_gpu_ms / 1000, 4),
                         "probe_gpu_s": round(self.ledger.probe_gpu_ms / 1000, 4),
                         "promotion_gpu_ms": round(self.ledger.promotion_gpu_ms, 3),
                         "train_duty_cycle": round(self.ledger.train_gpu_ms / 1000 / dur_s, 5) if dur_s else None,
                         "scheduling_cpu_ms": round(self.ledger.scheduling_cpu_ms, 2),
                         "bound_violations": self.ledger.counts.get("bound_violations", 0),
                         "budget": {"reserved_ms": round(self.budget.total_reserved_ms, 3),
                                    "charged_ms": round(self.budget.total_charged_ms, 3),
                                    "overspend_clamped_ms": round(self.budget.overspend_clamped_ms, 3),
                                    "outstanding": len(self.budget.outstanding)}},
            "admissions": {"admitted": self.gate.admissions, "denied": dict(self.gate.denials)},
            "planner": {"decisions": dict(self.plan_reasons), "skipped_triggers": skipped},
            "versions": {"active": self.versions.active_version, "promotions": self.versions.promotions,
                         "rejections": self.versions.rejections, "deferrals": self.versions.deferrals},
            "estimator": {"updates": self.estimator.n_updates, "n_predictions": len(preds),
                          "pred_mae": None if mae is None else round(mae, 6),
                          "pred_spearman": spearman([a for a, _ in preds], [b for _, b in preds])},
            "teacher": teacher.as_dict() if teacher is not None else None,
            "replay": {"labeled": self.index.n_labeled(), "pending_labels": self.index.n_pending(),
                       "evicted": self.index.evicted, "fallback_batches": self.index.fallback_events},
            "circuit_breaker": self.breaker.trips,
            "eval": {"final_weighted_eval_loss": curve[-1]["weighted_eval_loss"] if curve else None,
                     "time_avg_weighted_eval_loss": None if auc is None else round(auc, 6),
                     "n_snapshots": len(curve), "analysis_only": True},
            "event_digest": self.log.digest(),
        }


def _get(obj, key):
    return obj.get(key) if isinstance(obj, dict) else None
