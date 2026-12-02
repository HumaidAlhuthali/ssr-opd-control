"""Adapters for the REAL student / teacher / robot loop (not exercised on a GPU in this repo yet).

* CallableGpuExecutor - the single GPU owner built from the spec's StudentInferenceAdapter,
  StudentTrainerAdapter and ProbeAdapter. Every call returns only after `sync()`, so measured time
  includes device completion. Device time comes from `device_timer` (e.g. CUDA events) when given.
* LiveDriver - thread-safe bridge: the robot/sim thread calls `submit_observation`, the teacher client
  thread calls `submit_label`; the runtime thread drains both in `poll`.

Integration recipe (see README):
    rt = SchedulerRuntime(cfg, clock=MonotonicClock(), executor=CallableGpuExecutor(...), ...)
    rt.profile.load_json("runs/profile.json")      # live mode never profiles on the fly
    rt.offline_initial_probe(); rt.attach_driver(LiveDriver(...)); rt.run()
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Callable

from .budgets import TeacherLedger
from .clock import ms_to_ns
from .experiences import ExperienceIndex, VisitationEstimator
from .types import (BatchSelection, CandidateTrainingJob, InferenceRequest, InferenceResult, ProbeAdapter,
                    ProfileKey, SampleMeta, StudentInferenceAdapter, StudentTrainerAdapter, TrainingFailure,
                    TrainStepResult)


def torch_cuda_sync() -> Callable[[], None]:
    import torch

    return torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)


class CallableGpuExecutor:
    def __init__(self, inference: StudentInferenceAdapter, trainer: StudentTrainerAdapter, probe: ProbeAdapter,
                 *, promote_fn: Callable[[], None], rollback_fn: Callable[[], None],
                 sync: Callable[[], None] = lambda: None,
                 memory_fn: Callable[[ProfileKey], int | None] | None = None,
                 shadow_version_fn: Callable[[], int] = lambda: 0) -> None:
        self.inference, self.trainer, self.probe = inference, trainer, probe
        self.promote_fn, self.rollback_fn = promote_fn, rollback_fn
        self.sync = sync
        self.memory_fn = memory_fn
        self.shadow_version_fn = shadow_version_fn

    def _timed(self, fn):
        t0 = time.monotonic_ns()
        out = fn()
        self.sync()
        return out, (time.monotonic_ns() - t0) / 1e6

    def run_inference(self, request: InferenceRequest):
        return self._timed(lambda: self.inference.infer(request.observation_ref))

    def run_train_step(self, job: CandidateTrainingJob, batch: BatchSelection, step_index: int) -> TrainStepResult:
        prepared = self.trainer.prepare_batch(job, batch)
        try:
            loss, ms = self._timed(lambda: self.trainer.train_one_step(prepared))
        except RuntimeError as exc:  # CUDA OOM etc. -> latched circuit breaker in the runtime
            raise TrainingFailure(str(exc)) from exc
        loss = float(loss)
        return TrainStepResult(job.job_id, step_index, ms, loss, math.isfinite(loss),
                               self.memory_fn(job.step_profile_key()) if self.memory_fn else None,
                               dict(batch.effective_distribution))

    def run_probe(self, cluster: str):
        return self._timed(lambda: float(self.probe.evaluate(self.shadow_version_fn(), cluster)))

    def promote(self) -> float:
        return self._timed(self.promote_fn)[1]

    def rollback(self) -> float:
        return self._timed(self.rollback_fn)[1]

    def profile_op(self, key: ProfileKey, n: int) -> list[float]:
        raise NotImplementedError("live mode: load bounds from `cli profile` JSON (RuntimeProfile.load_json)")

    def predicted_memory_bytes(self, key: ProfileKey) -> int | None:
        return self.memory_fn(key) if self.memory_fn else None


class LiveDriver:
    def __init__(self, *, clock, deadline_ms: float, nominal_period_ms: float, jitter_ms: float,
                 index: ExperienceIndex, visitation: VisitationEstimator,
                 should_query: Callable[[InferenceRequest, InferenceResult], bool],
                 send_teacher_request: Callable[[str, InferenceRequest, InferenceResult], None],
                 deliver_action: Callable[[InferenceRequest, InferenceResult], None] = lambda r, s: None,
                 cluster_of: Callable[[object], str] = lambda obs: obs["task_id"]) -> None:
        self.clock = clock
        self.deadline_ns = ms_to_ns(deadline_ms)
        self.period_ns = ms_to_ns(nominal_period_ms)
        self.jitter_ns = ms_to_ns(jitter_ms)
        self.index, self.visitation = index, visitation
        self.should_query, self.send_teacher_request = should_query, send_teacher_request
        self.deliver_action, self.cluster_of = deliver_action, cluster_of
        self.teacher_ledger = TeacherLedger()
        self._lock = threading.Lock()
        self._obs: deque[InferenceRequest] = deque()
        self._labels: deque[tuple[str, bool, float, float | None]] = deque()
        self._intervals: deque[int] = deque(maxlen=8)
        self._last_release: int | None = None
        self._n = 0
        self._stop = threading.Event()

    # ------------------------------------------------ producer side (other threads)
    def submit_observation(self, observation: object) -> str:
        now = self.clock.now_ns()
        with self._lock:
            rid = f"r{self._n}"
            self._n += 1
            if self._last_release is not None:
                self._intervals.append(now - self._last_release)
            self._last_release = now
            self._obs.append(InferenceRequest(rid, now, now + self.deadline_ns, observation))
        return rid

    def submit_label(self, request_id: str, valid: bool, latency_ms: float, error: float | None = None) -> None:
        with self._lock:
            self._labels.append((request_id, valid, latency_ms, error))

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------ runtime side
    def poll(self, now_ns: int):
        with self._lock:
            reqs, labels = list(self._obs), list(self._labels)
            self._obs.clear()
            self._labels.clear()
        for _, valid, lat, _ in labels:
            self.teacher_ledger.labels_arrived += 1
            self.teacher_ledger.labels_invalid += int(not valid)
            self.teacher_ledger.total_latency_ms += lat
        return reqs, labels

    def next_event_ns(self, now_ns: int) -> int | None:
        return None  # unknown in live mode: the runtime falls back to a bounded poll

    def predicted_next_release_ns(self, now_ns: int) -> int | None:
        with self._lock:
            if self._last_release is None:
                return None
            gap = min(min(self._intervals, default=self.period_ns), self.period_ns)
            return self._last_release + gap - self.jitter_ns

    def on_inference_completed(self, request: InferenceRequest, result: InferenceResult) -> None:
        self.deliver_action(request, result)
        cluster = self.cluster_of(request.observation_ref)
        self.visitation.observe(cluster)
        if self.should_query(request, result):
            sid, qid = f"s-{request.request_id}", f"q-{request.request_id}"
            self.index.add_sample(SampleMeta(sid, cluster, cluster, result.policy_version, 0, True,
                                             request.release_ns, "train", "pending", qid))
            self.teacher_ledger.queries += 1
            self.send_teacher_request(qid, request, result)

    def finished(self, now_ns: int) -> bool:
        return self._stop.is_set()
