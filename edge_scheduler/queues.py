"""EDF inference queue and the training-job state machine (spec Sec. 2, 9).

A job runs as a sequence of atomic GpuOps: [probe-before per cluster (unless reusable)] ->
train steps -> [probe-after per cluster]. Between any two ops the runtime returns to the loop, so
ready inference always wins and the gate re-checks every op. Progress is index-based, so a job that
pauses/resumes can never repeat a gradient step or double-count its outcome.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from .probes import ProbeSnapshot
from .types import BatchSelection, CandidateTrainingJob, GpuOp, InferenceRequest, OpKind, ProfileKey


class InferenceQueue:
    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self._heap: list[tuple[int, int, InferenceRequest]] = []
        self._seq = 0

    def push(self, req: InferenceRequest) -> InferenceRequest | None:
        """Returns a dropped request on overflow (the oldest release), else None."""
        heapq.heappush(self._heap, (req.deadline_ns, self._seq, req))
        self._seq += 1
        if len(self._heap) > self.max_size:
            oldest = min(self._heap, key=lambda t: (t[2].release_ns, t[1]))
            self._heap.remove(oldest)
            heapq.heapify(self._heap)
            return oldest[2]
        return None

    def pop_earliest_deadline(self) -> InferenceRequest:
        return heapq.heappop(self._heap)[2]

    def has_ready(self) -> bool:
        return bool(self._heap)

    def __len__(self) -> int:
        return len(self._heap)


@dataclass
class JobExecution:
    job: CandidateTrainingJob
    clusters: list[str]
    lineage: int
    version_before: int
    created_ns: int
    prediction: dict | None = None
    predicted_G: float | None = None
    plan_visitation: dict[str, float] | None = None
    phase: str = "probe_before"
    before: ProbeSnapshot | None = None
    after: ProbeSnapshot | None = None
    completed_steps: int = 0
    train_gpu_ms: float = 0.0
    train_wall_ms: float = 0.0
    probe_gpu_ms: float = 0.0
    last_progress_ns: int = 0
    pending_batch: BatchSelection | None = None
    composition_sum: dict[str, float] = field(default_factory=dict)
    losses: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.last_progress_ns = self.created_ns

    def start(self, reusable_before: ProbeSnapshot | None) -> None:
        if reusable_before is not None:
            self.before = reusable_before
            self.phase = "train"
        else:
            self.before = ProbeSnapshot(self.lineage, self.version_before)

    def next_op(self, probe_size: dict[str, int], mem_fn) -> GpuOp | None:
        j = self.job
        if self.phase in ("probe_before", "probe_after"):
            snap = self.before if self.phase == "probe_before" else self.after
            for c in self.clusters:
                if c not in snap.losses:
                    key = ProfileKey(OpKind.PROBE.value, j.component, "-", probe_size[c])
                    return GpuOp(OpKind.PROBE, key, j.job_id, cluster=c, predicted_memory_bytes=mem_fn(key))
            return None
        if self.phase == "train":
            key = j.step_profile_key()
            return GpuOp(OpKind.TRAIN_STEP, key, j.job_id, step_index=self.completed_steps,
                         predicted_memory_bytes=mem_fn(key))
        return None

    def record_probe(self, cluster: str, loss: float, gpu_ms: float, now_ns: int) -> None:
        snap = self.before if self.phase == "probe_before" else self.after
        snap.losses[cluster] = loss
        snap.gpu_ms += gpu_ms
        snap.taken_ns = now_ns
        self.probe_gpu_ms += gpu_ms
        self.last_progress_ns = now_ns
        if snap.complete(self.clusters):
            if self.phase == "probe_before":
                self.phase = "train"
            else:
                self.phase = "done"

    def record_step(self, gpu_ms: float, wall_ms: float, loss: float, composition: dict[str, float],
                    new_version: int, now_ns: int) -> None:
        self.completed_steps += 1
        self.train_gpu_ms += gpu_ms
        self.train_wall_ms += wall_ms
        self.losses.append(loss)
        self.pending_batch = None
        self.last_progress_ns = now_ns
        for c, v in composition.items():
            self.composition_sum[c] = self.composition_sum.get(c, 0.0) + v
        if self.completed_steps >= self.job.requested_steps:
            self.phase = "probe_after"
            self.after = ProbeSnapshot(self.lineage, new_version)

    def mean_composition(self) -> dict[str, float]:
        n = max(self.completed_steps, 1)
        return {c: round(v / n, 4) for c, v in self.composition_sum.items()}


class TrainingQueue:
    """Holds at most one current job (bounded by construction; no unbounded backlog)."""

    def __init__(self) -> None:
        self.current: JobExecution | None = None

    def set_current(self, je: JobExecution) -> None:
        if self.current is not None:
            raise RuntimeError("a training job is already active")
        self.current = je

    def clear(self) -> JobExecution | None:
        je, self.current = self.current, None
        return je
