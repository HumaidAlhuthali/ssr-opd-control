"""Typed records and adapter protocols shared across the scheduler (spec Sec. 7)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class OpKind(str, Enum):
    INFERENCE = "inference"
    TRAIN_STEP = "train_step"
    PROBE = "probe"
    PROMOTION = "promotion"


@dataclass(frozen=True)
class ProfileKey:
    """Runtime-profile bin. Bounds are looked up per (kind, component, objective, batch_size)."""

    kind: str
    component: str = "-"
    objective: str = "-"
    batch_size: int = 0

    def as_str(self) -> str:
        return f"{self.kind}/{self.component}/{self.objective}/b{self.batch_size}"

    @classmethod
    def from_str(cls, s: str) -> "ProfileKey":
        kind, component, objective, b = s.split("/")
        return cls(kind, component, objective, int(b.lstrip("b")))


@dataclass(frozen=True)
class InferenceRequest:
    request_id: str
    release_ns: int
    deadline_ns: int
    observation_ref: object
    requested_policy_version: int | None = None


@dataclass(frozen=True)
class InferenceResult:
    request_id: str
    release_ns: int
    deadline_ns: int
    start_ns: int
    completion_ns: int
    gpu_ms: float
    policy_version: int
    output: object = None
    dropped: bool = False

    @property
    def queue_wait_ms(self) -> float:
        return (self.start_ns - self.release_ns) / 1e6

    @property
    def e2e_ms(self) -> float:
        return (self.completion_ns - self.release_ns) / 1e6

    @property
    def slack_ms(self) -> float:
        return (self.deadline_ns - self.completion_ns) / 1e6

    @property
    def missed(self) -> bool:
        return self.dropped or self.completion_ns > self.deadline_ns


@dataclass(frozen=True)
class CandidateTrainingJob:
    job_id: str
    source_cluster: str            # a cluster id, or "all" for mixed strategies
    replay_strategy: str
    batch_size: int
    requested_steps: int
    component: str = "action_head"
    planned_policy_version: int = 0
    objective: str = "forward_kl"

    def key(self) -> tuple:
        """Full estimator key (spec 6.2)."""
        return (self.replay_strategy, self.source_cluster, self.batch_size,
                self.requested_steps, self.component, self.objective)

    def reduced_key(self) -> tuple:
        return (self.replay_strategy, self.source_cluster, self.component, self.objective)

    def step_profile_key(self) -> ProfileKey:
        return ProfileKey(OpKind.TRAIN_STEP.value, self.component, self.objective, self.batch_size)


@dataclass(frozen=True)
class GpuOp:
    """One non-preemptible unit of GPU work submitted by the single GPU owner."""

    kind: OpKind
    profile_key: ProfileKey
    job_id: str | None = None
    cluster: str | None = None
    step_index: int | None = None
    charge_budget: bool = True
    predicted_memory_bytes: int | None = None


@dataclass
class HardwareSnapshot:
    monotonic_ns: int
    next_inference_release_ns: int | None
    gpu_busy: bool
    ready_inference_count: int
    memory_available_bytes: int | None
    memory_used_bytes: int | None
    temperature_c: float | None
    power_mw: float | None
    telemetry_valid: bool


@dataclass
class AdmissionDecision:
    admitted: bool
    reason: str
    reserved_runtime_ms: float
    available_slack_ms: float
    predicted_memory_bytes: int | None


@dataclass
class SampleMeta:
    sample_id: str
    task_id: str
    cluster_id: str
    source_policy_version: int
    source_promotions: int
    is_student_on_policy: bool
    obs_timestamp_ns: int
    partition: str                       # train | probe | eval
    teacher_label_status: str = "pending"  # pending | valid | invalid
    teacher_request_id: str | None = None
    teacher_response_latency_ms: float | None = None
    student_uncertainty: float | None = None
    error: float | None = None           # teacher/student disagreement observed at label time
    use_count: int = 0
    label_seq: int = -1


@dataclass
class BatchSelection:
    sample_ids: list[str]
    samples: list[SampleMeta]
    requested_strategy: str
    effective_distribution: dict[str, float]
    fallback_used: bool
    underfilled: bool


@dataclass
class TrainStepResult:
    job_id: str
    step_index: int
    gpu_ms: float
    loss: float
    grads_finite: bool
    peak_memory_bytes: int | None
    batch_composition: dict[str, float] = field(default_factory=dict)


@dataclass
class TrainingOutcome:
    job_id: str
    policy_version_before: int
    policy_version_after: int
    completed_steps: int
    actual_gpu_ms: float
    actual_wall_ms: float
    actual_energy_mj: float | None
    probe_loss_before: dict[str, float] | None
    probe_loss_after: dict[str, float] | None
    probe_version_valid: bool
    status: str
    lineage: int = 0
    probe_gpu_ms: float = 0.0
    batch_composition: dict[str, float] = field(default_factory=dict)


class TrainingFailure(RuntimeError):
    """Raised by an executor for OOM / corruption. Never masked by the runtime."""


class PlannerError(RuntimeError):
    """Planner produced an invalid decision (NaN score, exception)."""


# ---------------------------------------------------------------- adapter protocols
class StudentInferenceAdapter(Protocol):
    def infer(self, observation: object) -> object: ...


class StudentTrainerAdapter(Protocol):
    def prepare_batch(self, candidate: CandidateTrainingJob, selection: BatchSelection) -> object: ...
    def train_one_step(self, prepared_batch: object) -> float: ...


class ProbeAdapter(Protocol):
    def evaluate(self, policy_version: int, cluster: str) -> float: ...


class TelemetryAdapter(Protocol):
    def sample(self) -> HardwareSnapshot: ...


class ValueEstimator(Protocol):
    def predict(self, job: CandidateTrainingJob, context: Any) -> Any: ...
    def update(self, outcome: TrainingOutcome, job: CandidateTrainingJob,
               deltas: dict[str, float]) -> None: ...


class GpuExecutor(Protocol):
    """The single GPU owner. Every call must return only after the device work is complete."""

    def run_inference(self, request: InferenceRequest) -> tuple[object, float]: ...
    def run_train_step(self, job: CandidateTrainingJob, batch: BatchSelection,
                       step_index: int) -> TrainStepResult: ...
    def run_probe(self, cluster: str) -> tuple[float, float]: ...
    def promote(self) -> float: ...
    def rollback(self) -> float: ...
    def profile_op(self, key: ProfileKey, n: int) -> list[float]: ...
    def predicted_memory_bytes(self, key: ProfileKey) -> int | None: ...


class Driver(Protocol):
    """Source of inference releases and teacher labels (mock workload or live robot/sim)."""

    def poll(self, now_ns: int) -> tuple[list[InferenceRequest], list[tuple[str, bool, float, float | None]]]: ...
    def next_event_ns(self, now_ns: int) -> int | None: ...
    def predicted_next_release_ns(self, now_ns: int) -> int | None: ...
    def on_inference_completed(self, request: InferenceRequest, result: InferenceResult) -> None: ...
    def finished(self, now_ns: int) -> bool: ...
