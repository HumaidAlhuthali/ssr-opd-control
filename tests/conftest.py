from __future__ import annotations

from pathlib import Path

import pytest

from edge_scheduler.budgets import TokenBucket
from edge_scheduler.clock import ms_to_ns
from edge_scheduler.config import ResourceGateConfig, load_config
from edge_scheduler.profiles import RuntimeProfile
from edge_scheduler.resource_gate import CircuitBreaker, ResourceGate
from edge_scheduler.types import GpuOp, HardwareSnapshot, OpKind, ProfileKey

ROOT = Path(__file__).resolve().parents[1]
MB = 1024 * 1024
GB = 1024 * MB
TRAIN_KEY = ProfileKey("train_step", "action_head", "forward_kl", 16)


def mock_cfg(duration_s: float = 30.0, **sections):
    cfg = load_config(ROOT / "configs" / "mock.yaml",
                      {"logging": {"jsonl_path": None, "summary_path": None}})
    cfg.mock.duration_s = duration_s
    for sec, vals in sections.items():
        for k, v in vals.items():
            setattr(getattr(cfg, sec), k, v)
    return cfg


@pytest.fixture
def cfg_factory():
    return mock_cfg


def make_gate(ub_ms: float = 30.0, guard_ms: float = 10.0, rate: float | None = None,
              capacity: float = 1e9, record: bool = True, **gate_cfg):
    cfg = ResourceGateConfig(**gate_cfg)
    prof = RuntimeProfile(quantile_q=0.99, safety_multiplier=1.0, min_samples=1, window=16, recent_max_window=1)
    if record:
        prof.record(TRAIN_KEY, ub_ms)
    bucket = TokenBucket(rate, capacity, 0.0)
    gate = ResourceGate(cfg, guard_ms, prof, bucket, CircuitBreaker())
    op = GpuOp(OpKind.TRAIN_STEP, TRAIN_KEY, "j1", predicted_memory_bytes=100 * MB)
    return gate, op


def snap(now_ms: float, next_ms: float | None, **kw) -> HardwareSnapshot:
    base = dict(monotonic_ns=ms_to_ns(now_ms), next_inference_release_ns=None if next_ms is None else ms_to_ns(next_ms),
                gpu_busy=False, ready_inference_count=0, memory_available_bytes=10 * GB,
                memory_used_bytes=1 * GB, temperature_c=50.0, power_mw=None, telemetry_valid=True)
    base.update(kw)
    return HardwareSnapshot(**base)
