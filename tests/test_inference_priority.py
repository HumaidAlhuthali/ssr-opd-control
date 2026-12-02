"""Spec test 1: ready inference always wins against planned training."""
from conftest import make_gate, mock_cfg, snap
from edge_scheduler.mock_system import build_mock_runtime
from edge_scheduler.types import InferenceRequest


def test_gate_denies_any_training_when_inference_ready():
    gate, op = make_gate(ub_ms=0.001)
    for ready in (1, 2):
        assert gate.admit_atomic_step(op, snap(0, 10_000, ready_inference_count=ready)).reason == "inference_pending"


def test_runtime_runs_ready_inference_before_resuming_job():
    rt = build_mock_runtime(mock_cfg(10.0), "idle_only", 0, keep_events=True)
    while rt.training.current is None or rt.training.current.phase != "train":
        rt.step()
    steps_before = rt.train_steps
    now = rt.clock.now_ns()
    rt.submit_inference(InferenceRequest("urgent", now, now + 80_000_000, {"cluster": "A", "index": 1}))
    rt.step()
    last = [e for e in rt.log.events if e["event"] in ("inference_completed", "training_step_completed")][-1]
    assert last["event"] == "inference_completed" and last["request_id"] == "urgent"
    assert rt.train_steps == steps_before


def test_no_training_admitted_while_inference_queued_over_full_run():
    rt = build_mock_runtime(mock_cfg(30.0), "idle_only", 0, keep_events=True)
    rt.run()
    admitted = [e for e in rt.log.events if e["event"] == "admission" and e["allowed"]]
    assert admitted and all(e["reason"] == "ok" for e in admitted)
    # every completed inference waited at most for one in-flight atomic op (never a whole job)
    max_step_ms = max(e["gpu_ms"] for e in rt.log.events if e["event"] in ("training_step_completed", "probe_evaluation")
                      and "gpu_ms" in e)
    waits = [e["queue_wait_ms"] for e in rt.log.events if e["event"] == "inference_completed"]
    assert max(waits) <= max_step_ms + 1e-6
    assert rt.n_missed == 0
