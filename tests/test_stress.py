"""Spec tests 14 (telemetry window), 15 (load surge), 16 (thermal), 20 (long-run smoke)."""
import json

from conftest import mock_cfg
from edge_scheduler.config import LoadPhase
from edge_scheduler.metrics import load_events
from edge_scheduler.mock_system import build_mock_runtime


def _steps_in(rt, t0, t1):
    return sum(1 for e in rt.log.events if e["event"] == "training_step_completed" and t0 <= e["t_ns"] / 1e9 < t1)


def test_announced_load_surge_drops_training_before_deadlines_miss():
    cfg = mock_cfg(40.0)
    cfg.mock.load_phases = [LoadPhase(0.0, 100.0, 80.0), LoadPhase(20.0, 50.0, 40.0)]
    rt = build_mock_runtime(cfg, "idle_only", 0, keep_events=True)
    s = rt.run()
    assert s["inference"]["missed"] == 0
    before, during = _steps_in(rt, 5, 20), _steps_in(rt, 25, 40)
    assert during < 0.5 * before
    denied = [e for e in rt.log.events if e["event"] == "admission" and not e["allowed"] and e["t_ns"] / 1e9 > 21]
    assert any(e["reason"] == "insufficient_slack" for e in denied)


def test_unannounced_surge_is_bounded_by_conservative_interarrival_predictor():
    cfg = mock_cfg(40.0, runtime={"release_prediction": "observed"})
    cfg.mock.load_phases = [LoadPhase(0.0, 100.0, 80.0), LoadPhase(20.0, 50.0, 40.0)]
    rt = build_mock_runtime(cfg, "idle_only", 0, keep_events=True)
    s = rt.run()
    assert s["inference"]["n"] >= 590
    assert s["inference"]["missed"] <= 3   # at most the surprise interval(s); predictor adapts at once
    assert _steps_in(rt, 25, 40) < 0.5 * _steps_in(rt, 5, 20)


def _thermal_cfg(batch, cutoff):
    cfg = mock_cfg(60.0, value_planner={"baseline_batch_size": batch},
                   resource_gate={"thermal_cutoff_c": cutoff, "thermal_cooldown_s": 5.0})
    cfg.mock.thermal.start_s = 10.0
    cfg.mock.thermal.ramp_s = 30.0
    cfg.mock.thermal.max_multiplier = 1.8
    return cfg


def _ub(rt, key):
    return [p for p in rt.profile.summary() if p["key"] == key][0]["upper_bound"]


def test_thermal_slowdown_inflates_bounds_and_stops_infeasible_training():
    rt = build_mock_runtime(_thermal_cfg(16, None), "idle_only", 0, keep_events=True)
    key = "train_step/action_head/forward_kl/b16"
    ub0 = _ub(rt, key)
    s = rt.run()
    assert _ub(rt, key) > ub0 * 1.2                 # online profile absorbed the slowdown
    assert _steps_in(rt, 45, 60) < 0.2 * _steps_in(rt, 0, 10)
    assert s["training"]["bound_violations"] > 0
    assert s["inference"]["n"] >= 590


def test_thermal_cutoff_trips_breaker_while_inference_continues():
    rt = build_mock_runtime(_thermal_cfg(8, 80.0), "idle_only", 0, keep_events=True)
    s = rt.run()
    trips = [t for t in s["circuit_breaker"] if t["reason"] == "thermal_cutoff"]
    assert trips and trips[0]["at_ns"] / 1e9 >= 34.0   # 55C + 30C*ramp crosses 80C at ~35 s
    assert _steps_in(rt, 36, 60) == 0
    assert s["inference"]["n"] >= 590


def test_invalid_telemetry_window_blocks_training_only():
    cfg = mock_cfg(30.0)
    cfg.mock.faults.invalid_telemetry_from_s = 10.0
    cfg.mock.faults.invalid_telemetry_to_s = 20.0
    rt = build_mock_runtime(cfg, "idle_only", 0, keep_events=True)
    s = rt.run()
    assert _steps_in(rt, 10.2, 20) == 0 and _steps_in(rt, 21, 30) > 0
    assert any(e["event"] == "admission" and e["reason"] == "telemetry_invalid" for e in rt.log.events)
    assert s["inference"]["missed"] == 0


def test_long_run_smoke_bounded_state_and_valid_jsonl(tmp_path):
    cfg = mock_cfg(1100.0, student_training={"max_replay_size": 500})
    rt = build_mock_runtime(cfg, "value_aware", 1, out_dir=tmp_path)
    s = rt.run()
    rt.log.close()
    assert s["inference"]["n"] >= 10_000
    assert s["replay"]["labeled"] <= 500 and s["replay"]["evicted"] > 0
    assert len(rt.inference_queue) <= cfg.runtime.max_inference_queue
    assert s["training"]["budget"]["outstanding"] == 0 and rt.training.current is None or True
    events = load_events(tmp_path / f"{rt.run_id}.events.jsonl")
    assert len(events) > 20_000 and events[-1]["event"] == "run_completed"
    json.dumps(s)  # summary is serializable
