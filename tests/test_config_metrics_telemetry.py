import json
import math

import pytest

from conftest import ROOT
from edge_scheduler.config import ConfigError, apply_dotted_overrides, load_config
from edge_scheduler.metrics import EventLogger, latency_summary, load_events, spearman
from edge_scheduler.profiles import RuntimeProfile, quantile
from edge_scheduler.telemetry import parse_tegrastats
from edge_scheduler.types import ProfileKey


def test_shipped_configs_validate():
    for name in ("mock.yaml", "gpu.yaml", "jetson_thor.yaml"):
        load_config(ROOT / "configs" / name)


def test_config_rejects_unknown_keys_and_bad_values():
    with pytest.raises(ConfigError):
        load_config(overrides={"runtime": {"action_period_msec": 10}})
    with pytest.raises(ConfigError):
        load_config(overrides={"runtime": {"action_period_ms": 50, "action_deadline_ms": 80}})
    with pytest.raises(ConfigError):
        load_config(overrides={"student_training": {"recent_replay_ratio": 1.5}})
    cfg = apply_dotted_overrides(load_config(), ["value_planner.ema_rate=0.3", "mock.duration_s=5"])
    assert cfg.value_planner.ema_rate == 0.3 and cfg.mock.duration_s == 5


def test_event_logger_jsonl_and_digest(tmp_path):
    a = EventLogger("r", 0, "dev", tmp_path / "a.jsonl")
    b = EventLogger("r", 0, "dev", None, wall_time=True)
    for lg in (a, b):
        lg.emit("x", 1, 2, value=float("nan"), nested={"k": math.inf})
    a.close()
    rec = load_events(tmp_path / "a.jsonl")[0]
    assert rec["value"] is None and rec["nested"]["k"] is None
    assert a.digest() == b.digest()  # wall-clock field excluded from the determinism hash


def test_latency_and_rank_stats():
    s = latency_summary([float(i) for i in range(1, 101)])
    assert s["p50"] == pytest.approx(50.5) and s["max"] == 100
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2], [1, 2]) is None


def test_profile_bounds_cold_start_and_json(tmp_path):
    key = ProfileKey("train_step", "action_head", "forward_kl", 8)
    prof = RuntimeProfile(0.99, 1.3, min_samples=5, window=10, recent_max_window=2)
    for x in (10, 10, 10, 10):
        prof.record(key, x)
    assert prof.upper_bound_ms(key) is None            # cold start: no bound
    prof.record(key, 10)
    assert prof.upper_bound_ms(key) == pytest.approx(13.0)
    prof.record(key, 40)                                # sudden slowdown: recent max dominates
    assert prof.upper_bound_ms(key) >= 40
    with pytest.raises(ValueError):
        prof.record(key, float("nan"))
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"meta": {"x": 1}, "ops": [{"kind": "train_step", "component": "action_head",
                                                        "objective": "forward_kl", "batch_size": 8,
                                                        "samples_ms": [1.0] * 30}]}))
    fresh = RuntimeProfile(min_samples=20)
    assert fresh.load_json(p) == {"x": 1} and fresh.count(key) == 30
    assert quantile([1.0, 2.0, 3.0], 0.5) == 2.0


def test_tegrastats_parser_uses_total_input_rail_and_flags_missing():
    line = ("RAM 14230/62841MB (lfb 2x4MB) SWAP 0/31420MB CPU [3%@1728,1%@1728] GR3D_FREQ 45% "
            "cpu@48.5C gpu@51.2C VDD_GPU_SOC 3200mW/3200mW VDD_CPU_CV 800mW/800mW VDD_IN 9800mW/9700mW")
    r = parse_tegrastats(line)
    assert r.valid and r.temperature_c == 51.2 and r.power_mw == 9800.0
    assert r.memory_total_bytes == 62841 * 1024 * 1024
    bad = parse_tegrastats("garbage")
    assert not bad.valid and bad.power_mw is None and bad.temperature_c is None
