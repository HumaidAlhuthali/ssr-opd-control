"""Spec tests 4, 5 (OOM), 17 (planner failure), 18 (determinism), 19 (fairness) + smoke."""
import pytest

from conftest import mock_cfg
from edge_scheduler.mock_system import build_mock_runtime
from edge_scheduler.planner import MAIN_COMPARISON


def test_value_aware_smoke_learns_and_meets_deadlines():
    rt = build_mock_runtime(mock_cfg(60.0), "value_aware", 0)
    s = rt.run()
    assert s["inference"]["n"] >= 590 and s["inference"]["miss_fraction"] == 0.0
    assert s["training"]["steps"] > 0 and s["estimator"]["updates"] > 0
    assert s["versions"]["promotions"] > 0
    assert s["eval"]["final_weighted_eval_loss"] < 1.0
    assert s["training"]["budget"]["outstanding"] == 0


def test_identical_seed_is_deterministic_and_seed_matters():
    a = build_mock_runtime(mock_cfg(20.0), "value_aware", 7).run()
    b = build_mock_runtime(mock_cfg(20.0), "value_aware", 7).run()
    c = build_mock_runtime(mock_cfg(20.0), "value_aware", 8).run()
    assert a["event_digest"] == b["event_digest"]
    assert a["event_digest"] != c["event_digest"]


def test_no_unprofiled_training_even_if_value_is_high():
    cfg = mock_cfg(10.0)
    skip = {f"train_step/action_head/forward_kl/b{b}" for b in (8, 16)}
    for pol in ("value_aware", "idle_only"):
        rt = build_mock_runtime(cfg, pol, 0, keep_events=True, skip_profile_keys=skip)
        s = rt.run()
        assert s["training"]["steps"] == 0
        reasons = {c.get("why_not") for e in rt.log.events if e["event"] == "candidate_scored"
                   for c in e.get("candidates", [])}
        assert "unprofiled" in reasons
        assert s["inference"]["miss_fraction"] == 0.0


def test_injected_oom_disables_training_but_not_inference():
    cfg = mock_cfg(20.0)
    cfg.mock.faults.oom_at_train_step = 5
    rt = build_mock_runtime(cfg, "idle_only", 0)
    s = rt.run()
    assert s["training"]["steps"] == 4
    assert s["training"]["jobs_abandoned"] == {"training_failure": 1}
    assert any(t["reason"].startswith("training_failure") and t["latched"] for t in s["circuit_breaker"])
    assert s["inference"]["n"] >= 199 and s["inference"]["missed"] == 0


@pytest.mark.parametrize("fault", ["planner_crash_at_plan", "nan_score_at_plan"])
def test_planner_failure_disables_training_preserves_inference(fault):
    cfg = mock_cfg(20.0)
    setattr(cfg.mock.faults, fault, 3)
    rt = build_mock_runtime(cfg, "value_aware", 0, keep_events=True)
    s = rt.run()
    trip = [t for t in s["circuit_breaker"] if t["reason"].startswith("planner_failure")]
    assert trip and trip[0]["latched"]
    t_trip = trip[0]["at_ns"]
    assert not [e for e in rt.log.events if e["event"] == "training_step_completed" and e["t_ns"] > t_trip
                and e["job_id"] not in {x["job_id"] for x in rt.log.events if x["event"] == "training_job_started"
                                        and x["t_ns"] < t_trip}]
    assert s["inference"]["missed"] == 0 and s["inference"]["n"] >= 199


def test_baseline_fairness_same_gate_budget_and_teacher_ledger():
    cfg = mock_cfg(60.0)
    g = cfg.resource_gate
    allowed_ms = g.train_burst_ms + g.train_gpu_ms_per_minute * 61.0 / 60.0 + g.max_budget_debt_ms  # +1 s setup slack
    queries = set()
    for pol in MAIN_COMPARISON + ("oracle_value",):
        s = build_mock_runtime(cfg, pol, 3).run()
        spent = s["training"]["budget"]["charged_ms"] - s["training"]["budget"]["overspend_clamped_ms"]
        assert spent <= allowed_ms + 1.0, pol
        assert s["inference"]["miss_fraction"] == 0.0, pol
        queries.add(s["teacher"]["queries"])
    assert len(queries) == 1  # fixed teacher-query policy => identical query counts across schedulers
