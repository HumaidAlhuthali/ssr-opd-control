"""Spec tests 12 (version attribution) and 13 (promotion safety)."""
import pytest

from conftest import mock_cfg
from edge_scheduler.config import PromotionConfig
from edge_scheduler.mock_system import build_mock_runtime
from edge_scheduler.probes import ProbeSnapshot
from edge_scheduler.versions import PolicyVersionManager, UnsafePromotion

S = {"A": 1.0, "B": 1.0}
W = {"A": 0.5, "B": 0.5}


def test_attribution_requires_same_trajectory():
    vm = PolicyVersionManager()
    before = ProbeSnapshot(0, 0, {"A": 1.0})
    v1 = vm.on_train_step()
    after = ProbeSnapshot(0, v1, {"A": 0.9})
    assert vm.outcome_attributable(0, 0, 1, before, after) == (True, "ok")
    assert not vm.outcome_attributable(0, 5, 1, before, after)[0]               # wrong before version
    assert not vm.outcome_attributable(0, 0, 1, before, ProbeSnapshot(0, 99))[0]  # wrong after version
    vm.rollback(0, 0)                                                            # lineage changes
    assert vm.outcome_attributable(0, 0, 1, before, after)[1] == "lineage_mismatch"


def test_promotion_checks():
    vm = PolicyVersionManager()
    v = vm.on_train_step()
    ref = ProbeSnapshot(0, 0, {"A": 1.0, "B": 1.0})
    cfg = PromotionConfig(max_allowed_old_task_normalized_loss_regression=0.02)
    good = ProbeSnapshot(0, v, {"A": 0.9, "B": 1.01})
    assert vm.check_promotion(good, ref, S, W, cfg, 0).verdict == "promote"
    bad = ProbeSnapshot(0, v, {"A": 0.5, "B": 1.05})
    assert vm.check_promotion(bad, ref, S, W, cfg, 0).verdict == "reject"
    flat = ProbeSnapshot(0, v, {"A": 1.001, "B": 1.0})
    assert vm.check_promotion(flat, ref, S, W, cfg, 0).verdict == "defer"
    nan = ProbeSnapshot(0, v, {"A": float("nan"), "B": 1.0})
    assert vm.check_promotion(nan, ref, S, W, cfg, 0).verdict == "reject"
    assert vm.check_promotion(ProbeSnapshot(0, 0, good.losses), ref, S, W, cfg, 0).reason == "stale_probe"
    vm.rollback(0, cooldown_ns=10)
    assert vm.check_promotion(ProbeSnapshot(vm.shadow_lineage, vm.shadow_version, good.losses),
                              ref, S, W, cfg, 5).reason == "cooldown"


def test_no_swap_during_inference_forward():
    vm = PolicyVersionManager()
    vm.on_train_step()
    vm.inference_in_progress = True
    with pytest.raises(UnsafePromotion):
        vm.promote()
    vm.inference_in_progress = False
    assert vm.promote() == (0, 1)


def test_inference_never_sees_shadow_weights_and_rejection_restores_shadow():
    rt = build_mock_runtime(mock_cfg(15.0), "idle_only", 0)
    sim = rt.executor.sim
    seen = []
    real_infer = rt.executor.run_inference

    def spy(req):
        seen.append((dict(sim.active), dict(sim.shadow)))
        return real_infer(req)

    rt.executor.run_inference = spy
    promotions_active = []
    real_promote = rt.executor.promote

    def spy_promote():
        ms = real_promote()
        promotions_active.append(dict(sim.active))
        return ms

    rt.executor.promote = spy_promote
    rt.run()
    assert rt.train_steps > 0 and rt.versions.promotions > 0
    # active weights only ever change at promotion boundaries
    distinct_active = {tuple(sorted(a.items())) for a, _ in seen}
    assert distinct_active <= {tuple(sorted({c: 0.0 for c in sim.clusters}.items()))} | \
        {tuple(sorted(a.items())) for a in promotions_active}
    # forced rejection rolls the shadow back to the active weights
    sim.shadow = {c: v + 50.0 for c, v in sim.shadow.items()}
    rt.executor.rollback()
    assert sim.shadow == sim.active


def test_rollback_invalidates_in_flight_job():
    rt = build_mock_runtime(mock_cfg(10.0, value_planner={"baseline_requested_steps": 4}), "idle_only", 0,
                            keep_events=True)
    while rt.training.current is None or rt.training.current.completed_steps < 1:
        rt.step()
    rt.executor.rollback()
    rt.versions.rollback(rt.clock.now_ns(), 0)
    jid = rt.training.current.job.job_id
    rt.run()
    statuses = [e["status"] for e in rt.log.events
                if e["event"] == "training_job_completed" and e["job_id"] == jid]
    assert statuses == ["invalidated_by_rollback"]
