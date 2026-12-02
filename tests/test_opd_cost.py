import json
import random

from edge_scheduler.config import CostModelConfig
from edge_scheduler.opd_cost import EmpiricalCostModel, OPDCostModel
from edge_scheduler.types import ProfileKey


def k(obj, b):
    return ProfileKey("train_step", "action_head", obj, b)


def test_objective_cost_structure():
    cm = OPDCostModel(CostModelConfig())
    fk, rk, dg = (cm.nominal_ms(k(o, 16)) for o in ("forward_kl", "reverse_kl", "dagger_mse"))
    assert fk > rk > dg                                     # K teacher samples cost more locally
    assert cm.teacher_latency_nominal_ms("reverse_kl") < cm.teacher_latency_nominal_ms("dagger_mse") \
        < cm.teacher_latency_nominal_ms("forward_kl")       # scoring < 1 generation < K generations
    logits = OPDCostModel(CostModelConfig(forward_kl_mode="logits"))
    assert logits.nominal_ms(k("forward_kl", 16)) < fk
    assert logits.teacher_latency_nominal_ms("forward_kl") < cm.teacher_latency_nominal_ms("forward_kl")
    extra = OPDCostModel(CostModelConfig(reverse_kl_extra_student_samples=2))
    assert extra.nominal_ms(k("reverse_kl", 16)) > rk
    assert cm.nominal_ms(k("forward_kl", 16)) > cm.nominal_ms(k("forward_kl", 8))


def test_device_scaling_and_sampling():
    fast = OPDCostModel(CostModelConfig(device="rtx5090"))
    slow = OPDCostModel(CostModelConfig(device="jetson_agx_orin"))
    assert slow.nominal_ms(k("forward_kl", 8)) > fast.nominal_ms(k("forward_kl", 8))
    rng = random.Random(0)
    xs = sorted(fast.sample_ms(k("forward_kl", 8), rng) for _ in range(2000))
    assert abs(xs[1000] / fast.nominal_ms(k("forward_kl", 8)) - 1) < 0.02  # nominal is the median


def test_empirical_model_resamples_profile_and_falls_back(tmp_path):
    p = tmp_path / "profile.json"
    p.write_text(json.dumps({"meta": {"target_device_valid": True},
                             "ops": [{"kind": "train_step", "component": "action_head", "objective": "forward_kl",
                                      "batch_size": 8, "samples_ms": [5.0, 6.0, 7.0], "peak_mem_bytes": 123}]}))
    cm = EmpiricalCostModel(CostModelConfig(source="profile"), p)
    rng = random.Random(0)
    assert {cm.sample_ms(k("forward_kl", 8), rng) for _ in range(50)} <= {5.0, 6.0, 7.0}
    assert cm.nominal_ms(k("forward_kl", 8)) == 6.0 and cm.memory_bytes(k("forward_kl", 8)) == 123
    cm.nominal_ms(k("reverse_kl", 8))
    assert "train_step/action_head/reverse_kl/b8" in cm.missing
