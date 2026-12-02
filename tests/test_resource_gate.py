"""Spec tests 2 (deadline calc), 4 (no unprofiled), 5 (memory), 14 (telemetry), worked example 4.3."""
from conftest import GB, MB, make_gate, snap


def test_worked_admission_example_admits_at_50ms():
    gate, op = make_gate(ub_ms=30.0, guard_ms=10.0)
    d = gate.admit_atomic_step(op, snap(50, 100))
    assert d.admitted and d.reason == "ok"
    assert d.reserved_runtime_ms == 30.0
    assert abs(d.available_slack_ms - 40.0) < 1e-9


def test_worked_admission_example_denies_at_65ms():
    gate, op = make_gate(ub_ms=30.0, guard_ms=10.0)
    d = gate.admit_atomic_step(op, snap(65, 100))
    assert not d.admitted and d.reason == "insufficient_slack"


def test_exact_boundary_is_rejected():
    # now + ub + guard == next release  ->  "reaches" the release -> reject (strict, conservative)
    gate, op = make_gate(ub_ms=30.0, guard_ms=10.0)
    assert not gate.admit_atomic_step(op, snap(60, 100)).admitted
    assert gate.admit_atomic_step(op, snap(59.999, 100)).admitted


def test_nanosecond_to_ms_conversion():
    gate, _ = make_gate()
    s = snap(0, 0)
    s.monotonic_ns, s.next_inference_release_ns = 1_000, 61_001_000  # 61 ms apart in ns
    assert abs(gate.slack_ms(s) - 51.0) < 1e-9


def test_no_next_release_denied_unless_idle_interval_allowed():
    gate, op = make_gate()
    assert gate.admit_atomic_step(op, snap(0, None)).reason == "no_release_bound"
    gate.allow_without_release_bound = True
    assert gate.admit_atomic_step(op, snap(0, None)).admitted


def test_ready_inference_always_wins():
    gate, op = make_gate(ub_ms=1.0)
    d = gate.admit_atomic_step(op, snap(0, 1000, ready_inference_count=1))
    assert not d.admitted and d.reason == "inference_pending"


def test_gpu_busy_denied():
    gate, op = make_gate(ub_ms=1.0)
    assert gate.admit_atomic_step(op, snap(0, 1000, gpu_busy=True)).reason == "gpu_busy"


def test_unprofiled_op_never_admitted_live():
    gate, op = make_gate(record=False)
    d = gate.admit_atomic_step(op, snap(0, 10_000))
    assert not d.admitted and d.reason == "unprofiled"


def test_memory_projection_enforced():
    gate, op = make_gate(gpu_memory_reserved_headroom_mb=1024)
    tight = snap(0, 1000, memory_available_bytes=1 * GB + 50 * MB)  # < 100MB op + 1GB headroom
    assert gate.admit_atomic_step(op, tight).reason == "memory"
    assert gate.admit_atomic_step(op, snap(0, 1000, memory_available_bytes=2 * GB)).admitted


def test_missing_memory_telemetry_is_not_zero():
    gate, op = make_gate()
    d = gate.admit_atomic_step(op, snap(0, 1000, memory_available_bytes=None))
    assert d.reason == "memory_telemetry_missing"


def test_invalid_telemetry_denied_by_default_and_configurable():
    gate, op = make_gate()
    assert gate.admit_atomic_step(op, snap(0, 1000, telemetry_valid=False)).reason == "telemetry_invalid"
    gate2, op2 = make_gate(on_invalid_telemetry="ignore")
    assert gate2.admit_atomic_step(op2, snap(0, 1000, telemetry_valid=False)).admitted


def test_missing_temperature_with_thermal_cutoff_is_not_zero():
    gate, op = make_gate(thermal_cutoff_c=80.0)
    assert gate.admit_atomic_step(op, snap(0, 1000, temperature_c=None)).reason == "temperature_unavailable"
    assert gate.admit_atomic_step(op, snap(0, 1000, temperature_c=float("nan"))).reason == "temperature_unavailable"


def test_thermal_cutoff_trips_breaker():
    gate, op = make_gate(thermal_cutoff_c=80.0, thermal_cooldown_s=5.0)
    assert gate.admit_atomic_step(op, snap(0, 1000, temperature_c=85.0)).reason == "thermal_cutoff"
    assert gate.admit_atomic_step(op, snap(1, 1000, temperature_c=50.0)).reason.startswith("circuit_open")
    assert gate.admit_atomic_step(op, snap(6000, 7000, temperature_c=50.0)).admitted


def test_budget_tokens_required():
    gate, op = make_gate(ub_ms=30.0, rate=0.0, capacity=20.0)
    assert gate.admit_atomic_step(op, snap(0, 1000)).reason == "budget"


def test_latched_breaker_blocks_training():
    gate, op = make_gate()
    gate.breaker.trip("training_failure:oom", 0, None)
    d = gate.admit_atomic_step(op, snap(10_000, 20_000))
    assert not d.admitted and d.reason.startswith("circuit_open")
