"""Spec test 6: reservation/reconciliation never double-charges, leaks, or overspends."""
import random

import pytest

from edge_scheduler.budgets import TokenBucket


def test_reserve_then_refund_unused():
    b = TokenBucket(rate_ms_per_minute=0.0, capacity_ms=100.0, max_debt_ms=10.0)
    r = b.reserve(40.0, 0)
    assert b.available(0) == 60.0
    b.reconcile(r, 25.0, 0)
    assert b.available(0) == 75.0
    assert b.total_charged_ms == 25.0 and not b.outstanding


def test_double_reconcile_rejected():
    b = TokenBucket(0.0, 100.0, 0.0)
    r = b.reserve(10.0, 0)
    b.reconcile(r, 10.0, 0)
    with pytest.raises(ValueError):
        b.reconcile(r, 10.0, 0)


def test_overspend_is_bounded_and_recorded():
    b = TokenBucket(0.0, 50.0, max_debt_ms=5.0)
    r = b.reserve(50.0, 0)
    b.reconcile(r, 80.0, 0)  # actual far above reservation
    assert b.tokens == -5.0
    assert b.overspend_clamped_ms == pytest.approx(25.0)
    assert not b.can_reserve(1.0, 0)


def test_refill_by_monotonic_time_and_capped():
    b = TokenBucket(rate_ms_per_minute=6000.0, capacity_ms=300.0, max_debt_ms=0.0)  # 0.1 ms per ms
    r = b.reserve(300.0, 0)
    b.reconcile(r, 300.0, 0)
    assert b.available(1_000_000_000) == pytest.approx(100.0)       # +1 s
    assert b.available(100_000_000_000) == pytest.approx(300.0)     # capped at capacity
    assert b.time_until_available_ns(400.0, 0) is None              # can never fit
    b2 = TokenBucket(6000.0, 300.0, 0.0)
    b2.reconcile(b2.reserve(300.0, 0), 300.0, 0)
    assert b2.time_until_available_ns(50.0, 0) == pytest.approx(500_000_000, rel=1e-6)


def test_failed_op_charges_actual_only():
    b = TokenBucket(0.0, 100.0, 0.0)
    r = b.reserve(40.0, 0)
    b.reconcile_failed(r, 10.0, 0)
    assert b.available(0) == 90.0 and b.total_charged_ms == 10.0


def test_unlimited_bucket():
    b = TokenBucket(None, 1.0, 0.0)
    r = b.reserve(1e9, 0)
    b.reconcile(r, 5.0, 0)
    assert b.can_reserve(1e12, 0) and b.total_charged_ms == 5.0


def test_randomized_window_accounting_invariants():
    rng = random.Random(0)
    rate, cap, debt = 12_000.0, 300.0, 50.0
    b = TokenBucket(rate, cap, debt)
    t, actual_sum = 0, 0.0
    for _ in range(5000):
        t += rng.randint(0, 50_000_000)
        amt = rng.uniform(1, 80)
        r = b.reserve(amt, t)
        if r is None:
            continue
        actual = amt * rng.uniform(0.3, 1.4)
        t += int(actual * 1e6)
        b.reconcile(r, actual, t)
        actual_sum += actual
        assert -debt - 1e-9 <= b.tokens <= cap + 1e-9
    assert b.total_charged_ms == pytest.approx(actual_sum)
    assert not b.outstanding
    allowed = cap + rate * t / 60e9 + debt
    assert b.total_charged_ms - b.overspend_clamped_ms <= allowed + 1e-6
