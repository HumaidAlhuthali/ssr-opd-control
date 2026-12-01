"""Check exact tails, conservative boundary intervals and missing-case rejection."""

import pytest

from ssr_opd.paired_evaluation import (
    compare_cases,
    exact_binomial_interval,
    holm_adjust,
    paired_counts,
)


def test_exact_mcnemar_uses_only_discordant_pairs():
    assert paired_counts(6, 0, 75)["p_one_sided"] == 1/64
    assert paired_counts(6, 0, 10)["p_one_sided"] == 1/64
    assert paired_counts(0, 0, 75)["p_one_sided"] == 1
    assert paired_counts(0, 6, 75)["p_one_sided"] == 1
    assert paired_counts(3, 3, 75)["p_one_sided"] == 42/64


def test_exact_intervals_keep_uncertainty_at_zero_or_perfect_success():
    lo, hi = exact_binomial_interval(0, 75)
    assert lo == 0
    assert hi == pytest.approx(1-.025**(1/75))
    assert exact_binomial_interval(75, 75) == pytest.approx((1-hi, 1))
    interval = paired_counts(0, 0, 75)["difference_interval95"]
    assert interval[0] < 0 < interval[1]


def test_holm_two_primary_tests_preserves_input_order():
    assert holm_adjust([.03, .01]) == pytest.approx([.03, .02])
    assert holm_adjust([.04, .03]) == pytest.approx([.06, .06])


def row(trial, success):
    return dict(suite="libero_object", task_id=1, trial_id=trial, success=success,
                complete=True, teacher_macros=0, native_step_limit=280,
                native_steps=100 if success else 280)


def test_pairing_is_by_case_not_result_order_and_requires_all_failures():
    cases = [("libero_object", 1, n) for n in range(3)]
    a, b = [row(2, False), row(0, True), row(1, True)], [row(0, False), row(1, True), row(2, True)]
    result = compare_cases(a, b, cases)
    assert result["improved_cases"] == [cases[0]]
    assert result["regressed_cases"] == [cases[2]]
    with pytest.raises(ValueError, match="every declared case"):
        compare_cases(a[:2], b, cases)
    with pytest.raises(ValueError, match="Duplicate"):
        compare_cases(a+a[:1], b, cases)
    a[0]["teacher_macros"] = 1
    with pytest.raises(ValueError, match="unassisted"):
        compare_cases(a, b, cases)
