"""Exact paired tests and conservative intervals for frozen native policies.

Cases are paired by task and initial state, never by a selected successful video.
These statistics concern fixed checkpoints; they do not estimate training-seed
variation or generalization to task families outside the declared benchmark.
"""

from __future__ import annotations

from math import comb


def _counts(successes, total):
    if (type(successes) is not int or type(total) is not int
            or total < 1 or not 0 <= successes <= total):
        raise ValueError("Expected integer counts with 0 <= successes <= total and total > 0")


def binomial_upper_tail(successes, total, probability):
    if type(total) is not int or total < 0 or type(successes) is not int:
        raise ValueError("Expected nonnegative integer trial count")
    if not 0 <= probability <= 1:
        raise ValueError("Probability must lie in [0,1]")
    if successes <= 0:
        return 1.0
    if successes > total:
        return 0.0
    return min(1.0, sum(comb(total, k) * probability**k * (1-probability)**(total-k)
                        for k in range(successes, total+1)))


def exact_binomial_interval(successes, total, confidence=.95):
    """Two-sided Clopper-Pearson interval by inversion of binomial tails."""
    _counts(successes, total)
    if not 0 < confidence < 1:
        raise ValueError("Confidence must lie strictly between zero and one")
    tail = (1-confidence)/2

    def lower(count):
        if count == 0:
            return 0.0
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = (lo+hi)/2
            if binomial_upper_tail(count, total, mid) < tail:
                lo = mid
            else:
                hi = mid
        return (lo+hi)/2

    return lower(successes), 1-lower(total-successes)


def paired_counts(improved, regressed, total):
    _counts(improved, total)
    _counts(regressed, total)
    if improved + regressed > total:
        raise ValueError("Discordant pairs cannot exceed the case count")
    gain = exact_binomial_interval(improved, total, .975)
    loss = exact_binomial_interval(regressed, total, .975)
    return dict(cases=total, improved=improved, regressed=regressed,
                difference=(improved-regressed)/total,
                difference_interval95=[gain[0]-loss[1], gain[1]-loss[0]],
                interval_method="Bonferroni paired-discordance Clopper-Pearson",
                p_one_sided=binomial_upper_tail(improved, improved+regressed, .5))


def holm_adjust(pvalues):
    if not pvalues or any(not 0 <= p <= 1 for p in pvalues):
        raise ValueError("A nonempty list of valid p-values is required")
    result = [0.0]*len(pvalues)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        previous = max(previous, min(1.0, (len(pvalues)-rank)*pvalues[index]))
        result[index] = previous
    return result


def compare_cases(candidate, control, expected_cases):
    """Require exactly the declared case set in both arms, including failures."""
    expected = set(expected_cases)
    if not expected or len(expected) != len(expected_cases):
        raise ValueError("Expected cases must be nonempty and unique")

    def indexed(rows):
        result = {}
        for row in rows:
            key = (row["suite"], row["task_id"], row["trial_id"])
            if key in result or type(row["success"]) is not bool:
                raise ValueError("Duplicate case or nonboolean native success")
            if (row.get("complete") is not True or row.get("teacher_macros") != 0
                    or row.get("native_step_limit") != 280
                    or (not row["success"] and row.get("native_steps") != 280)):
                raise ValueError("Expected complete unassisted native-horizon outcomes")
            result[key] = row["success"]
        if result.keys() != expected:
            raise ValueError("Both arms must include every declared case and no others")
        return result

    a, b = indexed(candidate), indexed(control)
    improved = sorted(k for k in expected if a[k] and not b[k])
    regressed = sorted(k for k in expected if b[k] and not a[k])
    result = paired_counts(len(improved), len(regressed), len(expected))
    result.update(candidate_successes=sum(a.values()), control_successes=sum(b.values()),
                  candidate_interval95=exact_binomial_interval(sum(a.values()), len(expected)),
                  control_interval95=exact_binomial_interval(sum(b.values()), len(expected)),
                  improved_cases=improved, regressed_cases=regressed)
    return result
