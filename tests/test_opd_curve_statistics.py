import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"))
spec = importlib.util.spec_from_file_location(
    "summarize_opd_curves", Path(__file__).parents[1]/"scripts/summarize_opd_curves.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def test_exact_paired_test_counts_regressions_and_does_not_treat_ties_as_trials():
    before = {i:i < 5 for i in range(20)}
    after = {i:i < 9 and i != 0 for i in range(20)}
    result = stats.mcnemar(after, before)
    assert result["gained"] == 4 and result["lost"] == 1
    assert result["exact_one_sided_p"] == pytest.approx(6/32)
    assert stats.mcnemar(before, before)["exact_one_sided_p"] == 1
    with pytest.raises(ValueError, match="identical"):
        stats.mcnemar({1:True}, {2:False})


def test_wilson_boundary_and_prespecified_holm_family():
    assert stats.wilson(0, 20) == pytest.approx([0, .161125158])
    assert stats.wilson(20, 20) == pytest.approx([.838874842, 1])
    assert stats.holm([.0001, .02, 1.]) == pytest.approx([.0032, .62, 1.])
