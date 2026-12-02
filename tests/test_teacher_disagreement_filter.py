"""The fixed physical-unit filter must not discard masked initialization draws."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location(
    "filter_teacher_disagreement",
    Path(__file__).parents[1]/"scripts/filter_teacher_disagreement.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_physical_gap_sign_semantics_and_masked_draw():
    targets = torch.zeros(5, 2, 7)
    valid = torch.ones(5, 2, dtype=torch.bool)
    targets[0, 1, 0] = .25  # Exactly five cm: retain.
    targets[1, 1, 0] = .251
    targets[2, :, 6] = torch.tensor([.125, -1.])
    targets[3, :, 6] = torch.tensor([.125, 1.])  # Same OPEN semantics.
    targets[4, 1] = float("nan")  # Missing draw never enters the comparison.
    valid[4, 1] = False
    rows = module.disagreement_screen(targets, valid)
    assert [r["keep"] for r in rows] == [True, False, False, True, True]
    assert rows[0]["xyz_gap_cm"] == 5
    assert rows[1]["reasons"] == ["xyz_disagreement_over_5cm"]
    assert rows[2]["gripper_mismatch"]
    assert rows[4]["xyz_gap_cm"] is None


def test_rejects_nonfinite_real_draw():
    targets = torch.zeros(1, 2, 7)
    targets[0, 1, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        module.disagreement_screen(targets, torch.ones(1, 2, dtype=torch.bool))
