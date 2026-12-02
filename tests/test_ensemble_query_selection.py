import importlib.util
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"))
spec = importlib.util.spec_from_file_location(
    "ensemble_query_selection", Path(__file__).parents[1]/"scripts/ensemble_query_selection.py")
selection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selection)


class DistributionHead:
    def __init__(self, mean, scale):
        self.mean, self.scale = mean, scale

    def eval(self):
        return self

    def parameters_for(self, x):
        return (torch.zeros(len(x), 3), torch.zeros(len(x), 3, 1),
                torch.full((len(x), 3, 1, 6), float(self.mean)),
                torch.full((len(x), 3, 1, 6), float(self.scale)))


def test_epistemic_excludes_within_head_noise():
    x = torch.zeros(2, 1)
    same_mean = [DistributionHead(1, s) for s in (1, 2, 3, 4, 5)]
    scores = selection.ensemble_scores(same_mean, x)
    assert scores["epistemic_score"] == [0, 0]
    assert scores["within_head_xyz_variance_cm2"][0][0] > 1000
    different_mean = [DistributionHead(m, .05) for m in (0, 1, 2, 3, 4)]
    scores = selection.ensemble_scores(different_mean, x)
    assert scores["epistemic_score"] == pytest.approx([2.5, 2.5])
    assert scores["epistemic_xyz_variance_cm2"][0] == pytest.approx([1000]*3)


def test_phase_coverage_and_stuck_duplicates():
    rows = [dict(turn=f"turn-{i:03d}", native_steps=i*10, xyz_cm=[i, 0, 0],
                 gripper_width_cm=1, phase=p, epistemic_score=score)
            for i, (p, score) in enumerate(zip(
                ["approach", "pre-descent", "pre-close", "post-close", "post-close"],
                [1, 2, 3, 4, 99], strict=True))]
    selected = selection.select_diverse(rows)
    assert {r["phase"] for r in selected} == {
        "approach", "pre-descent", "pre-close", "post-close"}
    assert selected[-1]["epistemic_score"] == 99
    rows[-2]["xyz_cm"] = rows[-1]["xyz_cm"]
    assert len(selection.select_diverse(rows, 5)) == 4


def test_phases_are_action_based_without_object_state():
    actions = [dict(arm={"z": z}, gripper={"width": g})
               for z, g in [(0, 1), (0, 1), (-8, 1), (0, -1), (8, -1)]]
    assert selection.phases(actions) == [
        "approach", "pre-descent", "pre-descent", "pre-close", "post-close"]
