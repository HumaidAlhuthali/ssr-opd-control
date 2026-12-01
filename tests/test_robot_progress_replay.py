"""A knocked object is not a grasp/lift; missing grasp stays explicitly missing."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "robot_progress", Path(__file__).parents[1]/"scripts/robot_progress_replay.py")
progress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(progress)


def frames(grasp, height):
    return [dict(object_position_m=[0, 0, z], basket_position_m=[.2, 0, 0],
                 eef_position_m=[.01, 0, z+.03], bilateral_contact=g)
            for g, z in zip(grasp, height, strict=True)]


def test_lift_requires_bilateral_grasp_and_sustained_height():
    data = frames([False]*8, [0]+[.1]*7)
    result = progress.summarize(data, (1, 3), False)
    assert result["max_object_lift_cm"] == 10
    assert not result["sustained_lift_achieved"]
    assert result["min_held_object_basket_xy_cm"] is None
    assert result["first_close"]["before_xy_gap_cm"] == 1
    assert result["first_close"]["before_abs_z_gap_cm"] == pytest.approx(3)
    data = frames([False]+[True]*7, [0]+[.1]*7)
    assert progress.summarize(data, None, False)["sustained_lift_achieved"]


def test_partial_progress_does_not_replace_native_success():
    data = frames([False]+[True]*6, [0]+[.03]*6)
    result = progress.summarize(data, None, False)
    assert result["sustained_lift_achieved"]
    assert result["native_success"] is False
    assert result["first_close"] is None
    assert progress.longest_run([True, True, False, True]) == 2
