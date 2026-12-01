"""Synthetic gradients verify instrumentation, not robotics learning."""
import math

import numpy as np
import pytest

from ssr_opd.policy import Student
from ssr_opd.replay import Example
from ssr_opd.trainer import DistillationTrainer
from ssr_opd.types import TeacherTarget


@pytest.mark.parametrize("separate", [False, True])
def test_rotation_pressure_and_gripper_gradient_are_reported_separately(separate):
    student = Student(
        3, 7, kind="samples", hidden=8, components=2, gripper_mode="categorical",
        mean_initialization="zero", covariance_mode="fixed",
        fixed_action_std=[.25, .25, .25, .001, .001, .001],
        separate_gripper_body=separate,
    )
    target = TeacherTarget("samples", np.array([
        [.1, .2, .3, .4, 0, 0, -1], [.2, .1, .3, .3, 0, 0, -1],
    ], dtype=np.float32))
    example = Example("synthetic", np.ones(3, dtype=np.float32), target, 0, "student", 0)
    trainer = DistillationTrainer(student, .0003)
    loss = trainer.update([example])
    report = trainer.last_diagnostics
    assert trainer.updates == report["update"] == 1
    assert report["loss"] == loss and math.isfinite(loss)
    assert report["preclip_head_gradient_norms"]["arm_mean"] > 1000
    assert report["preclip_head_gradient_norms"]["gripper"] > 0
    assert report["preclip_head_gradient_norms"]["arm_log_scale"] == 0
    assert 0 < report["global_clip_factor"] < .1
    assert report["covariance_mode"] == "fixed"
