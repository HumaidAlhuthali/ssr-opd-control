"""Opt-in real MuJoCo tests: SSR_RUN_ROBOTICS=1 uv run pytest -q this_file."""

import os
from pathlib import Path

import numpy as np
import pytest

from ssr_opd.pear import PearLibero

pytestmark = pytest.mark.skipif(
    os.environ.get("SSR_RUN_ROBOTICS") != "1",
    reason="Requires the isolated LIBERO simulator installation",
)


def test_real_robot_motion_and_persistent_replay_agree():
    root = Path(__file__).resolve().parents[1]
    args = (str(root / "external/pear"), str(root / ".venv-sim/bin/python"))
    observations = []
    for backend in ("persistent", "replay"):
        env = PearLibero(*args, backend=backend)
        try:
            before = env.reset(0)
            assert len(before.context["images"]) == 2
            after, done, success = env.step(np.array([0, 0, 0.1, 0, 0, 0, 0]))
            assert after.context["state"]["arm"]["z"] > before.context["state"]["arm"]["z"] + 1
            assert after.context["images"][0] != before.context["images"][0]
            assert not done and not success
            observations.append(after.context["state"]["arm"])
        finally:
            env.close()
    np.testing.assert_allclose(
        list(observations[0].values()), list(observations[1].values()), atol=0.2, rtol=0
    )


def test_native_horizon_ends_even_for_short_noop_macro_commands():
    root = Path(__file__).resolve().parents[1]
    env = PearLibero(str(root / "external/pear"), str(root / ".venv-sim/bin/python"))
    try:
        observation = env.reset(0)
        assert observation.context["native_steps"] == 0
        assert observation.context["native_step_limit"] == 220
        previous = 0
        for _ in range(220):
            observation, done, success = env.step(np.zeros(7))
            current = observation.context["native_steps"]
            assert previous < current <= 220
            previous = current
            if done:
                break
        assert done and not success
        assert observation.context["native_steps"] == 220
    finally:
        env.close()


def test_real_gripper_open_close_and_exact_hold_preserve_measured_gap():
    """Exercise the discontinuous native contract, not just action-array shapes."""
    root = Path(__file__).resolve().parents[1]
    env = PearLibero(str(root / "external/pear"), str(root / ".venv-sim/bin/python"))
    try:
        obs = env.reset(0)
        assert obs.context["state"]["gripper"]["width"] > 6
        gaps = []
        for command in (0, -1, 0, 1, 0):
            previous_command = obs.context["gripper_command"]
            action = np.zeros(7, dtype=np.float32)
            action[-1] = command
            obs, done, _ = env.step(action)
            assert not done
            gaps.append(obs.context["state"]["gripper"]["width"])
            if command == 0:
                assert obs.context["gripper_command"] == previous_command
            else:
                assert obs.context["gripper_command"] == command
        assert gaps[0] > 6  # Hold an open gripper open.
        assert gaps[1] < 1 and gaps[2] < 1  # Close, then retain the closed command.
        assert gaps[3] > 6 and gaps[4] > 6  # Open, then retain the open command.
    finally:
        env.close()


def test_native_progress_observer_preserves_pixels_and_physics():
    root = Path(__file__).resolve().parents[1]
    boundaries = []
    for progress in (None, "task_object"):
        env = PearLibero(str(root/"external/pear"), str(root/".venv-sim/bin/python"),
            suite="libero_object", task_id=0, action_contract="upstream", progress_target=progress)
        try:
            obs = env.reset(2)
            case = []
            for command in (0, -1, 1):
                action = np.array([0, 0, .1, 0, 0, 0, command], dtype=np.float32)
                obs, _, _ = env.step(action)
                case.append({k:obs.context[k] for k in (
                    "images", "state", "native_steps", "gripper_command")})
            boundaries.append(case)
            if progress:
                assert env.evaluation_metrics["native_frames"] == obs.context["native_steps"] + 1
                assert env.evaluation_metrics["first_close"] is not None
                assert "evaluation_metrics" not in obs.context
        finally:
            env.close()
    assert boundaries[0] == boundaries[1]
