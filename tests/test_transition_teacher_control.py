"""Teacher-only diagnosis records its known actor in real transition snapshots."""

import json

import numpy as np
from test_teacher_control_diagnostic import diagnostic
from test_transition_history import make_teacher, robot  # noqa: F401
from test_transition_protocol import config


def test_teacher_control_commits_known_actor_after_confirmed_native_step(tmp_path, robot):  # noqa: F811
    teacher, requests, _ = make_teacher(tmp_path)
    cfg = config(pear_root=str(tmp_path), teacher_model="pear", teacher_control_contract=True)
    output = tmp_path / "control"
    output.mkdir()
    settings = diagnostic.Settings()
    try:
        result = diagnostic.evaluate_trial(
            robot, teacher, 0, cfg, settings,
            settings.request_parameters(cfg, purpose="action"), output,
            max_actions=2, rng=np.random.default_rng(7),
        )
    finally:
        teacher.close()
    assert not result["aborted"] and result["executed_actions"] == 2
    assert result["native_steps"] == 14
    assert [request["n"] for request in requests] == [1, 1]
    assert robot._last_observation.context["previous_transition"]["actor"] == "teacher"
    after = json.loads((output / "trial-0/turn-001/observation-after.json").read_text())
    assert after["previous_transition"]["actor"] == "teacher"
    assert [turn["actor"] for turn in after["executed_history"]["turns"]] == ["teacher"] * 2
