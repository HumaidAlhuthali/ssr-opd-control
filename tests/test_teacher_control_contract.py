import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from ssr_opd.config import Config
from ssr_opd.pear import PearTeacher, encode_action
from ssr_opd.teacher_control_contract import (
    CONTROL_CONTRACT_SCHEMA,
    CONTROL_CONTRACT_TEXT,
    control_contract_suffix,
)
from ssr_opd.types import Observation


def test_enabled_contract_changes_only_user_control_facts_and_legacy_is_exact(tmp_path):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}Task: {instruction}")
    (folder / "environment_prompt.md").write_text("original environment")
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        action = "```json\n" + json.dumps(encode_action(np.zeros(7))) + "\n```"
        return httpx.Response(200, json={"choices": [dict(
            finish_reason="stop", message=dict(content=action),
        )] * 2})

    observation = Observation(np.zeros(7), dict(
        instruction="original task", state={}, images=["agentview", "wrist"],
    ))
    for enabled in (False, True):
        teacher = PearTeacher("http://localhost/v1", "pear", str(tmp_path), samples=2,
                              control_contract=enabled, transport=httpx.MockTransport(handler))
        try:
            teacher.label(observation)
            if enabled:
                assert teacher.request_manifest["control_contract"] == CONTROL_CONTRACT_SCHEMA
            else:
                assert "control_contract" not in teacher.request_manifest
        finally:
            teacher.close()
    baseline, enabled = calls
    expected = (
        '{}\n\nThe current camera frames follow. End your response with one json block '
        'containing the next action.'
    )
    assert baseline["messages"][-1]["content"][0]["text"] == expected
    assert enabled["messages"][-1]["content"][0]["text"] == expected + CONTROL_CONTRACT_TEXT
    enabled["messages"][-1]["content"][0]["text"] = expected
    assert enabled == baseline
    assert control_contract_suffix(False) == ""
    assert control_contract_suffix(True) == CONTROL_CONTRACT_TEXT


@pytest.mark.parametrize("invalid", [None, 0, 1, "true", [], {}])
def test_contract_requires_an_explicit_boolean_before_loading_teacher(tmp_path, invalid):
    assert Config().teacher_control_contract is False
    with pytest.raises(ValueError, match="teacher_control_contract"):
        Config(teacher_control_contract=invalid)
    with pytest.raises(ValueError, match="teacher_control_contract"):
        PearTeacher("http://localhost/v1", "pear", str(tmp_path), control_contract=invalid)
    with pytest.raises(ValueError, match="teacher_control_contract"):
        control_contract_suffix(invalid)


def test_bundled_robot_configs_explicitly_enable_contract():
    root = Path(__file__).parents[1]
    for name in ("pear_libero.json", "pear_libero_long.json"):
        assert Config.load(root / "configs" / name).teacher_control_contract is True
