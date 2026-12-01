"""Provider response parsing only: no real teacher, model, or robot execution."""

import copy
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from test_pear import action_teacher

from ssr_opd.pear import decode_action, encode_action, extract_choice_action_text
from ssr_opd.types import Observation


def fence(action=None):
    if action is None:
        action = dict(arm=dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), 0),
                      gripper=dict(width=-1.0))
    return "```json\n" + json.dumps(action) + "\n```"


def choice(**message):
    return dict(index=0, finish_reason="stop", message=dict(content=None, **message))


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
@pytest.mark.parametrize("content", [None, "", " \n"])
def test_sole_terminal_reasoning_action_is_not_an_arbitrary_last_json(field, content):
    value = choice(**{field: "The object is between the fingers.\n" + fence()})
    value["message"]["content"] = content
    text, source = extract_choice_action_text(value)
    assert text == fence() and source == field
    np.testing.assert_array_equal(decode_action(text), [0, 0, 0, 0, 0, 0, -.125])


def test_nonempty_content_is_authoritative_and_keeps_historical_decoding():
    content = fence() + "\n" + fence(encode_action(np.ones(7)))
    value = choice(reasoning="conflicting " + fence())
    value["message"]["content"] = content
    assert extract_choice_action_text(value) == (content, "content")
    np.testing.assert_array_equal(decode_action(content), np.ones(7))
    value["message"]["content"] = "malformed nonempty answer"
    text, source = extract_choice_action_text(value)
    assert source == "content"
    with pytest.raises(ValueError, match="fenced JSON"):
        decode_action(text)


@pytest.mark.parametrize("fault", [
    "length", "missing_finish", "missing_content", "content_type", "missing_reasoning",
    "reasoning_type", "different_aliases", "multiple_blocks", "trailing_text", "escaped_keys",
    "earlier_unfenced_action", "earlier_incomplete_action", "earlier_code_fence",
    "malformed_json", "duplicate_key", "missing_field", "extra_field", "boolean",
    "nonfinite", "float32_overflow", "no_fence", "role", "refusal", "tool_calls",
    "function_call", "audio",
])
def test_ambiguous_incomplete_or_malformed_fallback_is_rejected(fault):
    value = choice(reasoning="Close now.\n" + fence())
    message = value["message"]
    if fault == "length":
        value["finish_reason"] = "length"
    elif fault == "missing_finish":
        value.pop("finish_reason")
    elif fault == "missing_content":
        message.pop("content")
    elif fault == "content_type":
        message["content"] = []
    elif fault == "missing_reasoning":
        message.pop("reasoning")
    elif fault == "reasoning_type":
        message["reasoning_content"] = []
    elif fault == "different_aliases":
        message["reasoning_content"] = "Another proposal.\n" + fence()
    elif fault in ("role", "refusal", "tool_calls", "function_call", "audio"):
        message[fault] = "conflicting output"
    elif fault == "multiple_blocks":
        message["reasoning"] += "\n" + fence()
    elif fault == "trailing_text":
        message["reasoning"] += "\nBut actually do something else."
    elif fault == "earlier_unfenced_action":
        message["reasoning"] = json.dumps(encode_action(np.ones(7))) + "\n" + fence()
    elif fault == "escaped_keys":
        earlier = json.dumps(encode_action(np.ones(7))).replace('"arm"', '"\\u0061rm"')
        earlier = earlier.replace('"gripper"', '"\\u0067ripper"')
        message["reasoning"] = earlier + "\n" + fence()
    elif fault == "earlier_incomplete_action":
        message["reasoning"] = '{"arm": {"x": 20},\n' + fence()
    elif fault == "earlier_code_fence":
        message["reasoning"] = "```python\npass\n```\n" + fence()
    elif fault == "malformed_json":
        message["reasoning"] = fence().replace('"x": 0', '"x":')
    elif fault == "duplicate_key":
        message["reasoning"] = fence().replace('"width": -1.0', '"width": 1, "width": -1')
    elif fault == "missing_field":
        message["reasoning"] = fence().replace('"x": 0, ', '')
    elif fault == "extra_field":
        message["reasoning"] = fence().replace('"width": -1.0', '"width": -1, "speed": 2')
    elif fault == "boolean":
        message["reasoning"] = fence().replace('"width": -1.0', '"width": false')
    elif fault == "nonfinite":
        message["reasoning"] = fence().replace('"width": -1.0', '"width": NaN')
    elif fault == "float32_overflow":
        message["reasoning"] = fence().replace('"width": -1.0', '"width": 1e100')
    else:
        message["reasoning"] = json.dumps(encode_action(np.ones(7)))
    with np.errstate(over="ignore"), pytest.raises(ValueError):
        extract_choice_action_text(value)


def test_equal_provider_aliases_are_unambiguous_and_source_is_stable():
    value = choice(reasoning=fence(), reasoning_content=fence())
    assert extract_choice_action_text(value) == (fence(), "reasoning")


def test_recorded_null_content_response_shape_preserves_both_k2_choices():
    # Sanitized prose/ID; actual failed response retains two stopped CLOSE choices.
    path = Path(__file__).parent / "fixtures/pear_null_content_reasoning.json"
    body = json.loads(path.read_bytes())
    parsed = [extract_choice_action_text(item) for item in body["choices"]]
    assert [source for _, source in parsed] == ["reasoning", "content"]
    np.testing.assert_array_equal(
        np.stack([decode_action(text) for text, _ in parsed]),
        np.tile([0, 0, 0, 0, 0, 0, -.125], (2, 1)),
    )


@pytest.mark.parametrize("method,count", [("act", 1), ("label", 2)])
@pytest.mark.parametrize("invalid_second", [False, True])
def test_live_control_and_k2_labels_share_parser_without_retries(
    tmp_path, method, count, invalid_second,
):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        choices = [choice(reasoning="Close now.\n" + fence())]
        if count == 2:
            choices.append(dict(index=1, finish_reason="stop", message=dict(content=fence())))
        if invalid_second:
            choices[-1]["finish_reason"] = "length"
        return httpx.Response(200, json=dict(choices=copy.deepcopy(choices)))

    teacher = action_teacher(tmp_path, handler)
    observation = Observation(np.zeros(7), dict(instruction="grasp", state={}, images=["a", "b"]))
    try:
        if invalid_second:
            with pytest.raises(ValueError, match="finish normally"):
                getattr(teacher, method)(observation)
        else:
            result = getattr(teacher, method)(observation)
            actions = result.values if method == "label" else result.reshape(1, 7)
            np.testing.assert_array_equal(actions, np.tile([0, 0, 0, 0, 0, 0, -.125], (count, 1)))
    finally:
        teacher.close()
    assert len(calls) == 1 and calls[0]["n"] == count
