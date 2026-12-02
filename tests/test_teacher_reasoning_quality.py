import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "quality", Path(__file__).parents[1]/"scripts/teacher_reasoning_quality.py")
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)


def response(counts):
    return dict(choices=[dict(index=i, finish_reason="stop",
        message=dict(content='{"arm":{}}', reasoning=str(n)+'.')) for i, n in enumerate(counts)],
        usage=dict(completion_tokens_details=dict(reasoning_tokens=sum(counts))))


def test_valid_json_and_stop_do_not_override_exhausted_thinking():
    result = quality.reasoning_quality(response([5999, 5999]),
        dict(n=2, thinking_token_budget=6000), lambda text: int(text.rstrip('.')))
    assert not result["eligible"]
    assert all("reasoning_near_budget" in r["flags"] for r in result["choices"])


def test_one_capped_sample_quarantines_the_pair():
    result = quality.reasoning_quality(response([5999, 1200]),
        dict(n=2, thinking_token_budget=6000), lambda text: int(text.rstrip('.')))
    assert not result["eligible"]
    assert result["choices"][1]["eligible"]
    assert quality.reasoning_quality(response([2100, 1200]),
        dict(n=2, thinking_token_budget=6000),
        lambda text: int(text.rstrip('.')))["eligible"]


def test_missing_telemetry_fails_closed_for_training():
    result = response([1000, 1200])
    del result["usage"]
    assert not quality.reasoning_quality(result, dict(n=2, thinking_token_budget=6000),
                                         lambda text: int(text.rstrip('.')))["eligible"]


def test_unpunctuated_prose_is_a_review_warning_without_exhaustion_evidence():
    result = response([1000])
    result['choices'][0]['message']['reasoning'] = 'The object appears to be behind the'
    verdict = quality.reasoning_quality(result, dict(n=1, thinking_token_budget=6000),
                                        lambda _: 1000)
    assert verdict['eligible']
    assert 'possible_mid_sentence_cutoff_review' in verdict['choices'][0]['warnings']


@pytest.mark.parametrize("tail", [
    'Action: x: -1, y: 0, z: -14, roll: 0, pitch: 0, yaw: 0, gripper: 0',
    'Let me do: x: +10, y: -8, z: 0, roll: 0, pitch: 0, yaw: 0, gripper: 0',
    'Action: x: +3, y: -10, z: 0, roll: 0, pitch: 0, yaw: 0, gripper: 0',
    'Move: x: -2, y: -12, z: 0, gripper: 0',
])
def test_complete_numeric_action_list_is_not_mid_sentence_prose(tail):
    result = response([1899])
    result['choices'][0]['message']['reasoning'] = 'Let me descend.\n' + tail + '\n'
    verdict = quality.reasoning_quality(result, dict(n=1, thinking_token_budget=6000),
                                        lambda _: 1899)
    assert verdict['eligible']


def test_larger_budget_still_rejects_forced_thinking_stop():
    verdict = quality.reasoning_quality(response([7999, 7000]),
        dict(n=2, thinking_token_budget=8000), lambda text: int(text.rstrip('.')))
    assert not verdict['eligible']
    assert verdict['choices'][1]['eligible']
