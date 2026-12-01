"""No encoder weights, teacher endpoint or robot needed for profiler safety checks."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "profile_pear_student",
    Path(__file__).parents[1] / "scripts/profile_pear_student.py",
)
profile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile)


def test_empirical_percentiles_and_invalid_samples():
    result = profile.timing_stats([0.001, 0.002, 0.003, 0.004])
    assert result["n"] == 4 and result["p50"] == 2.5
    assert result["p95"] == pytest.approx(3.85)
    assert result["p99"] == pytest.approx(3.97)
    assert result["small_sample"] and result["unit"] == "ms"
    for invalid in ([], [-1.0], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            profile.timing_stats(invalid)


def test_optimizer_profile_updates_only_disposable_clone():
    model = torch.nn.Linear(3, 1)
    before = copy.deepcopy(model.state_dict())
    original_grad = torch.full_like(model.weight, 0.42)
    model.weight.grad = original_grad.clone()
    seen = []

    def loss(candidate):
        seen.append(candidate)
        assert candidate is not model
        return (candidate(torch.ones(4, 3)) - 1.0).square().mean()

    result = profile.private_update_profile(model, loss, 0.003, updates=5)
    assert len(seen) == 8 and len({id(item) for item in seen}) == 1
    assert result["total_clone_steps"] == 8 and result["stats"]["n"] == 5
    assert len(result["warmup_seconds"]) == 3
    assert result["actor_unchanged"] and result["clone_changed"]
    assert result["actor_updates"] == 0
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert torch.equal(model.weight.grad, original_grad)


@pytest.mark.parametrize("updates,warmups", [(0, 3), (31, 3), (True, 3), (5, 2)])
def test_profile_rejects_expanded_optimizer_budget(updates, warmups):
    with pytest.raises(ValueError):
        profile.private_update_profile(
            torch.nn.Linear(1, 1), lambda _: None, 0.01, updates, warmups
        )


def test_http_timings_require_both_complete_samples(tmp_path):
    label = tmp_path / "label-000"
    label.mkdir()
    (label / "response-metadata.json").write_text(
        json.dumps(dict(status_code=200, elapsed_seconds=2.5))
    )
    path = label / "response.txt"
    path.write_text(json.dumps(dict(choices=[dict(finish_reason="stop")] * 2)))
    result = profile.response_timings(tmp_path, 1)
    assert result["stats"]["p50"] == 2500 and result["rows"][0]["samples"] == 2
    path.write_text(
        json.dumps(dict(choices=[dict(finish_reason="stop"), dict(finish_reason="length")]))
    )
    with pytest.raises(ValueError, match="completed"):
        profile.response_timings(tmp_path, 1)
