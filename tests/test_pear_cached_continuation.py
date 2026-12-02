"""A time-limit continuation cannot silently switch policy or reuse a failure."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"))
spec = importlib.util.spec_from_file_location(
    "collect_pear_continuation_test",
    Path(__file__).parents[1]/"scripts/collect_pear_trajectories.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path, **updates):
    case = dict(name="train5", task_id=1, trial_id=5, student_prefix="source/turn-002",
                source_checkpoint="warm22b.pt")
    original = tmp_path/"original"
    original.mkdir()
    summary = dict(case=case, clean=True, complete=False, success=False,
                   stop_reason="episode_time_limit", student_prefix_macros=2)
    summary.update(updates)
    (original/"summary.json").write_text(json.dumps(summary))
    output = tmp_path/"continued"
    output.with_suffix(".continuation.json").write_text(json.dumps(dict(train5=str(original))))
    return dict(cases=[dict(case)]), output


def test_explicit_same_episode_continuation(tmp_path):
    plan, output = fixture(tmp_path)
    module.apply_continuation_request(plan, output)
    assert plan["cases"][0]["continued_after_wall_limit"]
    assert plan["cases"][0]["reuse_episode"] == str(tmp_path/"original")


@pytest.mark.parametrize("updates", [dict(complete=True), dict(clean=False), dict(success=True)])
def test_never_relabels_completed_or_unclean_attempt(tmp_path, updates):
    plan, output = fixture(tmp_path, **updates)
    with pytest.raises(ValueError, match="clean time-limited"):
        module.apply_continuation_request(plan, output)


def test_rejects_different_student_parent(tmp_path):
    plan, output = fixture(tmp_path)
    plan["cases"][0]["source_checkpoint"] = "different-parent.pt"
    with pytest.raises(ValueError, match="source_checkpoint"):
        module.apply_continuation_request(plan, output)
