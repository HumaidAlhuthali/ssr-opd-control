"""A slow first arm must not monopolize a bounded teacher lease."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"))
from simple_student_corrections import interleave_episode_arms  # noqa: E402


def test_alternates_losses_without_duplicate_queries_or_budget_overrun(tmp_path):
    arms = []
    for name, sizes, budget in [("mse", [4, 0, 4, 3, 3], 11),
                                ("forward_kl", [0, 5, 5, 2], 10)]:
        path = tmp_path/f"{name}.json"
        path.write_text(json.dumps(dict(episodes=[dict(selected=list(range(n))) for n in sizes])))
        arms.append(dict(objective=name, selection=str(path), max_new_states=budget))
    schedule = interleave_episode_arms(arms)
    assert [a["objective"] for a in schedule] == ["mse", "forward_kl", "mse", "forward_kl", "mse"]
    assert [(a["objective"], a["episode_indices"][0]) for a in schedule] == [
        ("mse", 0), ("forward_kl", 1), ("mse", 2), ("forward_kl", 2), ("mse", 3)]
    assert sum(a["max_new_states"] for a in schedule if a["objective"] == "mse") == 11
    assert sum(a["max_new_states"] for a in schedule if a["objective"] == "forward_kl") == 10
    assert all(3 <= a["max_new_states"] <= 5 for a in schedule)
