import random

from edge_scheduler.candidates import CandidateGenerator
from edge_scheduler.experiences import ExperienceIndex
from edge_scheduler.types import SampleMeta

CL = ["A", "B", "C"]


def index_with(counts: dict[str, int], **kw) -> ExperienceIndex:
    idx = ExperienceIndex(CL, recent_window=kw.pop("recent_window", 32), **kw)
    i = 0
    for c, n in counts.items():
        for _ in range(n):
            idx.add_sample(SampleMeta(f"s{i}", c, c, 0, 0, True, i, "train", "valid", error=float(i)))
            i += 1
    return idx


def test_generates_and_prunes_by_available_data():
    gen = CandidateGenerator(CL, ["balanced", "recent_only", "focus_cluster"], [8, 16], [1, 4],
                             "action_head", "forward_kl", max_candidates=100)
    cands = gen.generate(index_with({"A": 40, "B": 40, "C": 0}), shadow_version=3)
    srcs = {(c.replay_strategy, c.source_cluster) for c in cands}
    assert ("focus_cluster", "C") not in srcs          # no labelled C data
    assert ("focus_cluster", "A") in srcs and ("balanced", "all") in srcs
    assert all(c.planned_policy_version == 3 for c in cands)
    assert len({c.job_id for c in cands}) == len(cands)


def test_cap_keeps_every_source():
    gen = CandidateGenerator(CL, ["balanced", "recent_only", "focus_cluster"], [8, 16], [1, 4],
                             "action_head", "forward_kl", max_candidates=5)
    cands = gen.generate(index_with({"A": 40, "B": 40, "C": 40}), 0)
    assert len(cands) == 5
    assert len({(c.replay_strategy, c.source_cluster) for c in cands}) == 5


def test_batches_unique_valid_and_distribution_recorded():
    idx = index_with({"A": 50, "B": 30, "C": 20})
    rng = random.Random(0)
    for strat, cl in [("uniform_replay", None), ("recent_only", None), ("balanced", None),
                      ("focus_cluster", "C"), ("error_priority", None)]:
        sel = idx.sample_batch(strat, 16, rng, cl)
        assert len(sel.sample_ids) == 16 == len(set(sel.sample_ids))
        assert all(idx.is_trainable(s) for s in sel.sample_ids)
        assert abs(sum(sel.effective_distribution.values()) - 1.0) < 1e-9


def test_focus_cluster_keeps_min_replay_fraction():
    idx = index_with({"A": 50, "B": 50, "C": 50}, focus_min_replay_fraction=0.25)
    sel = idx.sample_batch("focus_cluster", 16, random.Random(1), "B")
    assert sel.effective_distribution["B"] == 12 / 16


def test_underfilled_group_uses_logged_fallback():
    idx = index_with({"A": 40, "B": 0, "C": 5})  # 5 < 12 focus slots -> fallback fill
    sel = idx.sample_batch("focus_cluster", 16, random.Random(2), "C")
    assert sel.fallback_used and len(sel.sample_ids) == 16
    assert idx.fallback_events == 1


def test_balanced_uses_recent_and_stratified_history():
    idx = index_with({"A": 60, "B": 60, "C": 60}, recent_window=20, recent_ratio=0.5)
    sel = idx.sample_batch("balanced", 16, random.Random(3))
    recent = set(idx.recent_ids())
    assert sum(s in recent for s in sel.sample_ids) == 8
    hist = [idx.get(s).cluster_id for s in sel.sample_ids if s not in recent]
    assert {hist.count(c) for c in "AB"} <= {2, 3}  # stratified across clusters with history
