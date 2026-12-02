"""Spec test 10: probe / eval samples can never enter training replay."""
import random

import pytest

from conftest import mock_cfg
from edge_scheduler.experiences import ExperienceIndex, PartitionError
from edge_scheduler.mock_system import build_mock_runtime
from edge_scheduler.types import SampleMeta


def test_duplicate_id_across_partitions_rejected():
    idx = ExperienceIndex(["A"])
    idx.add_sample(SampleMeta("x", "A", "A", 0, 0, False, 0, "probe", "valid"))
    with pytest.raises(PartitionError):
        idx.add_sample(SampleMeta("x", "A", "A", 0, 0, False, 0, "train", "valid"))
    with pytest.raises(PartitionError):
        idx.add_sample(SampleMeta("y", "A", "A", 0, 0, False, 0, "test", "valid"))


def test_sampling_never_returns_probe_or_eval_ids():
    idx = ExperienceIndex(["A", "B"])
    for i in range(40):
        for part in ("train", "probe", "eval"):
            c = "AB"[i % 2]
            idx.add_sample(SampleMeta(f"{part}{i}", c, c, 0, 0, True, i, part, "valid", error=1.0))
    rng = random.Random(0)
    held_out = idx.partition_ids("probe") | idx.partition_ids("eval")
    for strat in ("uniform_replay", "recent_only", "balanced", "focus_cluster", "error_priority"):
        for _ in range(20):
            sel = idx.sample_batch(strat, 16, rng, "A")
            assert not set(sel.sample_ids) & held_out
    idx.assert_isolation()


def test_contaminated_replay_detected():
    idx = ExperienceIndex(["A"])
    idx.add_sample(SampleMeta("p", "A", "A", 0, 0, False, 0, "probe", "valid"))
    idx._labeled.append("p")  # simulate a bug that leaks a probe sample into replay
    with pytest.raises(PartitionError):
        idx.assert_isolation()


def test_full_mock_run_keeps_partitions_disjoint():
    rt = build_mock_runtime(mock_cfg(20.0), "value_aware", 0, keep_events=True)
    rt.run()
    rt.index.assert_isolation()
    held_out = rt.index.partition_ids("probe") | rt.index.partition_ids("eval")
    for sid in held_out:
        assert rt.index.get(sid).use_count == 0
