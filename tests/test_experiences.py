"""Spec test 11: delayed teacher labels join the originating observation, even across promotions."""
import random

from edge_scheduler.experiences import ExperienceIndex, VisitationEstimator
from edge_scheduler.types import SampleMeta


def test_delayed_label_joins_origin_after_new_version():
    idx = ExperienceIndex(["A", "B"])
    idx.add_sample(SampleMeta("s1", "A", "A", source_policy_version=3, source_promotions=1,
                              is_student_on_policy=True, obs_timestamp_ns=10, partition="train",
                              teacher_label_status="pending", teacher_request_id="q1"))
    assert not idx.is_trainable("s1")
    assert idx.sample_batch("uniform_replay", 1, random.Random(0)) is None
    # ... the student is promoted to version 9 while the teacher is thinking ...
    meta = idx.attach_label("q1", valid=True, latency_ms=2500.0, error=0.4)
    assert meta.sample_id == "s1" and meta.source_policy_version == 3 and meta.cluster_id == "A"
    assert idx.is_trainable("s1") and meta.teacher_response_latency_ms == 2500.0


def test_invalid_unknown_and_duplicate_labels_excluded():
    idx = ExperienceIndex(["A"])
    idx.add_sample(SampleMeta("s1", "A", "A", 0, 0, True, 0, "train", "pending", "q1"))
    idx.add_sample(SampleMeta("s2", "A", "A", 0, 0, True, 0, "train", "pending", "q2"))
    assert idx.attach_label("q1", valid=False, latency_ms=10.0).teacher_label_status == "invalid"
    assert not idx.is_trainable("s1")
    assert idx.attach_label("nope", True, 1.0) is None
    idx.attach_label("q2", True, 1.0)
    assert idx.attach_label("q2", True, 1.0) is None  # duplicate reply ignored
    assert idx.n_labeled() == 1


def test_replay_is_bounded_with_fifo_eviction():
    idx = ExperienceIndex(["A"], max_replay_size=10)
    for i in range(25):
        idx.add_sample(SampleMeta(f"s{i}", "A", "A", 0, 0, True, i, "train", "valid"))
    assert idx.n_labeled() == 10 and idx.evicted == 15
    assert idx.get("s0") is None and idx.get("s24") is not None


def test_visitation_estimate_smoothed_and_windowed():
    v = VisitationEstimator(["A", "B"], window=4, alpha=1.0, longrun_halflife_obs=100)
    for c in "AAAA":
        v.observe(c)
    assert v.distribution() == {"A": 5 / 6, "B": 1 / 6}
    for c in "BBBB":
        v.observe(c)
    assert v.distribution()["B"] == 5 / 6
    assert 0.4 < v.longrun_distribution()["A"] < 0.6
