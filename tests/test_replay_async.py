import time

import numpy as np
import pytest

from ssr_opd.async_teacher import AsyncLabeler
from ssr_opd.replay import Example, ReplayBuffer
from ssr_opd.types import Observation, TeacherTarget


def example(index, iteration=1):
    return Example(
        str(index),
        np.array([index], np.float32),
        TeacherTarget("categorical", np.array([0.2, 0.8])),
        0,
        "student",
        iteration,
    )


def test_replay_capacity_mixing_and_unique_label_counts():
    buffer = ReplayBuffer(10)
    for i in range(15):
        buffer.add(example(i, 1 if i < 10 else 2))
    assert len(buffer.items) == 10
    assert buffer.total_labels == 15
    batch = buffer.sample(20, 2, 0.75, np.random.default_rng(1))
    assert sum(e.iteration == 2 for e in batch) == 15
    assert buffer.total_labels == 15
    with pytest.raises(ValueError):
        buffer.add(example(14))


def test_delayed_labels_use_snapshot_and_preserve_request_identity():
    class SlowTeacher:
        def label(self, obs):
            time.sleep(0.01 if obs.features[0] == 0 else 0.001)
            return TeacherTarget("categorical", np.array([obs.features[0], 1 - obs.features[0]]))

    obs = Observation(np.array([0], np.float32))
    with AsyncLabeler(SlowTeacher(), workers=2, max_pending=2) as queue:
        ready = queue.submit("original", obs, 3, "student", 1)
        obs.features[0] = 1
        ready += queue.submit("next", obs, 3, "student", 1)
        ready += queue.submit("last", obs, 3, "student", 1)
        ready += queue.drain()
    assert [x.uid for x in ready] == ["original", "next", "last"]
    assert ready[0].features[0] == 0
    assert np.array_equal(ready[0].target.values, [0, 1])
    assert ready[0].policy_version == 3


def test_teacher_failure_is_not_silently_an_empty_target():
    class Broken:
        def label(self, obs):
            raise TimeoutError("remote unavailable")

    with AsyncLabeler(Broken()) as queue:
        queue.submit("x", Observation(np.zeros(1)), 0, "student", 0)
        with pytest.raises(TimeoutError):
            queue.drain()
