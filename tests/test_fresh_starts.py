"""use_fresh_starts: LIBERO's own 50 layouts stay untouched; starts 1000+ read the generated file."""
import sys
import types

import numpy as np
import pytest

from ssr_opd import robot_sim


@pytest.fixture
def fake_libero(monkeypatch, tmp_path):
    shipped = np.arange(50 * 4, dtype=float).reshape(50, 4)

    class Benchmark:
        def get_task_init_states(self, i):
            return shipped

    mod = types.ModuleType("libero.libero.benchmark")
    mod.Benchmark = Benchmark
    for name in ("libero", "libero.libero"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "libero.libero.benchmark", mod)
    monkeypatch.setattr(robot_sim, "_FRESH", {"path": None, "cache": {}, "patched": False})
    extra = np.full((3, 4), -1.0)
    extra[:, 0] = [10, 11, 12]
    path = tmp_path / "object1.npy"
    np.save(path, extra)
    return Benchmark, shipped, extra, path


def test_shipped_layouts_untouched(fake_libero):
    Benchmark, shipped, extra, path = fake_libero
    robot_sim.use_fresh_starts(None)
    assert Benchmark().get_task_init_states(1) is shipped


def test_fresh_layouts_from_1000(fake_libero):
    Benchmark, shipped, extra, path = fake_libero
    robot_sim.use_fresh_starts(str(path))
    states = Benchmark().get_task_init_states(1)
    assert np.array_equal(states[:50], shipped)
    assert np.array_equal(states[1000:1003], extra)
    assert np.isnan(states[50:1000]).all()
    robot_sim.use_fresh_starts(None)
    assert Benchmark().get_task_init_states(1) is shipped


def test_shape_mismatch_fails_loudly(fake_libero, tmp_path):
    Benchmark, shipped, extra, path = fake_libero
    bad = tmp_path / "bad.npy"
    np.save(bad, np.zeros((3, 5)))
    robot_sim.use_fresh_starts(str(bad))
    with pytest.raises(ValueError, match="shape"):
        Benchmark().get_task_init_states(1)
