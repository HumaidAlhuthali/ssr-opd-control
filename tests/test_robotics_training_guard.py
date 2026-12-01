"""The public experiment API must not bypass robotics preflight checks."""

import pytest

from ssr_opd import experiment
from ssr_opd.config import Config


@pytest.mark.parametrize("initial_checkpoint", [None, "unverified-candidate.pt"])
def test_robotics_run_is_blocked_before_teacher_or_simulator_start(tmp_path, monkeypatch,
                                                                initial_checkpoint):
    def forbidden(_config):
        pytest.fail("An unverified robotics run touched the teacher or simulator")

    monkeypatch.setattr(experiment, "make_components", forbidden)
    config = Config(
        environment="pear_libero", student_encoder="smolvlm",
        pear_root="unused", simulator_python="unused",
        handoff={"min_validation_episodes": 10},
    )
    output = tmp_path / "blocked-run"
    with pytest.raises(ValueError, match="Robotics training is blocked"):
        experiment.run(config, output, initial_checkpoint=initial_checkpoint)
    assert not output.exists()
