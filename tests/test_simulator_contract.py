import sys
import textwrap

import numpy as np
import pytest

from ssr_opd.pear import PearLibero


def test_worker_uses_macro_commands_preserves_history_and_closes(tmp_path):
    module_dir = tmp_path / "pear/envs/libero"
    module_dir.mkdir(parents=True)
    (module_dir / "env.py").write_text(
        textwrap.dedent("""
        from PIL import Image
        class LiberoEnv:
            def __init__(self, suite, task_id, trial_id):
                self.trial = trial_id
            def rollout(self, history, action):
                print("simulator diagnostic must not corrupt RPC")
                state = {"arm": dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), 0),
                         "gripper": {"width": 8}}
                if action is not None:
                    assert action["arm"]["x"] == 20
                done = len(history) >= 1
                return dict(images=None if done else [Image.new("RGB", (8, 8))]*2,
                            state=state, instruction="pick",
                            actions=[] if action is None else [[0]*7],
                            rewards=[1] if done else [0], done=done)
    """)
    )
    env = PearLibero(str(tmp_path), sys.executable, timeout=5, backend="replay")
    try:
        obs = env.reset(31)
        assert obs.features.shape == (6 * 32**2 + 7,)
        assert len(obs.context["images"]) == 2
        _, done, success = env.step(np.ones(7))
        assert not done and not success
        _, done, success = env.step(np.ones(7))
        assert done and success
        with pytest.raises(ValueError):
            env.reset(50)
    finally:
        env.close()
    assert env.process.poll() is not None
