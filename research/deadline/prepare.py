"""Build a reproducible native camera stream for a timing test (not success evaluation)."""

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


BASE = "b2adc3a92fc7c73bb97f72cedc7063f5bed8679e"
ASSETS = "docs/assets/multi-budget-opd/budget50/22b-off-policy-forward_kl"


def main():
    from ssr_opd.pear import PearLibero

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("pear")
    parser.add_argument("--sim-python", required=True, help="Isolated LIBERO interpreter")
    args = parser.parse_args()
    args.directory.mkdir(parents=True)
    warm = "docs/assets/multi-budget-opd/warm/22b-forward_kl"
    assets = {
        "head.pt": ASSETS + ".pt",
        "features.pt": ASSETS + "-features.pt",
        "warm.pt": warm + ".pt",
        "warm-features.pt": warm + "-features.pt",
        "corrections.pt": ASSETS.replace("off-policy", "on-policy") + "-features.pt",
    }
    for filename, source in assets.items():
        with (args.directory / filename).open("wb") as f:
            subprocess.run(["git", "show", f"{BASE}:{source}"], cwd=ROOT, stdout=f, check=True)
    env = PearLibero(
        args.pear,
        args.sim_python,
        suite="libero_object",
        task_id=1,
        teacher_context_mode="one_transition",
        action_contract="upstream",
    )
    for name, rel in (
        ("system_prompt.md", "system_prompt.md"),
        ("environment_prompt.md", "libero/environment_prompt.md"),
    ):
        (args.directory / name).write_bytes((Path(args.pear) / "pear" / "envs" / rel).read_bytes())
    records = []
    try:
        for trial in [1, 6, 11, 16]:
            obs = env.reset(trial)
            for turn in range(8):
                records.append(dict(trial=trial, turn=turn, observation=obs.context))
                cmd = dict(
                    arm=dict(
                        x=[2, -2, 0, 1][turn % 4],
                        y=[0, 1, -1, 0][turn % 4],
                        z=[1, -1, 0, 0][turn % 4],
                        roll=0,
                        pitch=0,
                        yaw=0,
                    ),
                    gripper=dict(width=[8, 0, -8, 0][turn % 4]),
                )
                obs, done, _ = env.step_macro_with_actor(cmd, actor="student")
                if done:
                    break
    finally:
        env.close()
    with gzip.open(args.directory / "observations.json.gz", "wt") as f:
        json.dump(records, f)
    print("Native frames", len(records))


if __name__ == "__main__":
    main()
