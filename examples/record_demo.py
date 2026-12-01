"""Record real inference and handoff decisions for an interactive playback."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ssr_opd.envs import GridTeacher, PickPlace
from ssr_opd.handoff import HandoffController
from ssr_opd.policy import Student
from ssr_opd.trainer import SupportMonitor


def record(checkpoint):
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["config"]["environment"] != "pick_place":
        raise ValueError("This playback renderer requires the pick/place diagnostic")
    student = Student(**saved["model_spec"])
    student.load_state_dict(saved["model"])
    student.eval()
    handoff = HandoffController.from_state_dict(saved["handoff"])
    support = SupportMonitor()
    features = np.stack([e["features"].numpy() for e in saved["replay"]])
    support.low, support.high = features.min(0), features.max(0)
    env, teacher = PickPlace(), GridTeacher()
    rng = np.random.default_rng(9187)
    episodes = []

    def frame(obs, actor=None, action=None, reason="start", uncertainty=0, success=False):
        return dict(
            gripper=obs.context["gripper"].tolist(),
            object=obs.context["object"].tolist(),
            goal=obs.context["goal"].tolist(),
            carrying=bool(obs.context["carrying"]),
            actor=actor,
            action=action,
            reason=reason,
            uncertainty=round(uncertainty, 4),
            success=bool(success),
            phase=handoff.phase.value,
        )

    for seed in range(2_000_700_000, 2_000_700_003):
        observation = env.reset(seed)
        frames = [frame(observation)]
        for _ in range(saved["config"]["max_steps"]):
            action, uncertainty = student.act(observation.features, deterministic=True)
            actor, reason = handoff.choose(uncertainty, support.unfamiliar(observation.features))
            if actor == "teacher":
                action = teacher.label(observation).action(rng)
            observation, done, success = env.step(action)
            frames.append(frame(observation, actor, action, reason, uncertainty, success))
            if done:
                break
        handoff.observe_episode(success)
        episodes.append(dict(seed=seed, frames=frames, success=success))
    return dict(
        checkpoint=str(Path(checkpoint).resolve()),
        labels=saved["total_labels"],
        updates=saved["updates"],
        episodes=episodes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = record(args.checkpoint)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            [
                dict(
                    seed=e["seed"],
                    success=e["success"],
                    steps=len(e["frames"]) - 1,
                    teacher_moves=sum(f["actor"] == "teacher" for f in e["frames"]),
                )
                for e in result["episodes"]
            ],
            indent=2,
        )
    )
