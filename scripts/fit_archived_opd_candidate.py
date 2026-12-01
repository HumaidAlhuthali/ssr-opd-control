"""Fit one prescribed OPD candidate, then evaluate its reserved episodes once.

Uses archived student-visited observations and every original teacher sample.
No teacher queries, simulator work, action clipping, target resampling, or model
selection on the outer holdout. This produces a candidate, not a preflight pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diagnose_student_conditioning import evaluate, group_split, sha256
from torch.distributions import Categorical, Normal

from ssr_opd.config import Config
from ssr_opd.covariance_annealing import annealed_action_std
from ssr_opd.policy import Student
from ssr_opd.replay import Example
from ssr_opd.robotics_preflight import canonical_config_sha256
from ssr_opd.trainer import DistillationTrainer
from ssr_opd.types import TeacherTarget

PROJECT = Path(__file__).resolve().parents[1]
SOURCE_FILES = [
    "scripts/fit_archived_opd_candidate.py", "scripts/diagnose_student_conditioning.py",
    *[f"src/ssr_opd/{name}.py" for name in (
        "policy", "hybrid_distribution", "feature_normalization", "covariance_annealing",
        "trainer", "losses", "types", "config",
    )],
]


def code_hashes():
    return {name: sha256(PROJECT / name) for name in SOURCE_FILES}


@torch.no_grad()
def translation_gripper_conditioning(student, x, y, episodes, permutation):
    targets = y.transpose(0, 1)

    def nll(features):
        dist = student.distribution(features)
        arm = Normal(dist.arm_loc[..., :3], dist.arm_scale[..., :3]).log_prob(
            targets[..., :3].unsqueeze(-2)).sum(-1)
        grip = Categorical(logits=dist.gripper_distribution.logits).log_prob(
            (torch.sign(targets[..., 6]).long() + 1).unsqueeze(-1))
        return -torch.logsumexp(dist.mixture_distribution.logits + arm + grip, -1).mean(0)

    matched, shuffled = nll(x), nll(x[permutation])
    gains = (shuffled.double() - matched.double()).numpy()
    episode_gains = np.array([
        np.mean([gain for gain, episode in zip(gains, episodes, strict=True) if episode == name])
        for name in sorted(set(episodes))
    ])
    bootstrap = np.random.default_rng(7).choice(
        episode_gains, size=(2000, len(episode_gains)), replace=True).mean(1)
    ci = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    return {
        "matched_nll": float(matched.mean()), "permuted_nll": float(shuffled.mean()),
        "episode_mean_nll_gain": float(episode_gains.mean()),
        "paired_episode_bootstrap_95_ci": ci, "paired_bootstrap_seed": 7,
        "ci_lower_above_zero": ci[0] > 0, "episode_gains": episode_gains.tolist(),
        "permutation": permutation,
        "per_observation_matched_nll": matched.tolist(),
        "per_observation_permuted_nll": shuffled.tolist(),
        "interpretation": "Marginal XYZ translation plus gripper; zero rotation targets excluded",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory; never overwrite candidate evidence")
    torch.set_num_threads(1)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    examples = source["replay"]
    x = torch.stack([row["features"] for row in examples]).float()
    y = torch.stack([row["values"] for row in examples]).float()
    if x.shape[1] != 583 or y.shape[1:] != (2, 7):
        raise ValueError("This fixed diagnostic protocol expects the archived 583D/2-sample replay")
    train_ids, holdout_ids, episodes = group_split(
        examples, 0.2, 20261130, config=source["config"],
    )
    if (len(train_ids), len(holdout_ids)) != (289, 63):
        raise ValueError("Unexpected archived episode split")
    start, end = [0.25] * 3 + [0.001] * 3, [0.025] * 3 + [0.001] * 3
    config = Config(**{
        **source["config"], "device": "cpu", "batch_size": 64, "learning_rate": 0.001,
        "student_feature_normalization": "standardize", "student_mean_initialization": "zero",
        "student_initial_action_std": start, "student_covariance_mode": "fixed",
        "student_fixed_action_std": start, "vlm_spatial_side": 0,
    })
    config_hash = canonical_config_sha256(config)
    args.output.mkdir(parents=True)
    (args.output / "config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n")
    hashes_before = code_hashes()
    torch.manual_seed(20261130)
    student = Student(**{
        **source["model_spec"], "gripper_mode": "categorical",
        "feature_normalization": "standardize", "mean_initialization": "zero",
        "initial_action_std": start, "min_action_std": 0.001,
        "covariance_mode": "fixed", "fixed_action_std": start,
    }).fit_input_normalizer(x[train_ids])
    trainer = DistillationTrainer(student, config.learning_rate)
    replay = [Example(
        row["uid"], row["features"].numpy(), TeacherTarget(row["kind"], row["values"].numpy()),
        row["policy_version"], row["behavior"], row["iteration"],
    ) for row in (examples[index] for index in train_ids)]
    generator = torch.Generator().manual_seed(20261131)
    losses = []
    for update in range(4000):
        fraction = min(1.0, max(0.0, (update - 250) / 1250))
        student.set_fixed_action_std(annealed_action_std(start, end, fraction))
        indices = torch.randint(len(replay), (config.batch_size,), generator=generator)
        losses.append(trainer.update([replay[int(index)] for index in indices]))
    student.eval()
    split = {
        "train_indices": train_ids, "holdout_indices": holdout_ids,
        "fit_episode_ids": sorted({episodes[index] for index in train_ids}),
        "calibration_episode_ids": sorted({episodes[index] for index in train_ids}),
        "holdout_episode_ids": sorted({episodes[index] for index in holdout_ids}),
    }
    provenance = {
        "kind": "offline distributional OPD on archived student-visited observations",
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "source_checkpoint": str(args.checkpoint.resolve()),
        "offline_updates": trainer.updates, "source_updates": source["updates"],
        "source_labels": source["total_labels"], "fit_observations": len(train_ids),
        "heldout_observations": len(holdout_ids), "teacher_samples_per_observation": y.shape[1],
        "new_teacher_queries": 0, "new_simulator_steps": 0,
        "counter_scope": (
            "Offline optimizer steps belong to this candidate; source counts are separate"
        ),
        "optimizer": "DistillationTrainer/Adam", "learning_rate": config.learning_rate,
        "batch_size": config.batch_size, "gradient_clip_norm": 5,
        "model_seed": 20261130, "minibatch_seed": 20261131, "split_seed": 20261130,
        "covariance_schedule": {"start": start, "end": end, "warmup_updates": 250,
                                "end_update": 1500, "interpolation": "geometric per axis"},
        "target_transform": "None; original full teacher sample tensors used without clipping",
        "config_scope": "Runtime/task/optimizer settings; offline protocol is specified here",
    }
    report = {
        "schema_version": 1, "config_sha256": config_hash, "split": split,
        "training_provenance": provenance,
        "training": {"first_50_mean_nll": float(np.mean(losses[:50])),
                     "last_50_mean_nll": float(np.mean(losses[-50:]))},
        "outer_holdout_evaluations": 1, "preflight_passed": False,
        "robotics_pilots_completed": False, "long_run_authorized": False,
    }
    for partition, ids in (("fit", train_ids), ("holdout", holdout_ids)):
        episode_names = [episodes[index] for index in ids]
        trial_ids = [config.train_trials[(int(examples[i]["uid"].split(":")[-2]) - 1)
                                        % len(config.train_trials)] for i in ids]
        result = evaluate(student, x[ids], y[ids], episode_names, 20261132,
                          uids=[examples[index]["uid"] for index in ids], trial_ids=trial_ids)
        result["translation_gripper_conditioning"] = translation_gripper_conditioning(
            student, x[ids], y[ids], episode_names, result["conditioning"]["permutation"])
        with torch.no_grad():
            dist = student.distribution(x[ids])
            differences = (y[ids, :, None, :3] - dist.arm_loc[:, None, :, :3]) * 20
            result["teacher_samples_to_nearest_component_xyz_rmse_cm"] = float(
                differences.square().mean(-1).min(-1).values.mean().sqrt())
            result["current_fixed_action_std"] = student.fixed_action_std.tolist()
        report[partition] = result
    hashes_after = code_hashes()
    report["training_source_sha256"] = hashes_before
    report["training_source_before_after_matches"] = hashes_before == hashes_after
    if hashes_before != hashes_after:
        raise RuntimeError("Training implementation changed during candidate fitting")
    checkpoint = args.output / "candidate.pt"
    torch.save({
        "config": config.to_dict(), "config_sha256": config_hash, "model_spec": student.spec,
        "model": student.state_dict(), "optimizer": trainer.optimizer.state_dict(),
        "offline_only": True, "offline_updates": trainer.updates,
        "source_updates": source["updates"], "source_labels": source["total_labels"],
        "source_checkpoint_sha256": provenance["source_checkpoint_sha256"],
        "train_indices": train_ids, "holdout_indices": holdout_ids,
        "split": split, "training_provenance": provenance,
        "training_source_sha256": hashes_before,
    }, checkpoint)
    report["checkpoint_sha256"] = sha256(checkpoint)
    report["checkpoint_path"] = str(checkpoint.resolve())
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checkpoint": str(checkpoint.resolve()),
                      "report": str((args.output / "report.json").resolve()),
                      "holdout_joint": report["holdout"]["conditioning"],
                      "holdout_xyz_gripper": {
                          key: report["holdout"]["translation_gripper_conditioning"][key]
                          for key in ("matched_nll", "permuted_nll", "episode_mean_nll_gain",
                                      "paired_episode_bootstrap_95_ci")
                      }, "holdout_rmse_cm": report["holdout"][
                          "translation_rmse_nearest_teacher_cm"]}), flush=True)


if __name__ == "__main__":
    main()
