#!/usr/bin/env python3
"""Short matched own-policy fits with frozen feature trunks and variance layers.

This wrapper preserves the pinned inference implementation. It changes only the
trainable parameter set, using the same parent and optimizer in each paired arm.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from ssr_opd.vlm_comparison import equal_state_objective


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def freeze_trunks(head):
    """Keep normalization, feature extraction, and all variances fixed."""
    head.requires_grad_(False)
    for name in ("means", "grip"):
        getattr(head, name).requires_grad_(True)
    if head.objective == "forward_kl":
        head.mix.requires_grad_(True)
    return [name for name, param in head.named_parameters() if param.requires_grad]


def verify_frozen(head, parent_tensors, trainable):
    for name, value in head.state_dict().items():
        if name not in trainable and not torch.equal(value, parent_tensors[name]):
            raise ValueError("Frozen parent tensor changed: " + name)


def demonstration_subset(data):
    if len(data["rows"]) < 8 or any(
        row["origin"] != "teacher_demonstration" for row in data["rows"][:8]
    ):
        raise ValueError("The original eight PEAR demonstration states are required")
    result = copy.deepcopy(data)
    for name in ("features", "targets", "valid", "rows"):
        result[name] = result[name][:8]
    result.update(current_student_on_policy_states=0, historical_replay_states=0)
    return result


@torch.no_grad()
def action_drift(head, parent, features):
    old = parent.deterministic_action_tensor(features)
    new = head.deterministic_action_tensor(features)
    delta = new - old
    return dict(observations=len(features),
        normalized_l2_mean=float(delta.norm(dim=-1).mean()),
        xyz_l2_mean_cm=float((20*delta[:, :3]).norm(dim=-1).mean()),
        xyz_l2_max_cm=float((20*delta[:, :3]).norm(dim=-1).max()),
        rotation_l2_mean_rad=float(delta[:, 3:6].norm(dim=-1).mean()),
        gripper_flips=int((new[:, 6] != old[:, 6]).sum()),
        evaluation_only=True, same_observations_for_parent_and_candidate=True)


def fit(plan, output, base, round_module, deadline):
    data = torch.load(plan["feature_file"], map_location="cpu", weights_only=True)
    control_data = demonstration_subset(data)
    results = []
    for objective, parent_path in plan["parents"].items():
        corrected = round_module.own_policy_subset(data, "500m", objective, parent_path)
        if corrected["current_student_on_policy_states"] != 2 or len(corrected["rows"]) != 10:
            raise ValueError("This probe fixes eight demos plus two exact-parent K2 states")
        parent, parent_state = base.load_head(
            parent_path, SimpleNamespace(manifest=data["encoder_manifest"]))
        if (parent_state["phase"] != "demonstrations" or parent_state["updates"] != 400
                or parent.objective != objective):
            raise ValueError("Unchanged same-objective K1 warmstart required")
        feature_paths = [Path(path) for path in plan["drift_features"][objective]]
        if not feature_paths:
            raise ValueError("Broad parent TRAIN observations required for drift measurement")
        drift_x = torch.stack([torch.load(p, map_location="cpu", weights_only=True)
                               for p in feature_paths])
        for arm, subset in (("demo_control", control_data), ("pear_corrections", corrected)):
            directory = output / objective / arm
            directory.mkdir(parents=True)
            head, state = base.load_head(parent_path,
                SimpleNamespace(manifest=data["encoder_manifest"]))
            trainable = freeze_trunks(head)
            optimizer = torch.optim.Adam(head.parameters(), lr=plan["learning_rate"])
            optimizer.load_state_dict(state["optimizer"])
            # Parent optimizer restoration also restores its learning rate.
            for group in optimizer.param_groups:
                group["lr"] = plan["learning_rate"]
            torch.set_rng_state(state["rng"])
            x, y, valid = subset["features"], subset["targets"], subset["valid"]
            before = base.measure(head, x, y, valid)
            losses = []
            for step in range(plan["updates"]):
                base.remaining(deadline)
                optimizer.zero_grad(set_to_none=True)
                loss = equal_state_objective(head, x, y, valid)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 5.,
                                                      error_if_nonfinite=True)
                optimizer.step()
                verify_frozen(head, state["model"], trainable)
                losses.append(dict(update=step+1, loss=float(loss.detach()),
                                   gradient_norm=float(norm)))
            data_path = directory / "features.pt"
            base.save_torch(data_path, subset)
            trainable_count = sum(p.numel() for p in head.parameters() if p.requires_grad)
            saved = base.checkpoint(head, optimizer, subset, updates=400+plan["updates"],
                phase="frozen_trunk_"+arm, data_path=data_path)
            saved.update(parent_sha256=base.sha(parent_path), new_updates=plan["updates"],
                own_on_policy_states=subset["current_student_on_policy_states"],
                fresh_on_policy_states=subset["current_student_on_policy_states"],
                trainable_parameter_names=trainable, trainable_parameters=trainable_count,
                frozen_tensors_bitwise_unchanged=True, learning_rate=plan["learning_rate"],
                training_wrapper_sha256=base.sha(__file__), decoder="maximum_mixture_weight")
            base.save_torch(directory / "checkpoint.pt", saved)
            base.save(directory / "updates.json", losses)
            result = dict(objective=objective, arm=arm, before=before,
                after=base.measure(head, x, y, valid),
                correction_state_fit=base.measure(head, corrected["features"][8:],
                    corrected["targets"][8:], corrected["valid"][8:]),
                parent_train_action_drift=action_drift(head, parent, drift_x),
                checkpoint_sha256=base.sha(directory / "checkpoint.pt"),
                trainable_parameters=trainable_count, trainable_parameter_names=trainable,
                frozen_tensors_bitwise_unchanged=True,
                new_updates=plan["updates"], own_on_policy_states=saved["own_on_policy_states"])
            base.save(directory / "summary.json", result)
            results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    base = module(Path(plan["base_code_root"])/"scripts/vlm_distillation_experiment.py",
                  "_stable_base")
    if (plan["runner_sha256"] != base.sha(__file__)
            or plan["base_source_sha256"] != base.source_hashes()
            or not 60 <= plan["wall_seconds"] <= 600
            or plan["updates"] != 50 or plan["learning_rate"] != .0001
            or set(plan["parents"]) != {"mse", "forward_kl"}):
        raise ValueError("Expected pinned matched short-fit plan")
    base.verify_files(plan["input_sha256"])
    import ssr_opd.vlm_comparison as comparison
    if base.sha(comparison.__file__) != plan["base_source_sha256"][
        "src/ssr_opd/vlm_comparison.py"
    ]:
        raise ValueError("Actual imported head differs from pinned inference code")
    round_module = module(plan["round_runner"], "_stable_round")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    base.save(output/"plan.json", plan)
    deadline = time.time()+plan["wall_seconds"]

    def stop(*_):
        raise TimeoutError("Stable short fit stopped")

    signal.signal(signal.SIGTERM, stop)
    torch.set_num_threads(1)
    try:
        results = fit(plan, output, base, round_module, deadline)
        base.verify_files(plan["input_sha256"])
        base.save(output/"summary.json", dict(results=results, completed_epoch=time.time(),
            teacher_queries=0, native_actions=0, gpu_allocations=0, no_cloud=True))
    except BaseException as exc:
        base.save(output/"error.json", dict(type=type(exc).__name__, message=str(exc)))
        raise


if __name__ == "__main__":
    main()
