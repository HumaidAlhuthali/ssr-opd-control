"""Compare action heads on saved replay without querying a teacher or simulator.

Whole source episodes are held out. The frozen feature statistics are fitted on
the training partition only. Repeated LIBERO starts can occur in different
episodes, so this is an offline conditioning check, not task generalization or
a substitute for closed-loop robotics validation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ssr_opd.config import Config
from ssr_opd.feature_normalization import FeatureStandardizer
from ssr_opd.losses import sampled_forward_cross_entropy
from ssr_opd.policy import Student
from ssr_opd.replay_identity import replay_identities

ARM_SCALE = torch.tensor([20, 20, 20, np.pi, np.pi, np.pi])
ARM_NAMES = ["x_cm", "y_cm", "z_cm", "roll_rad", "pitch_rad", "yaw_rad"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_source_checkpoint(path, *, require_provenance=False):
    path = Path(path).resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if require_provenance and "continuation_version" not in checkpoint:
        raise ValueError(
            "Qualification requires a verified bounded raw replay chain; inspect legacy "
            "replay without --config or with --baselines-only (unqualified)",
        )
    if "continuation_version" in checkpoint:
        from ssr_opd.diagnostic_continuation import load_verified_replay_chain

        if path.name != "checkpoint.pt":
            raise ValueError(
                "Bounded checkpoint must retain its original run directory and binding",
            )
        verified = load_verified_replay_chain(
            path.parent, require_teacher_evidence=require_provenance,
        )
        checkpoint = verified["state"]
        checkpoint["_verified_raw_records"] = verified["raw_records"]
        checkpoint["_source_provenance"] = dict(
            kind="verified-pear-http-replay-v1",
            directory=str(path.parent), checkpoint_sha256=sha256(path),
            integrity_sha256=sha256(path.parent / "continuation-integrity.json"),
            http_response_derivation_verified=verified["http_response_derivation_verified"],
            records={trace["uid"]: trace["record_sha256"]
                     for node in verified["nodes"] for trace in node["traces"]},
        )
    return checkpoint


def validate_replay_configuration(bound_config, checkpoint):
    """Saved embeddings cannot acquire a new camera representation by relabeling config."""
    source_config = Config(**checkpoint["config"])
    for field in ("environment", "suite", "task_id", "student_encoder", "vlm_model",
                  "vlm_revision", "vlm_spatial_side", "vlm_state_encoding", "vlm_history_mode",
                  "robot_action_contract",
                  "train_trials",
                  "hidden", "components", "teacher_context_mode"):
        if getattr(bound_config, field) != getattr(source_config, field):
            raise ValueError(f"Candidate config changes replay interpretation: {field}")
    # These settings define the distribution being fitted, including in the
    # legacy/current-only context mode. Omitted historical options remain
    # unknown; present-day defaults must not be substituted for them.
    from ssr_opd.teacher_protocol import configured_parameters

    for field in ("teacher_model", "teacher_samples", "teacher_history_turns",
                  "teacher_control_contract"):
        if getattr(bound_config, field) != getattr(source_config, field):
            raise ValueError(f"Candidate config changes replay teacher protocol: {field}")
    parameters = configured_parameters(bound_config)
    if parameters != configured_parameters(source_config):
        raise ValueError("Candidate config changes replay teacher sampling parameters")
    actual_parameters = checkpoint.get("teacher_request_parameters")
    if actual_parameters is not None and actual_parameters != dict(
        n=bound_config.teacher_samples, **parameters,
    ):
        raise ValueError("Candidate config differs from the actual diagnostic teacher request")
    settings = checkpoint.get("teacher_diagnostic_settings")
    if settings is not None and settings.get("variant") != "current":
        raise ValueError(
            "Non-current diagnostic prompts cannot qualify the configured teacher protocol; "
            "inspect without --config instead",
        )
    if checkpoint.get("continuation_version", 0) >= 2 or (
        bound_config.teacher_context_mode == "one_transition"
    ):
        from ssr_opd.teacher_protocol import configured_manifest, verify_protocol

        # A saved distribution cannot acquire new history or sampling semantics
        # just by attaching another config to an offline candidate.
        verify_protocol(checkpoint.get("teacher_context_manifest"),
                        configured_manifest(bound_config, require_explicit=True))
    if bound_config.vlm_state_encoding == "continuous":
        from ssr_opd.vlm import encoder_preprocessing_manifest

        manifest = checkpoint.get("encoder_manifest")
        if not isinstance(manifest, dict) or "semantic_dim" not in manifest:
            raise ValueError("Continuous replay needs its complete encoder manifest")
        expected = encoder_preprocessing_manifest(
            bound_config.vlm_model, bound_config.vlm_revision, manifest["semantic_dim"],
            bound_config.vlm_spatial_side, "continuous",
            bound_config.vlm_history_mode,
            bound_config.robot_action_contract,
        )
        if (
            any(manifest.get(key) != value for key, value in expected.items())
            or checkpoint["model_spec"]["feature_dim"] != expected["feature_dim"]
        ):
            raise ValueError("Continuous replay does not match the v4 encoder manifest")


def arm_values(values):
    return dict(zip(ARM_NAMES, values.tolist(), strict=True))


def action_errors(actions, targets):
    residual = (actions[:, None, :6] - targets[:, :, :6]) * ARM_SCALE
    nearest = residual[:, :, :3].square().sum(-1).argmin(-1)
    closest = residual[torch.arange(len(actions)), nearest]
    expected = torch.sign(targets[:, :, 6]).long() + 1
    predicted = (torch.sign(actions[:, 6]).long() + 1)[:, None].expand_as(expected)
    confusion = torch.bincount((expected * 3 + predicted).flatten(), minlength=9).reshape(3, 3)
    return {
        "observations": len(actions),
        "arm_mae_all_teacher_samples": arm_values(residual.abs().mean((0, 1))),
        "arm_mae_nearest_xyz_teacher_sample": arm_values(closest.abs().mean(0)),
        "translation_rmse_nearest_teacher_cm": float(closest[:, :3].square().mean().sqrt()),
        "gripper_confusion_rows_teacher_cols_student_close_hold_open": confusion.tolist(),
        "gripper_in_teacher_sample_support": float((expected == predicted).any(1).float().mean()),
        "gripper_accuracy_against_each_teacher_sample": float(
            (expected == predicted).float().mean()),
    }


def representative_tiny_indices(y, episode_ids, train_ids):
    selected, selected_episodes = [], set()
    for sign in (-1, 1, 0):
        options = [i for i in train_ids if (torch.sign(y[i, :, 6]) == sign).any()]
        options.sort(key=lambda i: -int((torch.sign(y[i, :, 6]) == sign).sum()))
        for index in options:
            if episode_ids[index] not in selected_episodes:
                selected.append(index)
                selected_episodes.add(episode_ids[index])
                break
    for index in train_ids:
        if len(selected) >= 8:
            break
        if episode_ids[index] not in selected_episodes:
            selected.append(index)
            selected_episodes.add(episode_ids[index])
    return selected


def tiny_conditional_mean_probe(x, y, episode_ids, train_ids, seed):
    """A capacity/optimizer control, explicitly not distributional OPD."""
    ids = representative_tiny_indices(y, episode_ids, train_ids)
    features, targets = x[ids], y[ids]
    standardizer = FeatureStandardizer(features.shape[1]).fit(features)
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(features.shape[1], 128), torch.nn.Tanh(),
                                torch.nn.Linear(128, 128), torch.nn.Tanh(),
                                torch.nn.Linear(128, 9))
    normalized = standardizer(features)
    mean_arm = targets[:, :, :6].mean(1)
    gripper_probs = torch.stack([
        (torch.sign(targets[:, :, 6]) == sign).float().mean(1) for sign in (-1, 0, 1)
    ], -1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(1500):
        prediction = model(normalized)
        mse = (prediction[:, :6] - mean_arm).square().mean()
        kl = torch.nn.functional.kl_div(prediction[:, 6:].log_softmax(-1), gripper_probs,
                                        reduction="batchmean")
        loss = mse + kl
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        prediction = model(normalized)
        arm_error = (prediction[:, :6] - mean_arm) * ARM_SCALE
        permuted_error = (model(normalized.roll(1, 0))[:, :6] - mean_arm) * ARM_SCALE
        actions = torch.cat((prediction[:, :6],
                             (prediction[:, 6:].argmax(-1) - 1).float()[:, None]), -1)
    return {
        "indices": ids, "updates": 1500, "objective": "conditional-mean MSE plus gripper KL",
        "training_arm_mae_to_target_mean": arm_values(arm_error.abs().mean(0)),
        "shuffled_arm_mae_to_target_mean": arm_values(permuted_error.abs().mean(0)),
        "teacher_sample_metrics": action_errors(actions, targets),
        "caution": "Capacity check only; averaging incompatible teacher modes is not an OPD policy",
    }


@torch.no_grad()
def saved_data_baselines(
    x, y, examples, train_ids, holdout_ids, alpha, *, proprio_dim=7, identities,
    encoder_manifest=None,
):
    """Simple conditional baselines; their mean actions are not deployment policies."""
    result = {"ridge_alpha": alpha, "predictors": {}}
    targets = torch.cat((y[:, :, :6].mean(1), torch.stack([
        (torch.sign(y[:, :, 6]) == sign).float().mean(1) for sign in (-1, 0, 1)
    ], -1)), -1)
    target_mean = targets[train_ids].mean(0)
    truth = y[holdout_ids]
    nonreset = torch.tensor([identities[i]["step"] != 0 for i in holdout_ids])

    def record(name, predicted):
        actions = torch.cat((predicted[:, :6],
                             (predicted[:, 6:].argmax(-1) - 1).float()[:, None]), -1)
        result["predictors"][name] = {
            "all_holdout": action_errors(actions, truth),
            "nonreset_holdout": action_errors(actions[nonreset], truth[nonreset]),
        }

    record("constant_training_mean", target_mean.expand(len(holdout_ids), -1))
    if encoder_manifest is not None and encoder_manifest.get("state_encoding") == "continuous":
        from ssr_opd.vision_conditioning import camera_feature_ranges

        camera_ids = [index for start, stop in camera_feature_ranges(encoder_manifest)
                      for index in range(start, stop)]
        state_ids = [index for index in range(x.shape[1]) if index not in set(camera_ids)]
        state_features, image_features = x[:, state_ids], x[:, camera_ids]
    else:
        state_features, image_features = x[:, -proprio_dim:], x[:, :-proprio_dim]
    for name, features in (("proprio", state_features),
                           ("vlm", image_features), ("combined", x)):
        norm = FeatureStandardizer(features.shape[1]).fit(features[train_ids])
        train_x = norm(features[train_ids]).double()
        test_x = norm(features[holdout_ids]).double()
        centered_targets = (targets[train_ids] - target_mean).double()
        if train_x.shape[1] > train_x.shape[0]:
            coefficients = train_x.T @ torch.linalg.solve(
                train_x @ train_x.T + alpha * torch.eye(len(train_x), dtype=torch.float64),
                centered_targets,
            )
        else:
            coefficients = torch.linalg.solve(
                train_x.T @ train_x + alpha * torch.eye(train_x.shape[1], dtype=torch.float64),
                train_x.T @ centered_targets,
            )
        record(f"ridge_{name}", (test_x @ coefficients).float() + target_mean)
        distances = torch.cdist(test_x, train_x)
        closest = distances.argmin(-1)
        record(f"nearest_neighbor_{name}", targets[train_ids][closest])
        result["predictors"][f"nearest_neighbor_{name}"]["source_uids"] = [
            examples[train_ids[i]]["uid"] for i in closest.tolist()
        ]
    _, inverse, counts = torch.unique(x, dim=0, return_inverse=True, return_counts=True)
    duplicates = []
    for group in (counts > 1).nonzero().flatten():
        ids = (inverse == group).nonzero().flatten()
        sample_targets = y[ids, :, :6].flatten(0, 1) * ARM_SCALE
        duplicates.append({
            "uids": [examples[i]["uid"] for i in ids.tolist()],
            "arm_std_physical": arm_values(sample_targets.std(0, correction=0)),
            "arm_range_physical": arm_values(sample_targets.max(0).values -
                                             sample_targets.min(0).values),
        })
    result["exact_duplicate_feature_groups"] = duplicates
    result["within_observation_two_sample_arm_abs_difference"] = arm_values(
        ((y[:, 0, :6] - y[:, 1, :6]) * ARM_SCALE).abs().mean(0))
    result["within_observation_gripper_sign_disagreement_fraction"] = float(
        (torch.sign(y[:, 0, 6]) != torch.sign(y[:, 1, 6])).float().mean())
    result["caution"] = (
        "Teacher disagreement may be valid multimodality or teacher error. "
        "Ridge and neighbor means can average incompatible action modes and are diagnostics only."
    )
    return result


def group_split(examples, fraction, seed, *, config):
    groups = [identity["episode_id"] for identity in replay_identities(examples, config)]
    unique = sorted(set(groups))
    if len(unique) < 5:
        raise ValueError("At least five source episodes are required for a grouped holdout")
    rng = np.random.default_rng(seed)
    held_out = set(rng.permutation(unique)[:max(2, round(len(unique) * fraction))])
    train = [i for i, group in enumerate(groups) if group not in held_out]
    holdout = [i for i, group in enumerate(groups) if group in held_out]
    return train, holdout, groups


def make_student(spec, gripper_mode, normalized, features, seed, config=None,
                 encoder_manifest=None):
    """Construct a fresh head; a bound candidate uses the declared run settings."""
    if config is not None and (
        gripper_mode != "categorical" or not normalized
        or config.environment != "pear_libero" or config.student_encoder != "smolvlm"
        or config.student_feature_normalization not in ("auto", "standardize")
    ):
        raise ValueError("Bound conditioning requires the configured standardized hybrid student")
    # The source checkpoint supplies feature/action dimensions, not initialization
    # or covariance settings for a newly fitted candidate or comparison head.
    spec = {key: spec[key] for key in (
        "feature_dim", "action_dim", "kind", "hidden", "components", "image_side"
    ) if key in spec}
    if features.ndim != 2 or features.shape[1] != spec["feature_dim"]:
        raise ValueError("Candidate features differ from the source feature schema")
    if config is not None:
        spec.update(
            hidden=config.hidden, components=config.components,
            mean_initialization=config.student_mean_initialization,
            initial_action_std=config.student_initial_action_std,
            covariance_mode=config.student_covariance_mode,
            fixed_action_std=config.student_fixed_action_std,
        )
    torch.manual_seed(seed)
    spec = {**spec, "gripper_mode": gripper_mode,
            "feature_normalization": "standardize" if normalized else "none"}
    student = Student(**spec)
    if normalized:
        manifest = None
        if config is not None and config.vlm_state_encoding == "continuous":
            from ssr_opd.vlm import encoder_preprocessing_manifest

            if encoder_manifest is None:
                from ssr_opd.robotics_preflight import ENCODER_WIDTHS

                semantic = ENCODER_WIDTHS.get((config.vlm_model, config.vlm_revision))
                if semantic is None:
                    raise ValueError("Continuous fitting requires the saved encoder semantic width")
            else:
                semantic = encoder_manifest["semantic_dim"]
            manifest = encoder_preprocessing_manifest(
                config.vlm_model, config.vlm_revision, semantic,
                config.vlm_spatial_side, config.vlm_state_encoding,
                config.vlm_history_mode,
                config.robot_action_contract,
            )
            if manifest["feature_dim"] != spec["feature_dim"] or (
                encoder_manifest is not None
                and any(encoder_manifest.get(k) != v for k, v in manifest.items())
            ):
                raise ValueError("Continuous fitting differs from the saved encoder schema")
        student.fit_input_normalizer(features, encoder_manifest=manifest)
    return student


def train(student, x, y, updates, batch_size, learning_rate, seed):
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(student.parameters(), lr=learning_rate)
    student.train()
    losses = []
    for _ in range(updates):
        indices = torch.randint(len(x), (batch_size,), generator=generator)
        loss = sampled_forward_cross_entropy(student.distribution(x[indices]), y[indices])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite offline loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    student.eval()
    return {"first_50_mean_nll": float(np.mean(losses[:50])),
            "last_50_mean_nll": float(np.mean(losses[-50:])), "updates": updates}


def paired_episode_gain(differences, episode_ids):
    values = np.asarray(differences, dtype=np.float64)
    grouped = np.array([np.mean(values[np.array(episode_ids) == name])
                        for name in sorted(set(episode_ids))])
    draws = np.random.default_rng(7).choice(
        grouped, size=(2000, len(grouped)), replace=True,
    ).mean(1)
    interval = np.quantile(draws, [0.025, 0.975]).tolist()
    return dict(episode_mean_nll_gain=float(grouped.mean()),
                paired_episode_bootstrap_95_ci=interval, paired_bootstrap_seed=7,
                ci_lower_above_zero=bool(interval[0] > 0))


def proprio_only_inputs(features, train_ids, encoder_manifest):
    """Use only fitting observations to remove all current and prior image information."""
    from ssr_opd.vision_conditioning import camera_feature_ranges

    result, fills = features.clone(), []
    for start, stop in camera_feature_ranges(encoder_manifest):
        mean = features[train_ids, start:stop].mean(0)
        result[:, start:stop] = mean
        fills.append(mean)
    return result, torch.cat(fills)


@torch.no_grad()
def evaluate(student, x, y, episode_ids, seed, *, uids=None, trial_ids=None,
             encoder_manifest=None, instructions=None):
    student.eval()
    distribution = student.distribution(x)
    actions = student.deterministic_action_tensor(x)
    per_state_nll = -distribution.log_prob(y.transpose(0, 1)).mean(0)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(x))
    # Ensure the input control has no accidental fixed points.
    for _ in range(100):
        if not np.any(permutation == np.arange(len(x))):
            break
        permutation = rng.permutation(len(x))
    else:
        permutation = np.roll(np.arange(len(x)), 1)
    permuted_nll = -student.distribution(x[permutation]).log_prob(y.transpose(0, 1)).mean(0)
    gains = (permuted_nll.double() - per_state_nll.double()).numpy()
    episode_gains = np.array([
        np.mean([g for g, episode in zip(gains, episode_ids, strict=True) if episode == name])
        for name in sorted(set(episode_ids))
    ])
    draws = np.random.default_rng(7).choice(
        episode_gains, size=(2000, len(episode_gains)), replace=True).mean(1)
    ci = np.quantile(draws, [0.025, 0.975]).tolist()
    residual = (actions[:, None, :6] - y[:, :, :6]) * ARM_SCALE
    nearest = residual[:, :, :3].square().sum(-1).argmin(-1)
    nearest_residual = residual[torch.arange(len(x)), nearest]
    expected_classes = torch.sign(y[:, :, 6]).long() + 1
    predicted_classes = (torch.sign(actions[:, 6]).long() + 1)[:, None].expand_as(expected_classes)
    confusion = torch.bincount(
        (expected_classes * 3 + predicted_classes).flatten(), minlength=9
    ).reshape(3, 3)
    conditional_classes = torch.stack([
        (expected_classes == index).float().mean(1) for index in range(3)
    ], -1)
    majority = conditional_classes.argmax(-1)
    predicted = predicted_classes[:, 0]
    normalized = student.input_normalizer(x) if student.input_normalizer is not None else x
    saturation = (student.body[0](normalized).abs() > 3).float().mean()
    result = {
        "observations": len(x), "source_episodes": len(set(episode_ids)),
        "matched_nll": float(per_state_nll.mean()), "permuted_nll": float(permuted_nll.mean()),
        "conditioning": {
            "episode_mean_nll_gain": float(episode_gains.mean()),
            "paired_episode_bootstrap_95_ci": ci,
            "paired_bootstrap_seed": 7,
            "ci_lower_above_zero": bool(ci[0] > 0),
            "episode_gains": episode_gains.tolist(), "permutation": permutation.tolist(),
            "warning": "NLL is not comparable across continuous and categorical gripper heads",
        },
        "arm_mae_all_teacher_samples": arm_values(residual.abs().mean((0, 1))),
        "arm_mae_nearest_xyz_teacher_sample": arm_values(nearest_residual.abs().mean(0)),
        "translation_rmse_nearest_teacher_cm": float(
            nearest_residual[:, :3].square().mean().sqrt()),
        "predicted_arm_std": arm_values((actions[:, :6] * ARM_SCALE).std(0, correction=0)),
        "gripper_confusion_rows_teacher_cols_student_close_hold_open": confusion.tolist(),
        "gripper_accuracy_against_each_teacher_sample": float(
            (expected_classes == predicted_classes).float().mean()),
        "gripper_accuracy_against_teacher_sample_majority": float(
            (majority == predicted).float().mean()),
        "gripper_in_teacher_sample_support": float(
            (expected_classes == predicted_classes).any(1).float().mean()),
        "first_tanh_saturated_fraction": float(saturation),
        "deterministic_gripper_value_counts": {
            str(float(v)): int((actions[:, 6] == v).sum()) for v in actions[:, 6].unique()
        } if student.gripper_mode == "categorical" else {"continuous": len(x)},
    }
    if uids is not None and trial_ids is not None:
        result["observation_records"] = [
            {"uid": uid, "episode_id": episode, "trial_id": trial,
             "matched_nll": float(per_state_nll[index]),
             "permuted_nll": float(permuted_nll[index]),
             "permuted_from_uid": uids[permutation[index]]}
            for index, (uid, episode, trial) in enumerate(
                zip(uids, episode_ids, trial_ids, strict=True))
        ]
    if encoder_manifest is not None and instructions is not None:
        from ssr_opd.vision_conditioning import (
            camera_feature_ranges,
            camera_permutation,
            shuffle_camera_features,
        )

        masks = (x[:, -1].cpu().numpy()
                 if encoder_manifest.get("history_mode") == "one_transition" else None)
        camera_order = camera_permutation(instructions, history_valid=masks, seed=seed)
        swapped = shuffle_camera_features(
            x, encoder_manifest, instructions=instructions, permutation=camera_order,
        )
        camera_nll = -student.distribution(swapped).log_prob(y.transpose(0, 1)).mean(0)
        differences = (camera_nll.double() - per_state_nll.double()).cpu().numpy()
        grouped = np.array([np.mean([value for value, episode in zip(
            differences, episode_ids, strict=True,
        ) if episode == name]) for name in sorted(set(episode_ids))])
        draws = np.random.default_rng(7).choice(
            grouped, size=(2000, len(grouped)), replace=True,
        ).mean(1)
        interval = np.quantile(draws, [0.025, 0.975]).tolist()
        result["camera_conditioning"] = dict(
            kind="camera-only-permutation-v1", feature_schema=encoder_manifest["feature_schema"],
            camera_ranges=[list(pair) for pair in camera_feature_ranges(encoder_manifest)],
            episode_mean_nll_gain=float(grouped.mean()),
            paired_episode_bootstrap_95_ci=interval, paired_bootstrap_seed=7,
            ci_lower_above_zero=bool(interval[0] > 0),
            observations=[dict(
                uid=uid, episode_id=episode, trial_id=trial,
                matched_nll=float(per_state_nll[index]),
                camera_permuted_nll=float(camera_nll[index]),
                permuted_from_uid=uids[camera_order[index]],
                instruction_sha256=hashlib.sha256(instructions[index].encode()).hexdigest(),
                history_valid=int(masks[index]) if masks is not None else 0,
            ) for index, (uid, episode, trial) in enumerate(zip(
                uids, episode_ids, trial_ids, strict=True,
            ))],
            limitation="Input intervention, not a physically valid alternate observation",
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=1200)
    parser.add_argument("--tiny-updates", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--candidate", choices=("all", "hybrid-standardized"), default="all")
    parser.add_argument("--config", type=Path,
                        help="Bind candidate and conditioning evidence to a resolved run config")
    args = parser.parse_args()
    if min(args.updates, args.tiny_updates, args.batch_size) < 1:
        raise ValueError("Updates and batch size must be positive")
    if (not 0 < args.holdout_fraction < 0.5 or args.learning_rate <= 0
            or not np.isfinite(args.ridge_alpha) or args.ridge_alpha <= 0):
        raise ValueError("Invalid holdout fraction or learning rate")
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory to preserve diagnostic provenance")
    torch.set_num_threads(1)
    bound_config = Config.load(args.config) if args.config else None
    if (
        bound_config is not None and args.candidate != "hybrid-standardized"
        and not args.baselines_only
    ):
        raise ValueError(
            "Bound evidence requires --candidate hybrid-standardized; "
            "omit --config for comparisons across incompatible architectures"
        )
    qualification_requested = bound_config is not None and not args.baselines_only
    checkpoint = load_source_checkpoint(
        args.checkpoint, require_provenance=qualification_requested,
    )
    source_binding = None
    if bound_config is not None:
        from ssr_opd.robotics_preflight import canonical_config_sha256, source_hashes

        validate_replay_configuration(bound_config, checkpoint)
        source_binding = source_hashes(bound_config)
    examples = checkpoint["replay"]
    x = torch.stack([e["features"] for e in examples]).float()
    if x.ndim != 2 or x.shape[1] != checkpoint["model_spec"]["feature_dim"]:
        raise ValueError("Replay feature dimensions differ from the checkpoint's feature schema")
    y = torch.stack([e["values"] for e in examples]).float()
    identities = replay_identities(examples, checkpoint["config"])
    train_ids, holdout_ids, episode_ids = group_split(
        examples, args.holdout_fraction, args.seed, config=checkpoint["config"],
    )
    trial_ids = [identity["trial_id"] for identity in identities]
    raw_records = checkpoint.get("_verified_raw_records")
    if qualification_requested:
        if len({episode_ids[i] for i in holdout_ids}) < 3:
            raise ValueError("Qualification requires at least three reserved source episodes")
        if not raw_records or checkpoint["_source_provenance"][
            "http_response_derivation_verified"
        ] is not True:
            raise ValueError("Qualification requires verified PEAR HTTP response derivation")
        from ssr_opd.vision_conditioning import camera_permutation

        for ids in (train_ids, holdout_ids):
            camera_permutation(
                [raw_records[examples[i]["uid"]]["observation"].context["instruction"]
                 for i in ids],
                history_valid=(x[ids, -1].numpy()
                               if bound_config.vlm_history_mode == "one_transition" else None),
                seed=args.seed + 2,
            )
    args.output.mkdir(parents=True)
    report = {
        "schema_version": 1, "source_checkpoint_sha256": sha256(args.checkpoint),
        "source_checkpoint": str(args.checkpoint.resolve()),
        "source_updates": checkpoint["updates"], "source_labels": checkpoint["total_labels"],
        "replay_identity_sources": sorted({identity["source"] for identity in identities}),
        "raw_replay_chain_verified": "continuation_version" in checkpoint,
        "qualification_evidence_requested": qualification_requested,
        "inspection_only": not qualification_requested,
        "http_response_derivation_verified": checkpoint.get("_source_provenance", {}).get(
            "http_response_derivation_verified", False,
        ),
        "source_provenance": checkpoint.get("_source_provenance"),
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "split": {"train_indices": train_ids, "holdout_indices": holdout_ids,
                  "train_episode_ids": sorted({episode_ids[i] for i in train_ids}),
                  "holdout_episode_ids": sorted({episode_ids[i] for i in holdout_ids})},
        "limitations": ["Saved replay only; no new teacher queries or simulator steps",
                        "Episodes are disjoint; the same LIBERO initial trial can recur",
                        "No closed-loop task competence established by these diagnostics",
                        "Legacy sources cannot establish HTTP response-to-target derivation"],
        "candidates": {},
    }
    if args.baselines_only:
        report["saved_data_baselines"] = saved_data_baselines(
            x, y, examples, train_ids, holdout_ids, args.ridge_alpha,
            proprio_dim=(11 if Config(**checkpoint["config"]).vlm_state_encoding == "continuous"
                         else 7), identities=identities,
            encoder_manifest=checkpoint.get("encoder_manifest"))
        report["tiny_conditional_mean_probe"] = tiny_conditional_mean_probe(
            x, y, episode_ids, train_ids, args.seed)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"report": str((args.output / "report.json").resolve()),
                          "tiny_conditional_mean_probe": report["tiny_conditional_mean_probe"]}))
        return
    for gripper in ("continuous", "categorical"):
        for normalized in (False, True):
            if args.candidate == "hybrid-standardized" and (
                gripper != "categorical" or not normalized
            ):
                continue
            name = f"{gripper}-{'standardized' if normalized else 'raw'}"
            model = make_student(checkpoint["model_spec"], gripper, normalized,
                                 x[train_ids], args.seed, config=bound_config,
                                 encoder_manifest=checkpoint.get("encoder_manifest"))
            if normalized:
                model.input_normalizer.calibration_metadata.update(
                    training_trial_ids=sorted({trial_ids[i] for i in train_ids}),
                    calibration_episode_ids=sorted({episode_ids[i] for i in train_ids}),
                    source="training-partition replay observations; not evaluation observations",
                )
            initial_state = copy.deepcopy(model.state_dict())
            initial_path = args.output / f"{name}-initial.pt"
            initial = dict(
                model_spec=model.spec, model=initial_state,
                input_calibration=getattr(model.input_normalizer, "calibration_metadata", None),
                source_checkpoint_sha256=report["source_checkpoint_sha256"],
                source_provenance=checkpoint.get("_source_provenance"), offline_updates=0,
                initialization_kind="fresh-before-first-update",
                train_indices=train_ids, holdout_indices=holdout_ids,
            )
            if bound_config is not None:
                initial.update(config=bound_config.to_dict(), source_sha256=source_binding,
                               encoder_manifest=checkpoint.get("encoder_manifest"),
                               teacher_context_manifest=checkpoint.get("teacher_context_manifest"))
            torch.save(initial, initial_path)
            initial_sha = sha256(initial_path)
            training = train(model, x[train_ids], y[train_ids], args.updates,
                             args.batch_size, args.learning_rate, args.seed + 1)
            result = {"architecture": "hybrid-gripper-standardized-v1"
                      if gripper == "categorical" and normalized else name,
                      "training": training}
            for partition, ids in (("train", train_ids), ("holdout", holdout_ids)):
                result[partition] = evaluate(model, x[ids], y[ids],
                                             [episode_ids[i] for i in ids], args.seed + 2,
                                             uids=[examples[i]["uid"] for i in ids],
                                             trial_ids=[trial_ids[i] for i in ids],
                                             encoder_manifest=(checkpoint.get("encoder_manifest")
                                                               if raw_records else None),
                                             instructions=([raw_records[examples[i]["uid"]][
                                                 "observation"].context["instruction"] for i in ids]
                                                 if raw_records else None))
            proprio_control = None
            if qualification_requested:
                masked, fills = proprio_only_inputs(x, train_ids, checkpoint["encoder_manifest"])
                control_model = Student(**model.spec)
                control_model.load_state_dict(initial_state, strict=True)
                control_training = train(
                    control_model, masked[train_ids], y[train_ids], args.updates,
                    args.batch_size, args.learning_rate, args.seed + 1,
                )
                control_result = evaluate(
                    control_model, masked[holdout_ids], y[holdout_ids],
                    [episode_ids[i] for i in holdout_ids], args.seed + 2,
                    uids=[examples[i]["uid"] for i in holdout_ids],
                    trial_ids=[trial_ids[i] for i in holdout_ids],
                )
                rows = [dict(
                    uid=vision["uid"], episode_id=vision["episode_id"],
                    trial_id=vision["trial_id"], matched_nll=vision["matched_nll"],
                    proprio_only_nll=state_only["matched_nll"],
                ) for vision, state_only in zip(
                    result["holdout"]["observation_records"],
                    control_result["observation_records"], strict=True,
                )]
                control_path = args.output / f"{name}-proprio-only.pt"
                torch.save(dict(model_spec=control_model.spec, model=control_model.state_dict(),
                                image_fill_values=fills, initial_checkpoint_sha256=initial_sha,
                                train_indices=train_ids, updates=args.updates), control_path)
                physical = control_result["arm_mae_all_teacher_samples"]
                proprio_control = dict(
                    kind="fitted-proprio-only-nll-v1", image_replacement="fit-only-mean",
                    fit_episode_ids=report["split"]["train_episode_ids"],
                    calibration_episode_ids=report["split"]["train_episode_ids"],
                    updates=args.updates, batch_size=args.batch_size,
                    learning_rate=args.learning_rate, seed=args.seed + 1,
                    fit_uids=[examples[i]["uid"] for i in train_ids],
                    image_fill_sha256=hashlib.sha256(fills.numpy().tobytes()).hexdigest(),
                    initial_checkpoint_sha256=initial_sha,
                    control_checkpoint=dict(path=str(control_path.resolve()),
                                            sha256=sha256(control_path)),
                    model_spec=control_model.spec, training=control_training,
                    matched_training_budget=dict(updates=args.updates, batch_size=args.batch_size,
                                                 learning_rate=args.learning_rate,
                                                 minibatch_seed=args.seed + 1),
                    observations=rows,
                    **paired_episode_gain([r["proprio_only_nll"] - r["matched_nll"] for r in rows],
                                          [r["episode_id"] for r in rows]),
                    physical_errors=dict(
                        translation_mae_cm=[physical[key] for key in ARM_NAMES[:3]],
                        rotation_mae_rad=[physical[key] for key in ARM_NAMES[3:]],
                        gripper_confusion=control_result[
                            "gripper_confusion_rows_teacher_cols_student_close_hold_open"],
                    ),
                )
                result["proprio_control"] = proprio_control
            destination = args.output / f"{name}.pt"
            saved = {"model_spec": model.spec, "model": model.state_dict(),
                     "input_calibration": getattr(
                         model.input_normalizer, "calibration_metadata", None),
                     "source_checkpoint_sha256": report["source_checkpoint_sha256"],
                     "train_indices": train_ids, "holdout_indices": holdout_ids,
                     "offline_updates": training["updates"],
                     "source_updates": report["source_updates"],
                     "source_labels": report["source_labels"],
                     "counts_provenance": {
                         "offline_updates": "Optimizer steps fitting this fresh candidate head",
                         "source_updates": "Optimizer steps in the source robotics checkpoint",
                         "source_labels": "Labeled observations in the source robotics run",
                         "fit_observations": len(train_ids),
                         "heldout_observations": len(holdout_ids),
                         "teacher_samples_per_observation": y.shape[1],
                         "new_teacher_queries": 0,
                         "new_simulator_steps": 0,
                         "note": "Source updates are not candidate training updates",
                     },
                     "offline_only": True}
            saved["source_provenance"] = checkpoint.get("_source_provenance")
            saved["training_protocol"] = dict(updates=args.updates, batch_size=args.batch_size,
                                              learning_rate=args.learning_rate, seed=args.seed + 1)
            saved["initial_checkpoint_sha256"] = initial_sha
            saved["initial_checkpoint_path"] = str(initial_path.resolve())
            if bound_config is not None:
                saved["config"] = bound_config.to_dict()
                saved["source_sha256"] = source_binding
                if checkpoint.get("teacher_context_manifest") is not None:
                    saved["teacher_context_manifest"] = checkpoint["teacher_context_manifest"]
                if bound_config.vlm_state_encoding == "continuous":
                    saved["encoder_manifest"] = checkpoint["encoder_manifest"]
            torch.save(saved, destination)
            result["checkpoint_sha256"] = sha256(destination)
            result["checkpoint_path"] = str(destination.resolve())
            report["candidates"][name] = result
            if bound_config is not None and gripper == "categorical" and normalized:
                physical = result["holdout"]["arm_mae_all_teacher_samples"]
                evidence = {
                    "schema_version": 1, "architecture": "hybrid-gripper-standardized-v1",
                    "config_sha256": canonical_config_sha256(bound_config),
                    "checkpoint_sha256": result["checkpoint_sha256"],
                    "source_sha256": source_binding,
                    "source_provenance": checkpoint.get("_source_provenance"),
                    "camera_conditioning": result["holdout"].get("camera_conditioning"),
                    "proprio_control": proprio_control,
                    "training_protocol": saved["training_protocol"],
                    "initial_checkpoint_sha256": initial_sha,
                    "initial_checkpoint_path": str(initial_path.resolve()),
                    "fit_episode_ids": report["split"]["train_episode_ids"],
                    "calibration_episode_ids": report["split"]["train_episode_ids"],
                    "observations": result["holdout"]["observation_records"],
                    "physical_errors": {
                        "translation_mae_cm": [physical[key] for key in ARM_NAMES[:3]],
                        "rotation_mae_rad": [physical[key] for key in ARM_NAMES[3:]],
                        "gripper_confusion": result["holdout"][
                            "gripper_confusion_rows_teacher_cols_student_close_hold_open"],
                    },
                }
                (args.output / "conditioning.json").write_text(
                    json.dumps(evidence, indent=2) + "\n")
            print(json.dumps({"candidate": name, "holdout": {
                k: v for k, v in result["holdout"].items() if k != "observation_records"
            }}), flush=True)
    # Cover rare gripper signs before filling with distinct training episodes.
    # Close commands may be paired with hold: support accuracy handles that
    # stochastic target honestly instead of treating either sample as an oracle.
    tiny_ids = representative_tiny_indices(y, episode_ids, train_ids)
    tiny = make_student(checkpoint["model_spec"], "categorical", True, x[tiny_ids], args.seed,
                        config=bound_config, encoder_manifest=checkpoint.get("encoder_manifest"))
    tiny_training = train(tiny, x[tiny_ids], y[tiny_ids], args.tiny_updates,
                          len(tiny_ids), args.learning_rate, args.seed + 1)
    report["tiny_overfit"] = {
        "training": tiny_training, "indices": tiny_ids,
        "metrics": evaluate(tiny, x[tiny_ids], y[tiny_ids],
                            [episode_ids[i] for i in tiny_ids], args.seed + 2),
    }
    report["robotics_pilots_completed"] = False
    report["long_run_authorized_by_this_report"] = False
    if bound_config is not None:
        if source_binding != source_hashes(bound_config):
            raise RuntimeError("Source changed during diagnostics; candidate evidence is stale")
        report["config_sha256"] = canonical_config_sha256(bound_config)
        report["source_sha256"] = source_binding
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str((args.output / "report.json").resolve()),
                      "tiny_overfit": report["tiny_overfit"]}), flush=True)


if __name__ == "__main__":
    main()
