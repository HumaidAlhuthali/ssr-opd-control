#!/usr/bin/env python3
"""CPU-only reset-calibration audit on archived training-trial observations.

No simulator, teacher, optimizer, or policy actions are invoked. Comparisons use
one fixed randomly initialized student trunk and predefined physical/pixel units.

This diagnostic freezes the transitional continuous-v3, 2122D schema. Once the
production encoder advances to v4, use --cached-only to inspect its saved evidence.
Old reset records omit native gripper commands and cannot be silently upgraded.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from ssr_opd.feature_normalization import FeatureStandardizer
from ssr_opd.policy import Student
from ssr_opd.types import Observation
from ssr_opd.vlm import SMOLVLM_MODEL, SMOLVLM_REVISION, FrozenVLMEncoder

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = {
    "semantic": (0, 576),
    "agentview_rgb": (576, 1344),
    "wrist_rgb": (1344, 2112),
    "xyz": (2112, 2115),
    "sin_cos_rpy": (2115, 2121),
    "gripper_width": (2121, 2122),
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_records(evaluation_root, reset_file):
    records = []
    for path in sorted(evaluation_root.glob("evaluation-*/turn-*.json")):
        raw = json.loads(path.read_text())["before"]
        images = []
        for image in raw["images"]:
            data = (evaluation_root / image["path"]).read_bytes()
            if sha256(data) != image["sha256"]:
                raise ValueError(f"Modified image for {path}")
            images.append(data)
        records.append(dict(
            id=str(path.relative_to(evaluation_root)), role="recorded_student_state",
            state=raw["state"], instruction=raw["instruction"], images=images,
        ))
    for raw in json.loads(reset_file.read_text()):
        if raw["step"] != 0:
            continue
        if not 0 <= raw["trial"] < 10:
            raise ValueError("Only training trials 0 through 9 are allowed")
        # Do not copy privileged_diagnostic_only fields into any encoder input.
        records.append(dict(
            id=f"training-reset-{raw['trial']}", role="training_reset", trial=raw["trial"],
            state=raw["state"], instruction=raw["instruction"],
            images=[Path(path).read_bytes() for path in raw["images"]],
        ))
    if len({r["trial"] for r in records if r["role"] == "training_reset"}) != 10:
        raise ValueError("Expected ten unique training resets")
    if not any(r["role"] == "recorded_student_state" for r in records):
        raise ValueError("No archived student states found")
    return records


def cache_identity(records):
    return dict(
        encoder_source_sha256=sha256((ROOT / "src/ssr_opd/vlm.py").read_bytes()),
        model=SMOLVLM_MODEL, revision=SMOLVLM_REVISION,
        device="cpu", spatial_side=16, state_encoding="continuous",
        records=[{**{k: v for k, v in r.items() if k != "images"},
                  "image_sha256": [sha256(image) for image in r["images"]]}
                 for r in records],
    )


def encode_records(records, output):
    identity = cache_identity(records)
    cache_file = output / "features.pt"
    if cache_file.exists():
        cached = torch.load(cache_file, map_location="cpu", weights_only=False)
        if cached["identity"] != identity:
            raise ValueError("Cached features do not match the current encoder and inputs")
        return cached["features"], cached["encoder_manifest"], identity
    encoder = FrozenVLMEncoder(
        device="cpu", spatial_side=16, state_encoding="continuous",
        cache_dir=str(ROOT / "external/huggingface/hub"),
    )
    if encoder.feature_dim != 2122:
        raise ValueError("Historical v3 diagnostic requires 2122D; use --cached-only")
    features = []
    for index, record in enumerate(records):
        observation = Observation(np.zeros(2122, dtype=np.float32), dict(
            state=record["state"], instruction=record["instruction"],
            images=[base64.b64encode(raw).decode("ascii") for raw in record["images"]],
        ))
        features.append(torch.from_numpy(encoder.encode(observation)))
        print(f"encoded {index + 1}/{len(records)} {record['id']}", flush=True)
    features = torch.stack(features)
    torch.save(dict(identity=identity, features=features, encoder_manifest=encoder.manifest),
               cache_file)
    return features, encoder.manifest, identity


def descriptive(values):
    values = values.detach().float()
    return dict(
        rms=float(values.square().mean().sqrt()),
        max_abs=float(values.abs().max()),
        abs_gt_3_fraction=float((values.abs() > 3).float().mean()),
        abs_gt_10_fraction=float((values.abs() > 10).float().mean()),
    )


def tanh_metrics(preactivation):
    derivative = 1 - preactivation.tanh().square()
    saturated = (preactivation.abs() > 3).float()
    return dict(
        **descriptive(preactivation),
        mean_tanh_derivative=float(derivative.mean()),
        derivative_lt_001_fraction=float((derivative < .01).float().mean()),
        max_state_saturated_fraction=float(saturated.mean(1).max()),
        states_with_at_least_half_units_saturated=int((saturated.mean(1) >= .5).sum()),
    )


def prescribed_statistics(mean, scale, pixels=False, proprio=False):
    mean, scale = mean.clone(), scale.clone()
    if pixels:
        mean[576:2112], scale[576:2112] = .5, .5
    if proprio:
        # XYZ are already in 20cm units. Preserve reset centering and use that
        # unit, without claiming the robot workspace has a hard +/-20cm bound.
        scale[2112:2115] = 1
        mean[2115:2121], scale[2115:2121] = 0, 1
        mean[2121:], scale[2121:] = .5, .5
    return mean, scale


@torch.no_grad()
def analyze(features, records, encoder_manifest, identity, seed):
    torch.manual_seed(seed)
    student = Student(
        2122, 7, "samples", hidden=128, components=4,
        gripper_mode="categorical", feature_normalization="standardize",
        mean_initialization="zero", initial_action_std=[.25] * 3 + [.001] * 3,
        covariance_mode="fixed", fixed_action_std=[.25] * 3 + [.001] * 3,
    ).eval()
    linear = student.body[0]
    state_indices = [i for i, row in enumerate(records)
                     if row["role"] == "recorded_student_state"]
    reset_indices = {row["trial"]: i for i, row in enumerate(records)
                     if row["role"] == "training_reset"}
    observed = features[state_indices]
    report = dict(
        purpose="Reset-only calibration mechanism diagnostic, not a trained-policy evaluation",
        schema_note=(
            "Historical transitional continuous 10D proprio v3, 2122 total features. "
            "Replaced by command-aware 11D proprio v4 (2123D). "
            "Not a trained candidate or authorization to run OPD."
        ),
        restrictions=dict(teacher_queries=0, optimizer_updates=0, simulator_steps=0,
                          privileged_features=False, train_trials=list(range(10))),
        policy_seed=seed, student_spec=student.spec,
        encoder_manifest=encoder_manifest, feature_identity=identity,
        input_counts=dict(recorded_student_states=len(observed), unique_training_resets=10),
        blocks=BLOCKS,
        prescribed_scaling=dict(
            semantic="unchanged reset mean/std with minimum scale .05",
            pixels="known [0,1] range: center .5, scale .5",
            xyz="reset-centered in fixed 20cm units (scale 1 after encoder /20)",
            sin_cos_rpy="known [-1,1] range: center 0, scale 1",
            gripper_width="encoded width/8: center .5, scale .5",
        ),
        scenarios={},
    )
    for count in (1, 3, 10):
        ids = [reset_indices[i] for i in range(count)]
        if count == 1:
            ids *= 2
        normalizer = FeatureStandardizer(2122, min_scale=.05).fit(features[ids])
        scenario = dict(
            unique_reset_count=count, calibration_rows=len(ids),
            minimum_scale_fraction=float((normalizer.scale <= .0500001).float().mean()),
            scale_by_block={name: descriptive(normalizer.scale[start:end])
                            for name, (start, end) in BLOCKS.items()},
            comparisons={},
        )
        for variant, pixels, proprio in (
            ("empirical_all", False, False),
            ("prescribed_pixels_only", True, False),
            ("prescribed_proprio_only", False, True),
            ("prescribed_pixels_and_proprio", True, True),
        ):
            mean, scale = prescribed_statistics(normalizer.mean, normalizer.scale,
                                                pixels=pixels, proprio=proprio)
            z = (observed - mean) / scale
            preactivation = linear(z)
            contributions = {
                name: z[:, start:end] @ linear.weight[:, start:end].T
                for name, (start, end) in BLOCKS.items()
            }
            scenario["comparisons"][variant] = dict(
                first_layer=tanh_metrics(preactivation),
                standardized_features_by_block={
                    name: descriptive(z[:, start:end])
                    for name, (start, end) in BLOCKS.items()
                },
                first_layer_contributions_by_block={
                    name: dict(
                        **descriptive(contribution),
                        without_block_saturated_fraction=float((
                            (preactivation - contribution).abs() > 3
                        ).float().mean()),
                    ) for name, contribution in contributions.items()
                },
                per_state=[dict(
                    id=records[source_index]["id"],
                    saturated_fraction=float((preactivation[i].abs() > 3).float().mean()),
                    mean_tanh_derivative=float((1 - preactivation[i].tanh().square()).mean()),
                    preactivation_rms=float(preactivation[i].square().mean().sqrt()),
                ) for i, source_index in enumerate(state_indices)],
            )
        report["scenarios"][f"{count}_unique_resets"] = scenario
    return report


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, default=ROOT / (
        "runs/diagnostic-20261130/fixed-candidate-robot-eval-v1"))
    parser.add_argument("--reset-file", type=Path,
                        default=ROOT / "runs/vlm-signal/observations.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/vlm-signal/reset-normalization-v1")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cached-only", action="store_true",
                        help="Reanalyze immutable historical features without an encoder")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.cached_only:
        cached = torch.load(args.output / "features.pt", map_location="cpu", weights_only=False)
        features, manifest, identity = (
            cached["features"], cached["encoder_manifest"], cached["identity"],
        )
        if features.shape[1] != 2122 or not manifest["feature_schema"].endswith("-v3"):
            raise ValueError("Expected historical 2122D continuous-v3 cached features")
        records = identity["records"]
    else:
        records = load_records(args.evaluation_root, args.reset_file)
        features, manifest, identity = encode_records(records, args.output)
    report = analyze(features, records, manifest, identity, args.seed)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for count, scenario in report["scenarios"].items():
        print(count, json.dumps({
            variant: value["first_layer"]
            for variant, value in scenario["comparisons"].items()
        }), flush=True)


if __name__ == "__main__":
    main()
