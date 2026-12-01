"""Read-only representation probes on real robot cameras, never policy training.

Privileged object coordinates are diagnostic targets only. They are neither
teacher labels nor student policy inputs, and no solver or OPD run is created.
All captured observations use training trials 0..9 and fixed small probe motions.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def capture(output):
    import numpy as np

    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external/pear")]
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / ".venv-sim/etc/libero"))
    from ssr_opd.robot_sim import RobotSimulation

    output.mkdir(parents=True, exist_ok=True)
    records = []
    for trial in range(10):
        env = RobotSimulation("libero_spatial", 0, trial)
        try:
            for step in range(4):
                if step:
                    # Identical bounded motions across starts, not grasp waypoints.
                    delta = ((0, 0, 3), (3, 0, 0), (0, 3, 0))[step - 1]
                    env.step(
                        dict(
                            arm=dict(
                                zip(
                                    ("x", "y", "z", "roll", "pitch", "yaw"),
                                    (*delta, 0, 0, 0),
                                    strict=True,
                                )
                            ),
                            gripper=dict(width=0),
                        )
                    )
                result = env.result()
                paths = []
                for camera, im in zip(("agentview", "wrist"), result["images"], strict=True):
                    path = output / f"trial{trial}-step{step}-{camera}.png"
                    im.save(path)
                    paths.append(str(path.resolve()))
                obs = env.observation
                targets = {
                    key: (np.asarray(obs[key]) * 100).tolist()
                    for key in (
                        "akita_black_bowl_1_pos",
                        "akita_black_bowl_2_pos",
                        "plate_1_pos",
                        "glazed_rim_porcelain_ramekin_1_pos",
                        "robot0_eef_pos",
                    )
                }
                records.append(
                    dict(
                        trial=trial,
                        step=step,
                        images=paths,
                        state=result["state"],
                        instruction=result["instruction"],
                        privileged_diagnostic_only=targets,
                    )
                )
                print(json.dumps(dict(captured_trial=trial, step=step)), flush=True)
        finally:
            env.close()
    (output / "observations.json").write_text(json.dumps(records, indent=2) + "\n")


def inputs_for(encoder, context, image_variant="original"):
    import torch
    from PIL import Image

    images = [Image.open(path).convert("RGB") for path in context["images"]]
    if image_variant == "gray":
        images = [Image.new("RGB", im.size, (127, 127, 127)) for im in images]
    elif image_variant == "blank_agentview":
        images[0] = Image.new("RGB", images[0].size, (127, 127, 127))
    elif image_variant == "blank_wrist":
        images[1] = Image.new("RGB", images[1].size, (127, 127, 127))
    prompt = encoder.processor.apply_chat_template(
        [
            dict(
                role="user",
                content=[
                    dict(type="text", text="Robot agentview camera:"),
                    dict(type="image"),
                    dict(type="text", text="Robot wrist camera:"),
                    dict(type="image"),
                    dict(
                        type="text",
                        text="Task: "
                        + context["instruction"]
                        + "\nRobot state (centimeters and radians): "
                        + json.dumps(context["state"])
                        + "\nChoose the next robot motion to complete the task.",
                    ),
                ],
            )
        ],
        add_generation_prompt=True,
        tokenize=False,
    )
    inputs = encoder.processor(text=prompt, images=images, return_tensors="pt").to(encoder.device)
    inputs["pixel_values"] = inputs["pixel_values"].to(encoder.model.dtype)
    with torch.inference_mode():
        output = encoder.model.model(**inputs, use_cache=False, return_dict=True)
    hidden = output.last_hidden_state[0].float().cpu()
    image_features = output.image_hidden_states.float().cpu()
    image_mask = (inputs["input_ids"][0] == encoder.model.config.image_token_id).cpu()
    valid = inputs["attention_mask"][0].bool().cpu()
    image_grid = image_features.shape[1]
    side = round(image_grid**0.5)
    if side * side != image_grid:
        raise ValueError(f"Unexpected nonsquare image token grid: {image_grid}")
    patches = image_features.reshape(2, side, side, -1).permute(0, 3, 1, 2)
    pools = {
        "last_token": hidden[valid][-1],
        "mean_valid_tokens": hidden[valid].mean(0),
        "mean_text_tokens": hidden[valid & ~image_mask].mean(0),
        "contextual_image_means": hidden[image_mask]
        .reshape(2, -1, hidden.shape[-1])
        .mean(1)
        .flatten(),
        "vision_image_means": image_features.mean(1).flatten(),
        "vision_spatial_2x2": torch.nn.functional.adaptive_avg_pool2d(patches, (2, 2)).flatten(),
        "vision_spatial_4x4": torch.nn.functional.adaptive_avg_pool2d(patches, (4, 4)).flatten(),
    }
    metadata = dict(
        sequence_length=int(valid.sum()),
        image_tokens=int(image_mask.sum()),
        image_feature_shape=list(image_features.shape),
        input_pixel_shape=list(inputs["pixel_values"].shape),
        last_tokens=encoder.processor.tokenizer.convert_ids_to_tokens(
            inputs["input_ids"][0, -10:].tolist()
        ),
    )
    return pools, metadata


def ridge_probe(features, targets, groups):
    """Leave-one-training-start-out diagnostic; fixed ridge, no tuning on errors."""
    import numpy as np
    import torch

    predictions, truth, constant = [], [], []
    for heldout in sorted(set(groups)):
        train = torch.tensor([g != heldout for g in groups])
        test = ~train
        x, y = features[train].double(), targets[train].double()
        mean, scale = x.mean(0), x.std(0, correction=0).clamp_min(0.05)
        x = (x - mean) / scale
        z = (features[test].double() - mean) / scale
        y_mean = y.mean(0)
        # Dual ridge avoids inverting a huge patch-feature covariance.
        alpha = 10.0
        w = x.T @ torch.linalg.solve(x @ x.T + alpha * torch.eye(len(x), dtype=x.dtype), y - y_mean)
        predictions.append(z @ w + y_mean)
        truth.append(targets[test].double())
        constant.append(y_mean.expand(int(test.sum()), -1))
    prediction, truth, constant = map(torch.cat, (predictions, truth, constant))
    error, null = prediction - truth, constant - truth
    return dict(
        ridge_alpha=10.0,
        mse_cm2=float(error.square().mean()),
        mae_per_coordinate_cm=error.abs().mean(0).tolist(),
        constant_mse_cm2=float(null.square().mean()),
        fraction_mse_improvement=float(1 - error.square().sum() / null.square().sum()),
        finite=bool(np.isfinite(prediction.numpy()).all()),
    )


def spatial_controls(output):
    """Compare frozen pooling with information directly present in camera pixels."""
    import numpy as np
    import torch
    from PIL import Image

    torch.set_num_threads(1)
    records = json.loads((output / "observations.json").read_text())
    saved = torch.load(output / "features.pt", weights_only=True)
    features = {
        name: matrix
        for name, matrix in saved["features"].items()
        if name
        in ("last_token", "contextual_image_means", "vision_spatial_2x2", "vision_spatial_4x4")
    }
    for name, matrix in list(features.items()):
        if name != "last_token":
            dim = matrix.shape[-1] // 2
            features[name + "_agentview"] = matrix[:, :dim]
            features[name + "_wrist"] = matrix[:, dim:]
    # All resolutions are reported; none is selected by a held-out robotics score.
    for side in (16, 32, 64):
        for camera, camera_name in enumerate(("agentview", "wrist")):
            pixels = [
                np.asarray(Image.open(record["images"][camera]).convert("RGB").resize((side, side)))
                .astype(np.float32)
                .flatten()
                / 255
                for record in records
            ]
            features[f"pixels{side}_{camera_name}"] = torch.tensor(np.stack(pixels))
    result = {
        name: {
            target: ridge_probe(matrix, values, saved["groups"])
            for target, values in saved["diagnostic_targets"].items()
        }
        for name, matrix in features.items()
    }
    (output / "pixel-probe.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def analyze(output, device):
    import numpy as np
    import torch

    from ssr_opd.pear import ARM, SCALE
    from ssr_opd.types import Observation
    from ssr_opd.vlm import FrozenVLMEncoder

    torch.set_num_threads(1)
    records = json.loads((output / "observations.json").read_text())
    encoder = FrozenVLMEncoder(device=device, cache_dir=str(ROOT / "external/huggingface/hub"))
    feature_rows, metadata = {}, []
    for i, record in enumerate(records):
        pools, meta = inputs_for(encoder, record)
        for name, vector in pools.items():
            feature_rows.setdefault(name, []).append(vector)
        metadata.append(meta)
        print(json.dumps(dict(encoded=i + 1, total=len(records))), flush=True)
    features = {name: torch.stack(rows) for name, rows in feature_rows.items()}
    proprio = torch.tensor(
        [
            [*[r["state"]["arm"][key] for key in ARM], r["state"]["gripper"]["width"]]
            for r in records
        ]
    ) / torch.tensor(SCALE)
    targets = {}
    for object_name in ("akita_black_bowl_1_pos", "akita_black_bowl_2_pos", "plate_1_pos"):
        targets[object_name + "_xy"] = torch.tensor(
            [r["privileged_diagnostic_only"][object_name][:2] for r in records]
        )
    targets["robot_eef_xyz"] = torch.tensor(
        [r["privileged_diagnostic_only"]["robot0_eef_pos"] for r in records]
    )
    groups = [r["trial"] for r in records]
    result = dict(
        encoder=encoder.manifest,
        observations=len(records),
        metadata=metadata,
        warning="Privileged targets are representation diagnostics, never policy targets or inputs",
        probes={},
        ablations={},
        feature_statistics={},
    )
    probe_features = {**features, "proprio": proprio}
    for name, matrix in features.items():
        probe_features[name + "+proprio"] = torch.cat((matrix, proprio), -1)
        normed = torch.nn.functional.normalize(matrix, dim=-1)
        pairs = (normed @ normed.T)[
            torch.triu(torch.ones(len(matrix), len(matrix)), diagonal=1).bool()
        ]
        result["feature_statistics"][name] = dict(
            dim=matrix.shape[1],
            mean_norm=float(matrix.norm(dim=-1).mean()),
            mean_std=float(matrix.std(0, correction=0).mean()),
            median_cosine=float(pairs.median()),
        )
    for name, matrix in probe_features.items():
        result["probes"][name] = {
            target: ridge_probe(matrix, values, groups) for target, values in targets.items()
        }
    for variant in ("gray", "blank_agentview", "blank_wrist"):
        pool, _ = inputs_for(encoder, records[0], variant)
        result["ablations"][variant] = {}
        for name, vector in pool.items():
            original = features[name][0]
            std = features[name].std(0, correction=0).clamp_min(0.05)
            result["ablations"][variant][name] = dict(
                l2=float((vector - original).norm()),
                cosine=float(torch.nn.functional.cosine_similarity(vector[None], original[None])),
                standardized_rms=float(((vector - original) / std).square().mean().sqrt()),
            )
    # Verify this diagnostic's last-token path exactly matches the production encoder.
    context = dict(records[0])
    context["images"] = [base64.b64encode(Path(p).read_bytes()).decode() for p in context["images"]]
    production = encoder.encode(Observation(np.zeros(1), context))
    result["production_last_token_max_abs_difference"] = float(
        np.max(np.abs(production[:-7] - features["last_token"][0].numpy()))
    )
    torch.save(
        dict(features=features, proprio=proprio, diagnostic_targets=targets, groups=groups),
        output / "features.pt",
    )
    result["spatial_controls"] = spatial_controls(output)
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            dict(
                report=str(output / "report.json"),
                production_path_error=result["production_last_token_max_abs_difference"],
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/vlm-signal")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--spatial-controls-only", action="store_true")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.capture:
        capture(output)
        return
    if args.spatial_controls_only:
        spatial_controls(output)
        return
    if not (output / "observations.json").exists():
        subprocess.run(
            [
                str(ROOT / ".venv-sim/bin/python"),
                str(Path(__file__).resolve()),
                "--capture",
                "--output",
                str(output),
            ],
            check=True,
        )
    analyze(output, args.device)


if __name__ == "__main__":
    main()
