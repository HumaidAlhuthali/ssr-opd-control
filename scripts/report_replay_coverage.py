"""Report robot observation/teacher-label coverage without training or task success claims.

Prefer --archive for checksum-verified raw state and camera provenance. Bounded
--checkpoint runs use their verified raw archive lineage. Only the known legacy
583D representation may recover measured width from features. Teacher commands
are labels, never executed motions or successful grasp transitions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ssr_opd.config import Config
from ssr_opd.observation_archive import load_labeled_observation
from ssr_opd.pear import SCALE
from ssr_opd.replay_identity import replay_identities
from ssr_opd.vlm import SMOLVLM_MODEL, SMOLVLM_REVISION

MODES = ("close", "hold", "open")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _row(uid, width, values, *, trial=None, episode=None, step=None, behavior=None):
    values = np.asarray(values, dtype=np.float64)
    if not isinstance(uid, str) or not uid:
        raise ValueError("Observation UID is required")
    if not math.isfinite(width) or width < 0:
        raise ValueError("Measured gripper width must be finite and nonnegative")
    if values.ndim != 2 or values.shape[1] != 7 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Coverage requires finite distributional teacher samples of shape [K, 7]")
    return dict(
        uid=uid,
        width_cm=float(width),
        actions=values,
        trial=trial,
        episode=episode,
        step=step,
        behavior=behavior,
    )


def load_archive(path, expected_config=None):
    """Verify complete archive records, including images, before using measured state."""
    root = Path(path).resolve()
    if not (root / "observations").is_dir():
        raise ValueError("Archive has no observations directory")
    rows, records = [], []
    identities = set()
    for record in sorted((root / "observations").glob("*.json")):
        uid = json.loads(record.read_text())["uid"]
        observation, target, metadata = load_labeled_observation(root, uid)
        if target.kind != "samples":
            raise ValueError("Coverage requires distributional action samples")
        if expected_config is not None:
            for field in ("suite", "task_id"):
                if field in metadata and metadata[field] != getattr(expected_config, field):
                    raise ValueError(f"Archive {field} differs from the requested training config")
        identities.add((metadata.get("suite"), metadata.get("task_id")))
        rows.append(
            _row(
                uid,
                observation.context["state"]["gripper"]["width"],
                target.values,
                trial=metadata.get("trial_id"),
                episode=metadata.get("episode_id"),
                step=metadata.get("step"),
                behavior=metadata["behavior"],
            )
        )
        records.append(dict(uid=uid, sha256=_sha(record)))
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    return rows, dict(
        kind="verified_raw_observation_archive",
        path=str(root),
        records_sha256=digest,
        record_count=len(records),
        task_identities=[list(item) for item in sorted(identities, key=lambda item: str(item))],
        state_source="archived measured gripper width in centimeters",
        camera_and_label_checksums_verified=True,
    )


def load_legacy_checkpoint(path):
    """Reject unknown feature schemas; do not guess that every feature tail is proprioception."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config, spec = checkpoint["config"], checkpoint["model_spec"]
    expected = dict(
        environment="pear_libero",
        student_encoder="smolvlm",
        vlm_model=SMOLVLM_MODEL,
        vlm_revision=SMOLVLM_REVISION,
    )
    if (
        any(config.get(key) != value for key, value in expected.items())
        or config.get("vlm_spatial_side", 0) != 0
        or config.get("vlm_state_encoding", "legacy") != "legacy"
        or spec.get("feature_dim") != 583
        or spec.get("action_dim") != 7
        or spec.get("kind") != "samples"
        or spec.get("image_side", 0) != 0
    ):
        raise ValueError("Legacy coverage requires the pinned 583D SmolVLM proprioception schema")
    trials = config.get("train_trials")
    if (
        not isinstance(trials, list)
        or not trials
        or len(set(trials)) != len(trials)
        or any(type(trial) is not int or not 0 <= trial < 50 for trial in trials)
    ):
        raise ValueError("Legacy checkpoint needs unique valid training trial IDs")
    rows = []
    identities = replay_identities(checkpoint["replay"], config)
    for example, identity in zip(checkpoint["replay"], identities, strict=True):
        features = np.asarray(example["features"])
        if features.shape != (583,) or not np.isfinite(features).all():
            raise ValueError("Legacy replay does not contain finite 583D features")
        if example.get("kind") != "samples":
            raise ValueError("Legacy coverage requires distributional samples")
        rows.append(
            _row(
                example["uid"],
                float(features[-1]) * float(SCALE[-1]),
                example["values"],
                trial=identity["trial_id"],
                episode=identity["episode_id"],
                step=identity["step"],
                behavior=example.get("behavior"),
            )
        )
    return (
        rows,
        dict(
            kind="legacy_583d_checkpoint",
            path=str(Path(path).resolve()),
            sha256=_sha(path),
            state_source="final seven features: normalized proprioception; width_cm = last * 8",
            validated_declared_schema=expected | dict(feature_dim=583, vlm_spatial_side=0),
            identity_sources=sorted({identity["source"] for identity in identities}),
            assumptions=[
                "Checkpoint config correctly identifies the original encoder and feature order",
                "UID seed:iteration:episode:step follows the collector; episode is one-based",
                "Training trials were cycled in their recorded order without reordering",
            ],
            limitations=[
                "No raw images/state archive is available in this checkpoint",
                "Feature provenance is declared and shape-validated, not reconstructed",
            ],
            task_identities=[[config.get("suite"), config.get("task_id")]],
        ),
        trials,
    )


def load_checkpoint(path):
    """Use verified raw state for bounded checkpoints; never guess new feature layouts."""
    path = Path(path).resolve()
    declared = torch.load(path, map_location="cpu", weights_only=True)
    if "continuation_version" not in declared:
        return load_legacy_checkpoint(path)
    if path.name != "checkpoint.pt":
        raise ValueError("Bounded checkpoint must retain its original run directory and binding")
    from ssr_opd.diagnostic_continuation import load_verified_replay_chain

    chain = load_verified_replay_chain(path.parent)
    state = chain["state"]  # Use the verified in-memory state, not a second checkpoint read.
    identities = replay_identities(state["replay"], state["config"])
    rows = []
    for example, identity in zip(state["replay"], identities, strict=True):
        raw = chain["raw_records"][example["uid"]]
        rows.append(_row(
            example["uid"], raw["observation"].context["state"]["gripper"]["width"],
            raw["target"].values, trial=identity["trial_id"], episode=identity["episode_id"],
            step=identity["step"], behavior=raw["metadata"]["behavior"],
        ))
    return rows, dict(
        kind="verified_bounded_checkpoint_archive_chain", path=str(path),
        sha256=chain["terminal"]["checkpoint_sha256"],
        state_source="verified archived measured gripper width in centimeters",
        camera_and_label_checksums_verified=True,
        replay_identity_checked_against_raw_metadata=True,
        identity_sources=sorted({identity["source"] for identity in identities}),
        archive_lineage=[dict(
            run_id=node["state"]["run_id"], directory=str(node["directory"]),
            checkpoint_sha256=node["checkpoint_sha256"],
        ) for node in chain["nodes"]],
        task_identities=[[state["config"].get("suite"), state["config"].get("task_id")]],
        limitations=["Coverage describes labels on student-visited states, not task success"],
    ), state["config"]["train_trials"]


def _statistics(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return None
    return dict(
        min=float(values.min()),
        median=float(np.median(values)),
        max=float(values.max()),
        mean=float(values.mean()),
    )


def summarize(rows, closed_max_cm, open_min_cm, downward_cm):
    totals = dict(observations=len(rows), teacher_samples=0, modes=dict.fromkeys(MODES, 0))
    bins = {
        name: dict(observations=0, teacher_samples=0, modes=dict.fromkeys(MODES, 0))
        for name in ("closed", "intermediate", "open")
    }
    widths, z_by_mode = {mode: [] for mode in MODES}, {mode: [] for mode in MODES}
    z_counts = {mode: dict(down=0, zero=0, up=0, down_more_than_threshold=0) for mode in MODES}
    for row in rows:
        width, actions = row["width_cm"], row["actions"]
        name = (
            "closed"
            if width <= closed_max_cm
            else "open"
            if width >= open_min_cm
            else "intermediate"
        )
        bins[name]["observations"] += 1
        bins[name]["teacher_samples"] += len(actions)
        totals["teacher_samples"] += len(actions)
        for action in actions:
            mode = MODES[int(np.sign(action[-1])) + 1]
            dz = float(action[2]) * float(SCALE[2])
            totals["modes"][mode] += 1
            bins[name]["modes"][mode] += 1
            widths[mode].append(width)
            z_by_mode[mode].append(dz)
            z_counts[mode]["down" if dz < 0 else "up" if dz > 0 else "zero"] += 1
            z_counts[mode]["down_more_than_threshold"] += int(dz < -downward_cm)
    return dict(
        **totals,
        width_bins=bins,
        measured_width_cm_by_teacher_mode={mode: _statistics(widths[mode]) for mode in MODES},
        requested_z_delta_cm_by_teacher_mode={
            mode: dict(
                **z_counts[mode],
                statistics=_statistics(z_by_mode[mode]),
            )
            for mode in MODES
        },
        requested_downward_more_than_threshold=sum(
            values["down_more_than_threshold"] for values in z_counts.values()
        ),
        observation_behaviors=dict(
            sorted(Counter(row["behavior"] or "unknown" for row in rows).items())
        ),
    )


def coverage_report(
    rows, source, training_trials=None, *, closed_max_cm=1.0, open_min_cm=6.0, downward_cm=5.0
):
    if (
        any(not math.isfinite(value) for value in (closed_max_cm, open_min_cm, downward_cm))
        or not 0 <= closed_max_cm < open_min_cm
        or downward_cm <= 0
    ):
        raise ValueError(
            "Coverage bins require 0 <= closed < open widths and a positive Z threshold"
        )
    if len({row["uid"] for row in rows}) != len(rows):
        raise ValueError("Duplicate observation UIDs would inflate coverage")
    if training_trials is not None and (
        len(set(training_trials)) != len(training_trials)
        or any(type(trial) is not int or trial < 0 for trial in training_trials)
    ):
        raise ValueError("Training trial IDs must be unique nonnegative integers")
    total = summarize(rows, closed_max_cm, open_min_cm, downward_cm)
    per_trial, per_episode = {}, {}
    observed = sorted({row["trial"] for row in rows if row["trial"] is not None})
    for trial in observed:
        selected = [row for row in rows if row["trial"] == trial]
        per_trial[str(trial)] = dict(
            **summarize(selected, closed_max_cm, open_min_cm, downward_cm),
            episodes=len({row["episode"] for row in selected if row["episode"] is not None}),
        )
    for episode in sorted({row["episode"] for row in rows if row["episode"] is not None}):
        selected = [row for row in rows if row["episode"] == episode]
        per_episode[episode] = dict(
            **summarize(selected, closed_max_cm, open_min_cm, downward_cm),
            trial_ids=sorted({row["trial"] for row in selected if row["trial"] is not None}),
            recorded_steps=sorted(row["step"] for row in selected if row["step"] is not None),
        )
    missing = sorted(set(training_trials) - set(observed)) if training_trials is not None else None
    outside = sorted(set(observed) - set(training_trials)) if training_trials is not None else None
    reasons = []

    def reason(code, message, **evidence):
        reasons.append(dict(code=code, message=message, evidence=evidence))

    if not rows:
        reason("empty_replay", "No labeled observations are available")
    if total["width_bins"]["open"]["modes"]["close"] == 0:
        reason(
            "no_close_labels_from_open_gripper",
            "No teacher CLOSE sample starts in the declared open-width bin; review grasp coverage",
        )
    if total["modes"]["close"] and (
        total["width_bins"]["closed"]["modes"]["close"] == total["modes"]["close"]
    ):
        reason(
            "all_close_labels_already_closed",
            "All CLOSE labels begin in the declared closed-width bin",
            close_samples=total["modes"]["close"],
        )
    if not total["requested_downward_more_than_threshold"]:
        reason(
            "no_large_downward_labels",
            "No requested Z decrease exceeds the declared threshold",
            threshold_cm=downward_cm,
        )
    if missing:
        reason(
            "unobserved_training_trials",
            "Some configured training starts have no labels",
            trial_ids=missing,
        )
    if outside:
        reason(
            "labels_outside_training_trials",
            "Observed starts include non-training trials",
            trial_ids=outside,
        )
    unknown = {
        field: sum(row[field] is None for row in rows) for field in ("trial", "episode", "step")
    }
    if any(unknown.values()) or training_trials is None:
        reason(
            "incomplete_coverage_provenance",
            "Trial/episode coverage cannot be fully established",
            unknown_observations=unknown,
            training_trial_plan_known=training_trials is not None,
        )
    if len(source.get("task_identities", [])) > 1:
        reason(
            "mixed_task_identities",
            "Trial summaries combine multiple task identities; split by task",
        )
    return dict(
        schema_version=1,
        source=source,
        interpretation=dict(
            counted="teacher label samples at measured observations, not executed transitions",
            gripper_modes="negative CLOSE; exact zero HOLD; positive OPEN",
            commands="requested targets before clipping, converted to cm; not achieved motion",
            width_bins_cm=dict(closed_max_inclusive=closed_max_cm, open_min_inclusive=open_min_cm),
            downward_threshold_cm=downward_cm,
            downward_comparison="strictly less than negative threshold",
            thresholds="descriptive configurable bins, not universal readiness or success criteria",
            privileged_state_used=False,
        ),
        total=total,
        trials=dict(
            planned=training_trials,
            observed=observed,
            missing=missing,
            outside_training=outside,
            unknown_observations=unknown["trial"],
        ),
        per_trial=per_trial,
        per_episode=per_episode,
        readiness=dict(
            status="review_required" if reasons else "coverage_observed_not_validated",
            reasons=reasons,
            long_run_authorized=False,
            limitation="Coverage alone establishes neither teacher competence nor task success",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Preferred: verified raw observation archive")
    source.add_argument(
        "--checkpoint", type=Path,
        help="Completed bounded checkpoint with raw lineage, or legacy pinned 583D checkpoint",
    )
    parser.add_argument("--config", type=Path, help="Training trial plan for a raw archive")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--closed-max-cm", type=float, default=1.0)
    parser.add_argument("--open-min-cm", type=float, default=6.0)
    parser.add_argument("--downward-cm", type=float, default=5.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output path to preserve previous coverage evidence")
    if args.archive:
        config = Config.load(args.config) if args.config else None
        rows, provenance = load_archive(args.archive, config)
        trials = config.train_trials if config else None
    else:
        if args.config:
            raise ValueError("Checkpoints supply their own training trial plan")
        rows, provenance, trials = load_checkpoint(args.checkpoint)
    report = coverage_report(
        rows,
        provenance,
        trials,
        closed_max_cm=args.closed_max_cm,
        open_min_cm=args.open_min_cm,
        downward_cm=args.downward_cm,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            dict(
                report=str(args.output.resolve()),
                total=report["total"],
                readiness=report["readiness"],
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
