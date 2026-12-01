"""Read-only, all-sample comparisons for a completed bounded PEAR continuation.

Fits on archived training rows do not establish task success, visual dependence,
teacher qualification, or permission for a long run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch

from ssr_opd.diagnostic_continuation import load_verified_replay_chain, sha256
from ssr_opd.policy import Student

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "_multiround_metrics", Path(__file__).with_name("analyze_student_gradient_probe.py"),
)
metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics)


def equal_payload(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_payload(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal_payload(a, b) for a, b in zip(left, right))
    return left == right


def load_pair(directory, verified):
    final = verified["state"]
    if len(verified["nodes"]) < 2 or not final["lineage"]:
        raise ValueError("Expected a strict continuation with a verified parent")
    parent = verified["nodes"][-2]["state"]
    initial_path = directory / "initial-checkpoint.pt"
    if sha256(initial_path) != final.get("initial_checkpoint_sha256"):
        raise ValueError("Initial checkpoint hash mismatch")
    initial = torch.load(initial_path, map_location="cpu", weights_only=True)
    for key in ("model", "optimizer", "rng_state", "replay", "updates", "total_labels",
                "model_spec", "encoder_manifest", "input_calibration"):
        if not equal_payload(initial.get(key), parent.get(key)):
            raise ValueError(f"Continuation initial state differs from parent: {key}")
    for key in ("run_id", "config", "model_spec", "encoder_manifest", "input_calibration",
                "source_sha256", "teacher_context_manifest", "teacher_request_parameters",
                "teacher_diagnostic_settings", "initialization", "lineage"):
        if not equal_payload(initial.get(key), final.get(key)):
            raise ValueError(f"Initial/final checkpoint mismatch: {key}")
    if (final["config"]["environment"] != "pear_libero"
            or final["config"]["student_encoder"] != "smolvlm"
            or final["model_spec"].get("gripper_mode") != "categorical"
            or final["model_spec"].get("covariance_mode") != "fixed"
            or initial.get("covariance_schedule") or final.get("covariance_schedule")):
        raise ValueError("Expected the vision hybrid student with unchanged fixed covariance")
    new_labels = final["total_labels"] - initial["total_labels"]
    new_updates = final["updates"] - initial["updates"]
    if not (1 <= new_labels <= 16 and 1 <= new_updates <= 1600
            and final["total_labels"] <= 64 and final["updates"] <= 6400):
        raise ValueError("Not a bounded continuation")
    for name in metrics.MODEL_SOURCES:
        if final["source_sha256"].get(name) != sha256(ROOT / "src/ssr_opd" / f"{name}.py"):
            raise ValueError(f"Analysis model implementation differs: {name}")
    for key in ("input_normalizer.mean", "input_normalizer.scale",
                "input_normalizer.fitted", "fixed_action_std"):
        if not torch.equal(initial["model"][key], final["model"][key]):
            raise ValueError(f"Comparison changes fixed transform: {key}")
    models = []
    for checkpoint in (initial, final):
        with torch.random.fork_rng(devices=[]):
            model = Student(**checkpoint["model_spec"]).cpu()
        model.load_state_dict(checkpoint["model"], strict=True)
        if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
            raise ValueError("Nonfinite model state")
        models.append(model.eval())
    return initial, final, models


def compare_rows(models, rows):
    features = torch.stack([row["features"] for row in rows])
    targets = torch.stack([row["values"] for row in rows])
    identities = [{key: row[key] for key in
                   ("uid", "episode_id", "trial_id", "step", "policy_version", "iteration")}
                  for row in rows]
    before, after = [
        metrics.evaluate_rows(model, features, targets, identities) for model in models
    ]
    return dict(
        labels=len(rows), samples=int(targets.shape[0] * targets.shape[1]),
        before=before, after=after,
        nll_improvement=before["batch_loss_equal_weight_all_rows"]
        - after["batch_loss_equal_weight_all_rows"],
        teacher_command_coverage=dict(
            close=int((targets[:, :, 6] < 0).sum()),
            hold=int((targets[:, :, 6] == 0).sum()),
            open=int((targets[:, :, 6] > 0).sum()),
            positive_z=int((targets[:, :, 2] > 0).sum()),
            negative_z=int((targets[:, :, 2] < 0).sum()),
            unique_episodes=len({r["episode_id"] for r in rows}),
            unique_trial_ids=sorted({r["trial_id"] for r in rows}),
            note="Command support only; CLOSE/positive-Z do not establish a grasp or lift.",
        ),
    )


def analyze(directory):
    directory = Path(directory).resolve()
    analysis_files = [Path(__file__), Path(metrics.__file__),
                      Path(__file__).with_name("diagnose_student_conditioning.py")]
    analysis_files += [ROOT / "src/ssr_opd" / f"{name}.py" for name in
                       (*metrics.MODEL_SOURCES, "diagnostic_continuation", "observation_archive")]
    analysis_hashes = {str(path): sha256(path) for path in analysis_files}
    verified = load_verified_replay_chain(directory, require_teacher_evidence=True)
    initial, final, models = load_pair(directory, verified)
    bindings = {node["directory"]: sha256(node["directory"] / "continuation-integrity.json")
                for node in verified["nodes"]}
    prior_uids = {row["uid"] for row in initial["replay"]}
    rows = final["replay"]
    new_rows = [row for row in rows if row["uid"] not in prior_uids]
    prior_rows = [row for row in rows if row["uid"] in prior_uids]
    if len(prior_rows) != len(initial["replay"]):
        raise ValueError("Parent replay disappeared")
    if any(row["policy_version"] < initial["updates"] for row in new_rows):
        raise ValueError("New observation predates the parent policy")
    groups = {
        "all_replay": compare_rows(models, rows),
        "new_observations": compare_rows(models, new_rows),
        "parent_observations": compare_rows(models, prior_rows),
    }
    by_policy = {
        str(version): compare_rows(models, [r for r in new_rows if r["policy_version"] == version])
        for version in sorted({r["policy_version"] for r in new_rows})
    }
    # The original metric validator expects one-based updates. Shift only this
    # in-memory view and retain the raw cumulative update IDs in the report.
    records = []
    for record in final["update_diagnostics"]:
        record = dict(record)
        record["diagnostics"] = dict(record["diagnostics"])
        record["update"] -= initial["updates"]
        record["diagnostics"]["update"] -= initial["updates"]
        records.append(record)
    gradients = metrics.gradient_summary(records, final["updates"] - initial["updates"])
    gradients["records"] = final["update_diagnostics"]
    gradients["record_update_ids"] = "cumulative; statistics cover this segment only"
    for node in verified["nodes"]:
        path = node["directory"]
        if sha256(path / "continuation-integrity.json") != bindings[path]:
            raise ValueError("Lineage binding changed during analysis")
        binding = json.loads((path / "continuation-integrity.json").read_text())
        if any(sha256(path / name) != digest for name, digest in binding["files"].items()):
            raise ValueError("Lineage artifacts changed during analysis")
    if any(sha256(path) != digest for path, digest in analysis_hashes.items()):
        raise ValueError("Analysis implementation changed during analysis")
    return dict(
        kind="unqualified-pear-multiround-training-row-analysis-v1",
        qualification_evidence=False, long_run_authorized=False,
        new_teacher_queries=0, new_environment_actions=0, new_optimizer_updates=0,
        run_id=final["run_id"], parent_updates=initial["updates"], final_updates=final["updates"],
        parent_labels=initial["total_labels"], final_labels=final["total_labels"],
        initial_checkpoint_sha256=sha256(directory / "initial-checkpoint.pt"),
        final_checkpoint_sha256=sha256(directory / "checkpoint.pt"),
        raw_http_response_derivation_verified=verified["http_response_derivation_verified"],
        lineage_integrity_sha256={str(k): v for k, v in bindings.items()},
        analysis_source_sha256=analysis_hashes,
        same_fixed_action_std=models[0].fixed_action_std.tolist(),
        groups=groups, new_rows_by_collection_policy=by_policy, gradient_diagnostics=gradients,
        limitations=[
            "All rows are training observations, including rows collected after updates.",
            "This reports sample cross-entropy, not numeric KL to a teacher density.",
            "Historical replay is not an unbiased current-policy state distribution.",
            "Command coverage does not measure task success or visual dependence.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source, output = Path(args.run).resolve(), Path(args.output).resolve()
    if output.is_relative_to(source):
        parser.error("Analysis output must be outside the frozen source run")
    report = analyze(source)
    if any(output.is_relative_to(Path(path).resolve())
           for path in report["lineage_integrity_sha256"]):
        parser.error("Analysis output must be outside every frozen ancestor run")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output": str(output), "final_updates": report["final_updates"],
                      "qualification_evidence": False}), flush=True)


if __name__ == "__main__":
    main()
