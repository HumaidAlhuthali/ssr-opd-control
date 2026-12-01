"""Read a completed, unqualified PEAR gradient smoke without taking any new actions.

All comparisons use the exact archived student-visited training observations and
every returned PEAR sample. They measure training-row fit, never task competence,
visual dependence, generalization, teacher qualification or handoff readiness.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import torch

from ssr_opd.diagnostic_continuation import load_verified_replay_chain, sha256
from ssr_opd.losses import sampled_forward_cross_entropy
from ssr_opd.policy import Student

ROOT = Path(__file__).resolve().parents[1]
MODEL_SOURCES = ("policy", "hybrid_distribution", "feature_normalization", "losses")


def load_models(directory, verified):
    """The initial state must be the bound fresh model, with the same fixed scale."""
    final = verified["state"]
    initial_path = directory / "initial-checkpoint.pt"
    if sha256(initial_path) != final.get("initial_checkpoint_sha256"):
        raise ValueError("Initial checkpoint hash mismatch")
    initial = torch.load(initial_path, map_location="cpu", weights_only=True)
    if (final["lineage"] or initial.get("lineage") or initial.get("updates") != 0
            or initial.get("total_labels") != 0 or initial.get("replay") != []
            or final.get("initialization", {}).get("kind") != "fresh_zero_mean"):
        raise ValueError("Analysis requires a fresh probe with zero initial labels/updates")
    for key in ("run_id", "config", "model_spec", "encoder_manifest", "input_calibration",
                "source_sha256", "teacher_context_manifest", "teacher_request_parameters",
                "teacher_diagnostic_settings", "initialization"):
        if initial.get(key) != final.get(key):
            raise ValueError(f"Initial/final checkpoint mismatch: {key}")
    if (final["config"]["environment"] != "pear_libero"
            or final["config"]["student_encoder"] != "smolvlm"
            or final["model_spec"].get("gripper_mode") != "categorical"
            or final["model_spec"].get("covariance_mode") != "fixed"):
        raise ValueError("Expected the PEAR vision hybrid student with fixed covariance")
    if not (1 <= final["total_labels"] <= 4 and 1 <= final["updates"] <= 400):
        raise ValueError("This analysis is bounded to four labels and 400 updates")
    if initial.get("covariance_schedule") or final.get("covariance_schedule"):
        raise ValueError("Probe must not anneal its covariance")
    for name in MODEL_SOURCES:
        if final["source_sha256"].get(name) != sha256(ROOT / "src/ssr_opd" / f"{name}.py"):
            raise ValueError(f"Analysis implementation differs from saved model source: {name}")
    models = []
    for checkpoint in (initial, final):
        with torch.random.fork_rng(devices=[]):
            model = Student(**checkpoint["model_spec"]).cpu()
        model.load_state_dict(checkpoint["model"], strict=True)
        if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError("Nonfinite model state")
        model.eval()
        models.append(model)
    for key in ("input_normalizer.mean", "input_normalizer.scale",
                "input_normalizer.fitted", "fixed_action_std"):
        if not torch.equal(initial["model"][key], final["model"][key]):
            raise ValueError(f"Initial/final comparison changes fixed transform: {key}")
    return initial, final, models


def action_error_helper():
    """Reuse the existing physical-unit and discrete-gripper diagnostic metrics."""
    spec = importlib.util.spec_from_file_location(
        "_gradient_probe_conditioning",
        Path(__file__).with_name("diagnose_student_conditioning.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.action_errors


@torch.inference_mode()
def evaluate_rows(model, features, targets, identities):
    distribution = model.distribution(features)
    sample_nll = -distribution.log_prob(targets.transpose(0, 1)).transpose(0, 1)
    batch_loss = sampled_forward_cross_entropy(distribution, targets)
    if not torch.isfinite(sample_nll).all() or not torch.isfinite(batch_loss):
        raise ValueError("Nonfinite archived-sample likelihood")
    actions = model.deterministic_action_tensor(features)
    gripper_probabilities = (
        distribution.mixture_distribution.probs.unsqueeze(-1)
        * distribution.gripper_distribution.probs
    ).sum(-2)
    metrics = action_error_helper()(actions, targets)
    rows = []
    for index, identity in enumerate(identities):
        rows.append(dict(
            **identity,
            nll_each_teacher_sample=sample_nll[index].tolist(),
            mean_sample_nll=float(sample_nll[index].mean()),
            student_deterministic_xyz_cm=(actions[index, :3] * 20).tolist(),
            teacher_xyz_cm=(targets[index, :, :3] * 20).tolist(),
            student_deterministic_gripper_class=int(actions[index, 6]),
            teacher_gripper_classes=torch.sign(targets[index, :, 6]).long().tolist(),
            student_gripper_probabilities_close_hold_open=gripper_probabilities[index].tolist(),
        ))
    return dict(batch_loss_equal_weight_all_rows=float(batch_loss), physical_errors=metrics,
                observations=rows)


def gradient_summary(records, expected_updates):
    """Summarize recorded training gradients; never recompute or optimize them."""
    if len(records) != expected_updates:
        raise ValueError("Recorded update count mismatch")
    values = {"loss": [], "preclip_total_gradient_norm": [], "global_clip_factor": []}
    heads = {name: [] for name in ("mixture", "arm_mean", "arm_log_scale", "gripper")}
    for index, record in enumerate(records, 1):
        diagnostics = record.get("diagnostics")
        if (record.get("update") != index or not isinstance(diagnostics, dict)
                or diagnostics.get("update") != index
                or diagnostics.get("covariance_mode") != "fixed"
                or diagnostics.get("loss") != record.get("loss")):
            raise ValueError("Missing or inconsistent recorded gradient diagnostic")
        for key in values:
            value = diagnostics.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise ValueError(f"Invalid gradient diagnostic: {key}")
            values[key].append(float(value))
        norm, factor = values["preclip_total_gradient_norm"][-1], values["global_clip_factor"][-1]
        if norm < 0 or not math.isclose(factor, min(1.0, 5.0 / (norm + 1e-6)), rel_tol=1e-6):
            raise ValueError("Recorded clipping does not match trainer rule")
        for key in heads:
            value = diagnostics.get("preclip_head_gradient_norms", {}).get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid recorded head gradient: {key}")
            heads[key].append(float(value))

    def stats(data):
        return dict(first=data[0], last=data[-1], minimum=min(data), maximum=max(data),
                    mean=sum(data) / len(data))

    return dict(updates=expected_updates,
                quantities={key: stats(data) for key, data in values.items()},
                preclip_head_gradient_norms={key: stats(data) for key, data in heads.items()},
                clipped_updates=sum(value < 1 for value in values["global_clip_factor"]),
                source="recorded update-diagnostics.json; no gradients recomputed",
                records=records)


def analyze(directory):
    directory = Path(directory).resolve()
    binding_path = directory / "continuation-integrity.json"
    binding_sha = sha256(binding_path)
    verified = load_verified_replay_chain(directory, require_teacher_evidence=True)
    initial, final, models = load_models(directory, verified)
    examples = final["replay"]
    features = torch.stack([example["features"] for example in examples])
    targets = torch.stack([example["values"] for example in examples])
    identities = [{key: example[key] for key in ("uid", "episode_id", "trial_id", "step")}
                  for example in examples]
    before, after = [evaluate_rows(model, features, targets, identities) for model in models]
    diagnostics = gradient_summary(final["update_diagnostics"], final["updates"])
    files = [Path(__file__), Path(__file__).with_name("diagnose_student_conditioning.py")]
    files += [ROOT / "src/ssr_opd" / f"{name}.py" for name in
              (*MODEL_SOURCES, "diagnostic_continuation", "observation_archive")]
    binding = json.loads(binding_path.read_text())
    # Catch changed source artifacts while this analysis was reading them.
    if (sha256(binding_path) != binding_sha
            or any(sha256(directory / name) != digest
                   for name, digest in binding["files"].items())):
        raise ValueError("Probe artifacts changed during analysis")
    return dict(
        kind="unqualified-pear-training-row-gradient-analysis-v1",
        qualification_evidence=False, teacher_qualified=False, long_run_authorized=False,
        new_teacher_queries=0, new_environment_actions=0, new_optimizer_updates=0,
        input_directory=str(directory), run_id=final["run_id"],
        initial_checkpoint_sha256=sha256(directory / "initial-checkpoint.pt"),
        final_checkpoint_sha256=sha256(directory / "checkpoint.pt"),
        continuation_integrity_sha256=sha256(binding_path),
        raw_http_response_derivation_verified=verified["http_response_derivation_verified"],
        archive_record_sha256={trace["uid"]: trace["record_sha256"]
                               for node in verified["nodes"] for trace in node["traces"]},
        analysis_source_sha256={str(path): sha256(path) for path in files},
        model_spec=final["model_spec"], encoder_manifest=final["encoder_manifest"],
        input_calibration=final["input_calibration"],
        same_fixed_action_std=models[0].fixed_action_std.tolist(),
        observed_labels=len(examples), teacher_samples_per_observation=targets.shape[1],
        observed_optimizer_updates=final["updates"],
        initial=before, final=after,
        nll_improvement=(before["batch_loss_equal_weight_all_rows"]
                         - after["batch_loss_equal_weight_all_rows"]),
        gradient_diagnostics=diagnostics,
        limitations=[
            "Every evaluated row was a training row; no held-out generalization claim.",
            "NLL is sample cross-entropy, not the numeric KL to a teacher density.",
            "Teacher disagreement can be multimodality or error; all K samples are included.",
            "This does not measure visual dependence, native task success or handoff readiness.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Complete original bounded run directory")
    parser.add_argument("--output", required=True, help="Fresh JSON outside the source run")
    args = parser.parse_args()
    source, output = Path(args.run).resolve(), Path(args.output).resolve()
    if output.is_relative_to(source):
        parser.error("Analysis output must be outside the frozen source run")
    report = analyze(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output": str(output), "nll_improvement": report["nll_improvement"],
                      "qualification_evidence": False}), flush=True)


if __name__ == "__main__":
    main()
