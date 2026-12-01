#!/usr/bin/env python3
"""Matched training-start probe and demonstration-only continuation control.

The final held-out starts are fixed in the plan and cannot be evaluated here.
This probe does not request teacher labels or change the published checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

from ssr_opd.vlm_comparison import equal_state_objective

KIND = "base-vlm-learning-gain-training-probe-v1"


def objective_for(plan):
    objective = plan.get("objective", "forward_kl")
    if objective not in ("mse", "forward_kl"):
        raise ValueError("A fixed MSE or distributional objective is required")
    return objective


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def check(plan):
    objective_for(plan)
    base = module(Path(plan["base_code_root"]) / "scripts/vlm_distillation_experiment.py",
                  "_gain_base")
    if plan.get("kind") != KIND or plan.get("authorized") is not True:
        raise ValueError("Explicit bounded learning-gain plan required")
    if plan["phase"] not in ("demo_control", "evaluate", "expanded_baseline", "larger_prepare",
                             "cpu_probe", "gpu_probe", "validation"):
        raise ValueError("Unknown probe phase")
    if not 60 <= plan["wall_seconds"] <= 1800:
        raise ValueError("Invalid probe duration")
    if (plan["runner_sha256"] != base.sha(__file__)
            or plan["base_source_sha256"] != base.source_hashes()):
        raise ValueError("Probe or frozen inference source changed")
    if (plan["training_trial_ids"] != list(range(10))
            or plan["locked_evaluation_trial_ids"] != [40, 41, 42, 43, 44]):
        raise ValueError("Preserve predeclared training and final evaluation splits")
    base.verify_files(plan["input_sha256"])
    model = plan["models"]["500m"]
    if (model["model_id"], model["revision"]) != base.MODELS["500m"]:
        raise ValueError("The same frozen500M model is required")
    base.verify_files(model["asset_sha256"])
    return base


def demo_control(plan, output, deadline, base):
    from types import SimpleNamespace

    data = torch.load(plan["feature_file"], map_location="cpu", weights_only=True)
    head, state = base.load_head(plan["warmstart"],
                                SimpleNamespace(manifest=data["encoder_manifest"]))
    if (state["updates"] != 400 or state["phase"] != "demonstrations"
            or state["spec"]["objective"] != objective_for(plan)):
        raise ValueError("Control starts from the unchanged400-update same-objective warmstart")
    if (len(data["rows"]) < 8
            or not all(r["origin"] == "teacher_demonstration" for r in data["rows"][:8])):
        raise ValueError("Only the original eight demonstrations may enter the control")
    subset = copy.deepcopy(data)
    for key in ("features", "targets", "valid", "rows"):
        subset[key] = data[key][:8]
    subset.update(current_student_on_policy_states=0, historical_replay_states=0)
    data_path = output / "demonstration-features.pt"
    base.save_torch(data_path, subset)
    opt = torch.optim.Adam(head.parameters(), lr=.0003)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    losses = []
    for step in range(50):
        base.remaining(deadline)
        opt.zero_grad(set_to_none=True)
        loss = equal_state_objective(head, subset["features"], subset["targets"], subset["valid"])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        losses.append(dict(step=step + 1, loss=float(loss.detach()), gradient_norm=float(norm)))
    result = base.checkpoint(head, opt, subset, updates=450,
                             phase="demonstration_replay_control", data_path=data_path)
    result.update(parent_sha256=base.sha(plan["warmstart"]), new_updates=50,
                  current_student_on_policy_states=0, own_on_policy_states=0)
    base.save_torch(output / "checkpoint.pt", result)
    base.save(output / "updates.json", losses)
    return dict(checkpoint_sha256=base.sha(output / "checkpoint.pt"), new_updates=50,
                teacher_queries=0, native_actions=0, training_states=8,
                collection_states=0, input_calibration_unchanged=True)


def evaluate(plan, output, deadline, base):
    if plan["trial_ids"] != plan["training_trial_ids"]:
        raise ValueError("Only predeclared training starts can be inspected during development")
    evidence_path = Path(plan["evidence_code_root"]) / "scripts/vlm_robot_evidence.py"
    evidence = module(evidence_path, "_gain_native_evidence")
    base.gpu_idle()
    encoder = base.encoder_for(plan["models"]["500m"])
    results = []
    for candidate, checkpoint in plan["candidates"].items():
        head, state = base.load_head(checkpoint, encoder)
        if state["spec"]["objective"] != objective_for(plan):
            raise ValueError("Do not change density family between causal comparison arms")
        for trial in plan["trial_ids"]:
            base.remaining(deadline)
            directory = output / candidate / f"trial-{trial:03d}"
            directory.mkdir(parents=True)
            row = evidence.episode(plan, directory, deadline, base, encoder, head, checkpoint,
                                   suite="libero_object", task=1, trial=trial)
            row.update(candidate=candidate, split="TRAIN", checkpoint_phase=state["phase"],
                       checkpoint_updates=state["updates"])
            results.append(row)
            base.save(output / f"progress-{len(results):03d}.json", results)
    return dict(results=results, teacher_queries=0, optimizer_updates=0,
                final_heldout_starts_evaluated=False)


def validation(plan, output, deadline, base):
    if plan["trial_ids"] != list(range(10, 20)):
        raise ValueError("Validation is exactly VAL10–19; final cases remain reserved")
    evidence = module(Path(plan["evidence_code_root"]) / "scripts/vlm_robot_evidence.py",
                      "_gain_validation_evidence")
    base.gpu_idle()
    encoder = base.encoder_for(plan["models"]["500m"])
    results = []
    for candidate, checkpoint in plan["candidates"].items():
        head, state = base.load_head(checkpoint, encoder)
        if state["spec"]["objective"] != objective_for(plan):
            raise ValueError("Validation cannot change the loss family between arms")
        for trial in plan["trial_ids"]:
            base.remaining(deadline)
            directory = output / candidate / f"trial-{trial:03d}"
            directory.mkdir(parents=True)
            row = evidence.episode(plan, directory, deadline, base, encoder, head, checkpoint,
                                   suite="libero_object", task=1, trial=trial)
            row.update(candidate=candidate, split="VAL", checkpoint_phase=state["phase"],
                       checkpoint_updates=state["updates"])
            results.append(row)
            base.save(output / f"progress-{len(results):03d}.json", results)
    return dict(results=results, teacher_queries=0, optimizer_updates=0,
                final_heldout_starts_evaluated=False,
                validation_is_development_not_final_test=True)


def expanded_baseline(plan, output, deadline, base):
    if (plan["trial_ids"] != [0, 1, 3]
            or plan["suite_tasks"] != [["libero_object", 0], ["libero_object", 6]]):
        raise ValueError("Only the two declared Object tasks and TRAIN0/1/3 are allowed")
    if set(plan["candidates"]) != {"mse", "forward_kl"}:
        raise ValueError("Both unchanged warmstarts are required")
    evidence_path = Path(plan["evidence_code_root"]) / "scripts/vlm_robot_evidence.py"
    evidence = module(evidence_path, "_gain_expanded_evidence")
    base.gpu_idle()
    encoder = base.encoder_for(plan["models"]["500m"])
    results = []
    for objective, checkpoint in plan["candidates"].items():
        head, state = base.load_head(checkpoint, encoder)
        if (state["spec"]["objective"] != objective or state["updates"] != 400
                or state["phase"] != "demonstrations"):
            raise ValueError("Expanded baseline must use the preserved demonstration warmstart")
        for suite, task in plan["suite_tasks"]:
            for trial in plan["trial_ids"]:
                base.remaining(deadline)
                directory = output / objective / f"{suite}-{task}" / f"trial-{trial:03d}"
                directory.mkdir(parents=True)
                row = evidence.episode(plan, directory, deadline, base, encoder, head, checkpoint,
                                       suite=suite, task=task, trial=trial)
                row.update(candidate=objective, split="TRAIN", checkpoint_phase=state["phase"],
                           checkpoint_updates=state["updates"])
                results.append(row)
                base.save(output / f"progress-{len(results):03d}.json", results)
    return dict(results=results, teacher_queries=0, optimizer_updates=0,
                final_heldout_starts_evaluated=False)


def larger_prepare(plan, output, deadline, base):
    """Encode the same raw demonstrations anew and initialize compatible heads."""
    import numpy as np

    from ssr_opd.types import Observation
    from ssr_opd.vlm import FrozenVLMEncoder

    model = plan["models"]["2.2b"]
    if (model["model_id"], model["revision"]) != (
            "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "be92141c8d0ceb98596a923c308ac2bbb4a7c466"):
        raise ValueError("Unreviewed larger VLM")
    base.verify_files(model["asset_sha256"])
    original = torch.load(plan["feature_file"], map_location="cpu", weights_only=True)
    if not all(r["origin"] == "teacher_demonstration" for r in original["rows"][:8]):
        raise ValueError("Only the original raw PEAR demonstrations may initialize the model")
    base.gpu_idle()
    torch.cuda.reset_peak_memory_stats()
    encoder = FrozenVLMEncoder(model_id=model["path"], revision=model["revision"],
        device="cuda", spatial_side=16, state_encoding="continuous",
        history_mode="one_transition", action_contract="upstream")
    encoder.manifest["model_id"] = model["model_id"]
    if (encoder.manifest["semantic_dim"] != 2048
            or encoder.manifest["parameters"] != 2246784880):
        raise ValueError("Loaded larger model shape or parameter count differs from pinned assets")
    encoded, rows, timings = [], [], []
    for index, source in enumerate(original["rows"][:8]):
        base.remaining(deadline)
        path = Path(plan["raw_feature_root"]) / source["observation"]
        if base.sha(path) != source["observation_sha256"]:
            raise ValueError("Raw demonstration observation changed")
        context = json.loads(path.read_text())
        start = time.perf_counter()
        encoded.append(torch.from_numpy(encoder.encode(Observation(np.zeros(1), context))))
        timings.append(time.perf_counter()-start)
        name = f"observations/{index:03d}.json"
        base.save(output / name, context)
        rows.append(dict(source, observation=name, observation_sha256=base.sha(output / name)))
    data = dict(original, size="2.2b", features=torch.stack(encoded),
        targets=original["targets"][:8], valid=original["valid"][:8], rows=rows,
        encoder_manifest=encoder.manifest, asset_sha256=model["asset_sha256"],
        current_student_on_policy_states=0, historical_replay_states=0)
    path = output / "2.2b-features.pt"
    base.save_torch(path, data)
    profile = dict(encoder_manifest=copy.deepcopy(encoder.manifest),
        median_encoding_seconds=float(np.median(timings[1:])), raw_encoding_seconds=timings,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        fresh_features=True, no_cached_smaller_model_embeddings=True,
        feature_file_sha256=base.sha(path))
    base.save(output / "encoder-profile.json", profile)
    del encoder
    torch.cuda.empty_cache()
    fit_directory = output / "fit-demo400"
    fit_directory.mkdir()
    result = base.fit(dict(feature_files={"2.2b": str(path)}, updates=400,
                           training_data="demonstrations"), fit_directory, deadline)
    return dict(profile=profile, fit=result, teacher_queries=0, native_actions=0,
                initialization_only=True, learning_gain_claim=False)


def cpu_probe(plan, output, deadline, base):
    """A small matched CPU control while the local teacher serves other requests."""
    return short_probe(plan, output, deadline, base, "cpu")


def gpu_probe(plan, output, deadline, base):
    """The same small case protocol after the teacher releases the GPU."""
    return short_probe(plan, output, deadline, base, "cuda")


def short_probe(plan, output, deadline, base, device):
    conditions = plan["conditions"]
    if (not 1 <= len(conditions) <= 3 or len({tuple(c) for c in conditions}) != len(conditions)
            or any(suite != "libero_object" or task not in (0, 1, 6) or trial not in (0, 1, 3)
                   for suite, task, trial in conditions)):
        raise ValueError("CPU probe is restricted to declared small TRAIN cases")
    if not 1 <= len(plan["candidates"]) <= 3:
        raise ValueError("At most three frozen CPU comparison arms")
    evidence = module(Path(plan["evidence_code_root"]) / "scripts/vlm_robot_evidence.py",
                      "_gain_cpu_evidence")
    if device == "cuda":
        base.gpu_idle()
    encoder = evidence.make_encoder(plan, "500m", device, base)
    base.save(output / "runtime.json", dict(encoder_device=device, head_device="cpu",
        encoder_dtype=str(next(encoder.model.parameters()).dtype),
        cuda_initialized=torch.cuda.is_initialized(),
        compare_only_with_same_runtime=True, encoder_manifest=encoder.manifest))
    results = []
    for candidate, checkpoint in plan["candidates"].items():
        head, state = base.load_head(checkpoint, encoder)
        if state["spec"]["objective"] != objective_for(plan):
            raise ValueError("CPU comparison cannot change the loss family")
        for suite, task, trial in conditions:
            base.remaining(deadline)
            directory = output / candidate / f"{suite}-{task}" / f"trial-{trial:03d}"
            directory.mkdir(parents=True)
            row = evidence.episode(plan, directory, deadline, base, encoder, head, checkpoint,
                                   suite=suite, task=task, trial=trial)
            row.update(candidate=candidate, split="TRAIN", checkpoint_phase=state["phase"],
                       checkpoint_updates=state["updates"], encoder_device=device)
            results.append(row)
            base.save(output / f"progress-{len(results):03d}.json", results)
    return dict(results=results, teacher_queries=0, optimizer_updates=0,
                final_heldout_starts_evaluated=False,
                GPU_baseline_is_not_a_matched_control=device == "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    base = check(plan)
    output = Path(args.output).absolute()
    if args.worker:
        torch.set_num_threads(1)
        torch.manual_seed(7)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        try:
            result = globals()[plan["phase"]](plan, output, args.deadline, base)
            check(plan)
            base.save(output / "summary.json", dict(kind=KIND, phase=plan["phase"], **result,
                      completed_epoch=time.time(), no_cloud=True))
        except BaseException as exc:
            base.save(output / "error.json", dict(type=type(exc).__name__, message=str(exc)))
            raise
        return
    output.mkdir(parents=True, exist_ok=False)
    base.save(output / "plan.json", plan)
    start = time.time()
    deadline = start + plan["wall_seconds"]
    error, process = None, None

    def stop(*_):
        raise InterruptedError("Probe stopped")

    signal.signal(signal.SIGTERM, stop)
    try:
        with (output / "worker.log").open("xb") as log:
            process = subprocess.Popen([sys.executable, __file__, "--plan",
                str(output / "plan.json"), "--output", str(output), "--worker",
                "--deadline", str(deadline - 20)], stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        base.save(output / "started.json", dict(started_epoch=start, deadline_epoch=deadline,
                  supervisor_pid=os.getpid(), worker_pid=process.pid))
        process.wait(timeout=max(1, deadline - time.time() - 5))
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        if process is not None:
            for signum, wait in ((signal.SIGTERM, 3), (signal.SIGKILL, 2)):
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=wait)
                except subprocess.TimeoutExpired:
                    pass
        base.save(output / "closed.json", dict(closed_epoch=time.time(), error=error,
                  worker_exit=process.returncode if process else None, deadline_epoch=deadline))
    if error or process.returncode:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
