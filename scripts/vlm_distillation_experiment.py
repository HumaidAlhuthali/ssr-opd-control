#!/usr/bin/env python3
"""Bounded base-VLM comparison: fresh features, matched head fits and real LIBERO.

Historical PEAR labels are initialization/replay, never relabeled as on-policy
data from the new model. Only newly visited and explicitly labeled states can
count as its OPD. No numerical teacher, VLA checkpoint or compute scheduler.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ssr_opd.observation_archive import load_labeled_observation
from ssr_opd.pear import PearLibero, encode_action
from ssr_opd.pear_demonstrations import load_pear_demonstrations
from ssr_opd.types import Observation
from ssr_opd.vlm import FrozenVLMEncoder
from ssr_opd.vlm_comparison import ConditionalMacroHead, calibrate, equal_state_objective

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "256m": ("HuggingFaceTB/SmolVLM-256M-Instruct",
             "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"),
    "500m": ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
             "4cde9d208e19519c36917aa170fffc7e381aa0ad"),
}
KIND = "base-vlm-matched-loss-comparison-v1"
SOURCES = ["scripts/vlm_distillation_experiment.py"] + [
    f"src/ssr_opd/{name}.py" for name in (
        "vlm_comparison", "vlm", "feature_normalization", "pear", "pear_demonstrations",
        "observation_archive", "transition_history", "execution_history", "types",
        "teacher_protocol", "teacher_control_contract", "teacher_prompt_budget",
        "robot_sim", "sim_worker", "teacher_actions",
    )
]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def save_torch(path, data):
    with Path(path).open("xb") as stream:
        torch.save(data, stream)


def remaining(deadline):
    value = deadline - time.time()
    if value <= 0:
        raise TimeoutError("Bounded experiment deadline")
    return value


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCES}


def verify_files(files):
    if not files:
        raise ValueError("Missing pinned inputs")
    for name, expected in files.items():
        if sha(name) != expected:
            raise ValueError(f"Input changed: {name}")


def check_plan(plan):
    if plan.get("kind") != KIND or plan.get("authorized") is not True:
        raise ValueError("Expected an authorized experiment plan")
    if plan.get("phase") not in ("prepare", "fit", "evaluate"):
        raise ValueError("Unknown experiment phase")
    if not 60 <= plan.get("wall_seconds", 0) <= 900:
        raise ValueError("Run bound must be 60–900 seconds")
    if plan.get("source_sha256") != source_hashes():
        raise ValueError("Experiment source pin changed")
    verify_files(plan["input_sha256"])
    if plan["phase"] != "fit":
        for size, model in plan["models"].items():
            if size not in MODELS or (model["model_id"], model["revision"]) != MODELS[size]:
                raise ValueError("Unreviewed base VLM")
            verify_files(model["asset_sha256"])


def gpu_idle():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True, timeout=10,
    ).strip()
    if result:
        raise RuntimeError("GPU occupied; do not overlap teacher, baseline or encoder")


def encoder_for(model):
    # Local path selects exactly the already verified assets, without network.
    encoder = FrozenVLMEncoder(
        model_id=model["path"], revision=model["revision"], device="cuda",
        spatial_side=16, state_encoding="continuous", history_mode="one_transition",
        action_contract="upstream",
    )
    encoder.manifest["model_id"] = model["model_id"]
    if encoder.manifest["semantic_dim"] not in (576, 960):
        raise ValueError("Unexpected VLM feature shape")
    return encoder


def raw_dataset(plan):
    demonstrations = load_pear_demonstrations(plan["reference_root"])
    if len(demonstrations.records) != 8:
        raise ValueError("Expected eight independently checked actual PEAR actions")
    rows = [dict(uid=r.uid, context=r.observation.context,
                 samples=r.action[None].copy(), origin="teacher_demonstration",
                 trial_id=0, provenance=r.provenance) for r in demonstrations.records]
    inherited = torch.load(plan["historical_data"], map_location="cpu", weights_only=True)
    for r in inherited["corrections"]:
        obs, target, meta = load_labeled_observation(
            plan["historical_archive"], r["uid"], require_teacher_evidence=True,
        )
        if (meta != r["metadata"] or not np.array_equal(target.values, r["samples"].numpy())
                or meta["behavior"] != "student" or meta["trial_id"] not in (0, 1, 3)
                or meta["suite"] != "libero_object" or meta["task_id"] != 1
                or target.values.shape != (2, 7)):
            raise ValueError("Historical raw PEAR label does not match its source row")
        path = Path(plan["historical_archive"]).parent / r["archive_record"]
        if json.loads(path.read_text())["record_sha256"] != r["record_sha256"]:
            raise ValueError("Historical immutable observation binding differs")
        rows.append(dict(uid=r["uid"], context=obs.context, samples=target.values.copy(),
                         origin="older_student_replay", trial_id=meta["trial_id"],
                         provenance=dict(record_sha256=r["record_sha256"], metadata=meta)))
    if len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training states")
    return rows, demonstrations.provenance


def prepare(plan, output, deadline):
    rows, demo_provenance = raw_dataset(plan)
    # Persist exact raw contexts first; old cached embeddings are deliberately not read.
    row_meta = []
    for index, row in enumerate(rows):
        name = f"observations/{index:03d}.json"
        save(output / name, row["context"])
        row_meta.append({k: v for k, v in row.items() if k not in ("context", "samples")}
                        | dict(observation=name, observation_sha256=sha(output / name),
                               teacher_samples=len(row["samples"])))
    targets = torch.zeros(len(rows), 2, 7)
    valid = torch.zeros(len(rows), 2, dtype=torch.bool)
    for i, row in enumerate(rows):
        n = len(row["samples"])
        targets[i, :n] = torch.from_numpy(row["samples"])
        valid[i, :n] = True
    results = {}
    for size, model in plan["models"].items():
        remaining(deadline)
        encoder = encoder_for(model)
        features, times = [], []
        for row in rows:
            remaining(deadline)
            start = time.perf_counter()
            features.append(encoder.encode(Observation(np.zeros(1), row["context"])))
            times.append(time.perf_counter() - start)
        data = dict(kind=KIND, size=size, features=torch.from_numpy(np.stack(features)),
                    targets=targets, valid=valid, rows=row_meta,
                    encoder_manifest=encoder.manifest, demonstrations=demo_provenance,
                    training_trial_ids=[0, 1, 3], current_student_on_policy_states=0,
                    source_sha256=source_hashes(), asset_sha256=model["asset_sha256"])
        save_torch(output / f"{size}-features.pt", data)
        results[size] = dict(parameters=encoder.manifest["parameters"],
                             feature_dim=encoder.feature_dim,
                             median_encoding_seconds=float(np.median(times)),
                             feature_file_sha256=sha(output / f"{size}-features.pt"))
        del encoder
        torch.cuda.empty_cache()
    return dict(phase="prepare", models=results, states=len(rows),
                demonstration_states=8, historical_K2_states=len(rows) - 8,
                fresh_on_policy_states=0, new_teacher_queries=0)


def checkpoint(head, optimizer, data, *, updates, phase, data_path):
    return dict(kind=KIND, spec=head.spec, model=head.state_dict(),
                optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
                encoder_manifest=data["encoder_manifest"],
                input_calibration=copy.deepcopy(head.input_normalizer.calibration_metadata),
                updates=updates, phase=phase, source_sha256=source_hashes(),
                data_path=str(Path(data_path).absolute()), data_sha256=sha(data_path),
                fresh_on_policy_states=0, qualified_for_handoff=False,
                teacher_assistance_at_evaluation=False)


@torch.no_grad()
def measure(head, x, y, mask):
    action = head.deterministic_action_tensor(x)
    predicted_grip = action[:, None, 6].sign()
    grip_correct = ((predicted_grip == y[..., 6].sign()) & mask).sum() / mask.sum()
    error = ((action[:, None, :3] - y[..., :3]) * 20).abs().mean(-1)
    return dict(objective=float(equal_state_objective(head, x, y, mask)),
                gripper_sample_accuracy=float(grip_correct),
                xyz_sample_mae_cm=float((error * mask).sum() / mask.sum()))


def fit(plan, output, deadline):
    torch.set_num_threads(1)
    results = []
    updates = plan.get("updates", 400)
    if type(updates) is not int or not 1 <= updates <= 400:
        raise ValueError("Only short fits of at most400 updates")
    phase = plan.get("training_data", "demonstrations")
    if phase not in ("demonstrations", "historical_replay"):
        raise ValueError("Fresh OPD uses a separate explicitly bound collection")
    for size, path in plan["feature_files"].items():
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["kind"] != KIND or data["size"] != size:
            raise ValueError("Wrong feature cache")
        x, y, valid = data["features"], data["targets"], data["valid"]
        if phase == "demonstrations":
            x, y, valid = x[:8], y[:8], valid[:8]
        for objective in ("mse", "forward_kl"):
            remaining(deadline)
            torch.manual_seed(7)
            head = ConditionalMacroHead(x.shape[1], objective)
            # Same8demonstration calibration for all stages and both losses.
            calibrate(head, data["features"][:8], data["encoder_manifest"])
            opt = torch.optim.Adam(head.parameters(), lr=.0003)
            directory = output / f"{size}-{objective}"
            directory.mkdir()
            save_torch(directory / "initial.pt", checkpoint(
                head, opt, data, updates=0, phase="untrained_head", data_path=path))
            before = measure(head, x, y, valid)
            losses = []
            for step in range(updates):
                remaining(deadline)
                opt.zero_grad(set_to_none=True)
                loss = equal_state_objective(head, x, y, valid)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 5.,
                                                     error_if_nonfinite=True)
                opt.step()
                losses.append(dict(update=step + 1, loss=float(loss.detach()),
                                   gradient_norm=float(norm)))
            after = measure(head, x, y, valid)
            save_torch(directory / "checkpoint.pt", checkpoint(
                head, opt, data, updates=updates, phase=phase, data_path=path))
            save(directory / "updates.json", losses)
            row = dict(size=size, objective=objective, training_data=phase,
                       before=before, after=after, updates=updates,
                       head_parameters=sum(p.numel() for p in head.parameters()),
                       trainable_parameters=sum(p.numel() for p in head.parameters()
                                                if p.requires_grad),
                       checkpoint_sha256=sha(directory / "checkpoint.pt"))
            save(directory / "summary.json", row)
            results.append(row)
    return dict(phase="fit", results=results, fresh_on_policy_states=0,
                new_teacher_queries=0, native_actions=0)


def load_head(path, encoder):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["kind"] != KIND or state["encoder_manifest"] != encoder.manifest:
        raise ValueError("Checkpoint encoder differs from current exact encoder")
    if state["source_sha256"] != source_hashes():
        raise ValueError("Checkpoint source changed")
    head = ConditionalMacroHead(**state["spec"])
    head.load_state_dict(state["model"], strict=True)
    head.input_normalizer.calibration_metadata = state["input_calibration"]
    return head.eval(), state


def evaluate(plan, output, deadline):
    torch.set_num_threads(1)
    trials = plan.get("trial_ids", [0, 1, 3])
    if trials != [0, 1, 3]:
        raise ValueError("First paired diagnostic is TRAIN0/1/3 only")
    results = []
    for size, candidates in plan["checkpoints"].items():
        encoder = encoder_for(plan["models"][size])
        for name, path in candidates.items():
            remaining(deadline)
            head, state = load_head(path, encoder)
            directory = output / f"{size}-{name}"
            directory.mkdir()
            for trial in trials:
                episode = directory / f"trial-{trial:03d}"
                episode.mkdir()
                env = PearLibero(
                    pear_root=plan["pear_root"], simulator_python=plan["native_python"],
                    suite="libero_object", task_id=1, timeout=min(120, remaining(deadline)),
                    teacher_context_mode="one_transition", action_contract="upstream",
                    record_dir=str(episode),
                )
                count, success, done, timings = 0, False, False, []
                try:
                    obs = env.reset(trial)
                    if obs.context["native_step_limit"] != 280:
                        raise ValueError("Official horizon changed")
                    while not done:
                        remaining(deadline)
                        if count >= 100:
                            raise RuntimeError("Incomplete episode: macro bound reached")
                        turn = episode / f"turn-{count:03d}"
                        turn.mkdir()
                        save(turn / "before.json", obs.context)
                        start = time.perf_counter()
                        features = encoder.encode(obs)
                        with torch.inference_mode():
                            action = head.deterministic_action_tensor(
                                torch.from_numpy(features).unsqueeze(0))[0].numpy()
                            diagnostics = head.diagnostics(torch.from_numpy(features).unsqueeze(0))
                        elapsed = time.perf_counter() - start
                        timings.append(elapsed)
                        macro = encode_action(action, clip=False)
                        save(turn / "action.json", dict(actor="student", normalized=action.tolist(),
                             raw_macro=macro, policy_checkpoint_sha256=sha(path),
                             inference_seconds=elapsed,
                             diagnostics={k: v.tolist() for k, v in diagnostics.items()}))
                        save_torch(turn / "features.pt", torch.from_numpy(features))
                        env.timeout = min(120, remaining(deadline))
                        obs, done, success = env.step_macro_with_actor(macro, actor="student")
                        save(turn / "after.json", obs.context)
                        count += 1
                    if not success and obs.context["native_steps"] != 280:
                        raise RuntimeError("Early done without official success/full horizon")
                    row = dict(size=size, candidate=name, trial_id=trial, split="TRAIN",
                               success=success, native_steps=obs.context["native_steps"],
                               native_step_limit=280, macros=count, complete=True,
                               median_inference_seconds=float(np.median(timings)),
                               checkpoint_sha256=sha(path), checkpoint_phase=state["phase"],
                               teacher_assistance=0, optimizer_updates=0)
                    save(episode / "summary.json", row)
                    results.append(row)
                finally:
                    env.close()
        del encoder
        torch.cuda.empty_cache()
    return dict(phase="evaluate", results=results, complete=True,
                teacher_queries=0, optimizer_updates=0, qualified_for_handoff=False)


def worker(plan, output, deadline):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    check_plan(plan)
    remaining(deadline)
    if plan["phase"] in ("prepare", "evaluate"):
        gpu_idle()
    torch.manual_seed(7)
    np.random.seed(7)
    start = time.time()
    result = globals()[plan["phase"]](plan, output, deadline)
    check_plan(plan)
    save(output / "summary.json", dict(kind=KIND, **result, started_epoch=start,
                                       completed_epoch=time.time(), no_cloud=True))


def supervise(plan_path, output):
    plan = json.loads(Path(plan_path).read_text())
    check_plan(plan)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "plan.json", plan)
    started = time.time()
    deadline = started + plan["wall_seconds"]
    with (output / "worker.log").open("wb") as stream:
        process = subprocess.Popen(
            [sys.executable, __file__, "worker", "--plan", str(output / "plan.json"),
             "--output", str(output), "--deadline", str(deadline - 20)],
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
        )
        save(output / "started.json", dict(started_epoch=started, deadline_epoch=deadline,
                                           supervisor_pid=os.getpid(), worker_pid=process.pid,
                                           plan_sha256=sha(output / "plan.json")))
        error = None
        try:
            process.wait(timeout=max(1, deadline - time.time() - 5))
        except subprocess.TimeoutExpired:
            error = "wall_timeout"
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
        save(output / "closed.json", dict(closed_epoch=time.time(), worker_exit=process.returncode,
                                          error=error, deadline_epoch=deadline))
    return process.returncode or (1 if error else 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("worker", "supervise"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    output = Path(args.output).absolute()
    if args.mode == "supervise":
        return supervise(args.plan, output)
    try:
        worker(json.loads(Path(args.plan).read_text()), output, args.deadline)
    except BaseException as exc:
        save(output / "error.json", dict(type=type(exc).__name__, message=str(exc)))
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
