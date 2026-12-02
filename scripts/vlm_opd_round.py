#!/usr/bin/env python3
"""Fresh PEAR K2 labels on archived student rollouts, shared replay and short fits.

Collection runs while the local PEAR server owns the GPU. Encoding and fitting
run after it closes. No model-generated command is executed during collection.
Every new state is tied to a confirmed actual student action and checkpoint.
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

import numpy as np
import torch

from ssr_opd.observation_archive import (
    load_labeled_observation,
    make_teacher_evidence,
    save_labeled_observation,
)
from ssr_opd.pear import PearTeacher, decode_action, encode_action, extract_choice_action_text
from ssr_opd.teacher_protocol import protocol_sha256
from ssr_opd.transition_history import (
    EPISODE_KEY,
    PRIOR_KEY,
    confirmed_transition,
    observation_binding,
    validate_transition_context,
)
from ssr_opd.types import Observation, TeacherTarget
from ssr_opd.vlm_comparison import ConditionalMacroHead, equal_state_objective

KIND = "base-vlm-staged-pear-opd-round-v1"


def helpers(plan):
    path = Path(plan["base_code_root"]) / "scripts/vlm_distillation_experiment.py"
    spec = importlib.util.spec_from_file_location("_base_vlm_experiment", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def check(plan):
    base = helpers(plan)
    if plan.get("kind") != KIND or plan.get("authorized") is not True:
        raise ValueError("Expected authorized bounded OPD round")
    if plan["phase"] not in ("collect", "features", "fit"):
        raise ValueError("Unknown round phase")
    if not 60 <= plan.get("wall_seconds", 0) <= 3600:
        raise ValueError("Invalid short round wall bound")
    if base.sha(__file__) != plan["runner_sha256"]:
        raise ValueError("OPD round source changed")
    if base.source_hashes() != plan["base_source_sha256"]:
        raise ValueError("Frozen base-VLM kernel changed")
    base.verify_files(plan["input_sha256"])
    return base


def verified_state(base, row):
    torch.set_num_threads(1)  # Match the actual rollout's recorded CPU head runtime.
    root = Path(row["turn_dir"])
    before = json.loads((root / "before.json").read_text())
    after = json.loads((root / "after.json").read_text())
    action = json.loads((root / "action.json").read_text())
    checkpoint = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
    modern = row.get("provenance_schema") == "macro-handoff-v1"
    if row.get("provenance_schema") not in (None, "macro-handoff-v1"):
        raise ValueError("Unknown student provenance schema")
    allowed_trials = range(10) if modern else (0, 1, 3)
    actor = action.get("owner") if modern else action.get("actor")
    policy = action.get("policy_id") if modern else action.get("policy_checkpoint_sha256")
    if (row["trial_id"] not in allowed_trials or before["native_step_limit"] != 280
            or before["native_steps"] <= 0 or actor != "student"
            or policy != base.sha(row["checkpoint"])
            or checkpoint["source_sha256"] != base.source_hashes()):
        raise ValueError("State is not bound to a current student TRAIN rollout")
    if modern:
        models = dict(base.MODELS, **{"2.2b": (
            "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "be92141c8d0ceb98596a923c308ac2bbb4a7c466")})
        manifest = checkpoint.get("encoder_manifest", {})
        if (models.get(row.get("size")) != (manifest.get("model_id"), manifest.get("revision"))
                or row.get("objective") != checkpoint["spec"]["objective"]):
            raise ValueError("Selected model or objective differs from the actual parent")
        episode = json.loads((root.parent / "summary.json").read_text())
        if (row.get("suite") != "libero_object" or row.get("task_id") not in (0, 1, 6)
                or episode.get("suite") != row["suite"]
                or episode.get("task_id") != row["task_id"]
                or episode.get("trial_id") != row["trial_id"]
                or episode.get("checkpoint_sha256") != policy
                or episode.get("complete") is not True or episode.get("teacher_macros") != 0
                or episode.get("student_macros") != episode.get("macros")
                or episode.get("native_step_limit") != 280
                or (not episode.get("success") and episode.get("native_steps") != 280)):
            raise ValueError("Source episode does not match the declared complete TRAIN task")
        if action.get("observation_sha256") != observation_binding(before):
            raise ValueError("Recorded student ticket belongs to a different observation")
    validate_transition_context(before, allow_unbounded_actions=True)
    expected = confirmed_transition(before, action["raw_macro"], after, "student",
                                    allow_unbounded_actions=True)
    if after[PRIOR_KEY] != expected:
        raise ValueError("Source action was not confirmed on the exact pre-observation")
    feature = torch.load(root / "features.pt", map_location="cpu", weights_only=True)
    if feature.ndim != 1 or feature.shape[0] != checkpoint["spec"]["feature_dim"]:
        raise ValueError("Source feature shape/checkpoint mismatch")
    head = ConditionalMacroHead(**checkpoint["spec"])
    head.load_state_dict(checkpoint["model"], strict=True)
    with torch.inference_mode():
        actual = head.deterministic_action_tensor(feature[None])[0]
    if (not modern and not torch.equal(actual, torch.tensor(action["normalized"],
                                                           dtype=actual.dtype))):
        raise ValueError("Source action does not reproduce under the claimed student")
    if encode_action(actual.numpy(), clip=False) != action["raw_macro"]:
        raise ValueError("Executed macro does not reproduce under the claimed student")
    if modern:
        # Canonical training metadata only; never rewrite the native action record.
        action = dict(action, actor=actor, normalized=actual.tolist(),
                      policy_checkpoint_sha256=policy)
    uid = f"{before[EPISODE_KEY]}:native-{before['native_steps']}"
    return uid, Observation(feature.numpy(), before), after, action, checkpoint


def collect(plan, output, deadline, base):
    states = plan["states"]
    if not 1 <= len(states) <= 8:
        raise ValueError("At most8freshK2states per collection")
    groups = {(r["size"], r["objective"]) for r in states}
    counts = {g: sum((r["size"], r["objective"]) == g for r in states) for g in groups}
    if len(set(counts.values())) != 1:
        raise ValueError("Equal selected-state budgets per compared arm required")
    # A forced thinking-budget stop may still return finish_reason="stop" and
    # valid action JSON. New collections must pin and pass this separate screen.
    quality_path = Path(__file__).with_name("teacher_reasoning_quality.py")
    if plan.get("quality_guard_sha256") != base.sha(quality_path):
        raise ValueError("A pinned reasoning-quality guard is required for new labels")
    spec = importlib.util.spec_from_file_location("_round_quality", quality_path)
    quality_guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(quality_guard)
    from tokenizers import Tokenizer

    from ssr_opd.teacher_prompt_budget import ASSET_SHA256

    tokenizer_path = Path(plan["tokenizer_snapshot"]) / "tokenizer.json"
    if base.sha(tokenizer_path) != ASSET_SHA256["tokenizer.json"]:
        raise ValueError("Unpinned reasoning tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ready = json.loads(Path(plan["server_ready"]).read_text())
    deadline = min(deadline, ready["dispatch_deadline"])
    manifest = json.loads(Path(plan["server_manifest"]).read_text())
    if (manifest["settings"]["revision"] != "550e58fc944fce57739253a9a880b7615177acc5"
            or manifest["settings"]["max_model_len"] != 10240
            or manifest["settings"]["limit_mm_per_prompt"] != {"image": 4, "video": 0}):
        raise ValueError("Teacher server protocol changed")
    # Validate all native source/feature/checkpoint bindings BEFORE any POST.
    verified = [verified_state(base, row) for row in states]
    if len({row[0] for row in verified}) != len(verified):
        raise ValueError("Duplicate selected student observation")
    teacher = PearTeacher(
        base_url="http://127.0.0.1:8000/v1", model="pear-27b-nvfp4-550e58fc-low",
        pear_root=plan["pear_root"], samples=2, temperature=1., top_p=.95, top_k=-1,
        repetition_penalty=1., timeout=600, max_tokens=7000, reasoning_effort="xhigh",
        control_contract=True, enable_thinking=True, preserve_thinking=True,
        context_mode="one_transition", action_contract="upstream",
        student_history_mode="one_transition", thinking_token_budget=6000,
        tokenizer_snapshot=plan["tokenizer_snapshot"],
        tokenizer_python=plan["tokenizer_python"], context_limit=10240,
    )
    rows, failures = [], []
    try:
        teacher.healthcheck()
        base.save(output / "teacher-protocol.json", teacher.request_manifest)
        for index, (selection, verified_row) in enumerate(zip(states, verified, strict=True)):
            base.remaining(deadline)
            uid, obs, after, action, checkpoint = verified_row
            directory = output / f"request-{index:03d}"
            directory.mkdir()
            payload = teacher.build_payload(obs, 2)
            base.save(directory / "request.json", payload)
            teacher.client.timeout = min(600, base.remaining(deadline))
            started = time.time()
            base.save(directory / "started.json", dict(started_epoch=started, uid=uid,
                      completion_tokens_reserved=14000, retry=False, selection=selection))
            try:
                response = teacher.client.post("chat/completions", json=payload)
                (directory / "response.bin").write_bytes(response.content)
                http = dict(status_code=response.status_code, elapsed_seconds=time.time() - started)
                base.save(directory / "http.json", http)
                response.raise_for_status()
                body = response.json()
                choices = body.get("choices", [])
                if (body.get("model") != teacher.model or len(choices) != 2
                        or [c.get("index") for c in choices] != [0, 1]):
                    raise ValueError("Expected exact teacher model and two indexed choices")
                quality = quality_guard.reasoning_quality(body, payload,
                    lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids))
                base.save(directory / "quality.json", quality)
                if not quality["eligible"]:
                    raise ValueError("Teacher reasoning quality failed; pair quarantined")
                targets = np.stack([decode_action(extract_choice_action_text(c)[0])
                                    for c in choices])
                meta = dict(behavior="student", policy_version=checkpoint["updates"],
                    iteration=1, episode_id=obs.context[EPISODE_KEY],
                    trial_id=selection["trial_id"],
                    step=int(Path(selection["turn_dir"]).name.split("-")[-1]),
                    suite=selection.get("suite", "libero_object"),
                    task_id=selection.get("task_id", 1), teacher_model=teacher.model,
                    teacher_samples=2, teacher_temperature=1.,
                    teacher_context_mode="one_transition",
                    teacher_context_sha256=protocol_sha256(teacher.request_manifest),
                    robot_action_contract="upstream", executed_action=action["normalized"],
                    action_selection="deterministic", native_steps_after=after["native_steps"],
                    teacher_request_id=body.get("id"))
                target = TeacherTarget("samples", targets)
                evidence = make_teacher_evidence(uid, obs, payload, response.content, http,
                    teacher.request_manifest, dict(system=teacher.template,
                    environment=teacher.environment), dict(variant="current"))
                record = save_labeled_observation(output / "archive", uid, obs, target, meta,
                                                  teacher_evidence=evidence)
                # Independently reopen the complete K2 archive before accepting it.
                load_labeled_observation(output / "archive", uid, require_teacher_evidence=True)
                row = dict(uid=uid, selection=selection, record_sha256=record["record_sha256"],
                           samples=targets.tolist(), elapsed_seconds=http["elapsed_seconds"],
                           request_sha256=base.sha(directory / "request.json"),
                           response_sha256=base.sha(directory / "response.bin"),
                           reasoning_quality_verified=True,
                           quality_sha256=base.sha(directory / "quality.json"))
                base.save(directory / "accepted.json", row)
                rows.append(row)
            except Exception as exc:
                failure = dict(index=index, uid=uid, type=type(exc).__name__, message=str(exc))
                base.save(directory / "failed.json", failure)
                failures.append(failure)  # No retry, no accepting a single surviving sample.
            base.save(output / f"progress-{index:03d}.json", dict(accepted=rows, failures=failures))
    finally:
        teacher.close()
    return dict(phase="collect", states=rows, failures=failures, started_POSTs=len(states),
                valid_K2_states=len(rows), equal_requested_budget_per_arm=counts_as_list(counts),
                complete=True, new_native_actions=0, optimizer_updates=0,
                max_completion_tokens_reserved=14000 * len(states))


def counts_as_list(counts):
    return [dict(size=k[0], objective=k[1], states=v) for k, v in sorted(counts.items())]


def own_policy_subset(data, size, objective, parent):
    """Retain demonstrations and corrections from this exact parent only."""
    indices = []
    own_count = 0
    for index, row in enumerate(data["rows"]):
        if row["origin"] == "teacher_demonstration":
            indices.append(index)
            continue
        selection = row.get("selection", {})
        if (selection.get("size"), selection.get("objective"), selection.get("checkpoint")) == (
                size, objective, parent):
            indices.append(index)
            own_count += 1
    if own_count == 0:
        raise ValueError("Own-policy training requires corrections from the exact parent")
    result = copy.deepcopy(data)
    for key in ("features", "targets", "valid"):
        result[key] = data[key][indices]
    result["rows"] = [copy.deepcopy(data["rows"][i]) for i in indices]
    result.update(current_student_on_policy_states=own_count, historical_replay_states=0,
                  own_policy_only=True)
    return result


def features(plan, output, deadline, base):
    base.gpu_idle()
    collected = json.loads((Path(plan["collection"]) / "summary.json").read_text())
    if collected["failures"] or collected["valid_K2_states"] != len(plan["states"]):
        raise ValueError("Matched comparison requires all preselected K2 pairs")
    if not all(row.get("reasoning_quality_verified") is True for row in collected["states"]):
        raise ValueError("Legacy unscreened correction labels cannot enter a new fit")
    new_rows = []
    for row in collected["states"]:
        record_path = (Path(plan["collection"]) / "archive/observations"
                       / (__import__("hashlib").sha256(row["uid"].encode()).hexdigest() + ".json"))
        if json.loads(record_path.read_text())["record_sha256"] != row["record_sha256"]:
            raise ValueError("Collected observation identity differs from accepted K2 row")
        obs, target, meta = load_labeled_observation(
            Path(plan["collection"]) / "archive", row["uid"], require_teacher_evidence=True)
        new_rows.append((row, obs, target, meta))
    results = {}
    for size, model in plan["models"].items():
        base.remaining(deadline)
        base.verify_files(model["asset_sha256"])
        encoder = base.encoder_for(model)
        original = torch.load(plan["feature_files"][size], map_location="cpu", weights_only=True)
        if original["encoder_manifest"] != encoder.manifest:
            raise ValueError("Cannot reuse features from a different encoder")
        # Exactly the same eight demonstration rows as warmstart; historical23
        # labels are excluded, isolating this fresh shared student-visited pool.
        x, y, mask = [original["features"][:8]], [original["targets"][:8]], [original["valid"][:8]]
        metadata = copy.deepcopy(original["rows"][:8])
        for row, obs, target, _ in new_rows:
            base.remaining(deadline)
            encoded = torch.from_numpy(encoder.encode(obs))
            selection = row["selection"]
            if selection["size"] == size:
                source = torch.load(Path(selection["turn_dir"]) / "features.pt",
                                    map_location="cpu", weights_only=True)
                if not torch.equal(encoded, source):
                    raise ValueError("Own-policy features changed when re-encoding the exact state")
            x.append(encoded[None])
            y.append(torch.from_numpy(target.values)[None])
            mask.append(torch.ones(1, 2, dtype=torch.bool))
            metadata.append(dict(uid=row["uid"], origin="current_on_policy_pool",
                                 selection=row["selection"], record_sha256=row["record_sha256"]))
        data = dict(original, features=torch.cat(x), targets=torch.cat(y), valid=torch.cat(mask),
                    rows=metadata, current_student_on_policy_states=len(new_rows),
                    historical_replay_states=0, collection=plan["collection"],
                    new_labels_reasoning_quality_verified=True,
                    collection_summary_sha256=base.sha(Path(plan["collection"]) / "summary.json"))
        path = output / f"{size}-features.pt"
        base.save_torch(path, data)
        results[size] = dict(states=len(data["features"]), sha256=base.sha(path))
        del encoder
        torch.cuda.empty_cache()
    return dict(phase="features", models=results, new_teacher_queries=0,
                native_actions=0, optimizer_updates=0)


def fit(plan, output, deadline, base):
    torch.set_num_threads(1)
    updates = plan["updates"]
    if type(updates) is not int or not 1 <= updates <= 200:
        raise ValueError("Fresh round allows only1–200updates")
    results = []
    for size, candidates in plan["parents"].items():
        data_path = plan["round_feature_files"][size]
        all_data = torch.load(data_path, map_location="cpu", weights_only=True)
        if all_data.get("new_labels_reasoning_quality_verified") is not True:
            raise ValueError("New fits require screened correction labels; legacy pool quarantined")
        for objective, parent in candidates.items():
            base.remaining(deadline)
            data = (own_policy_subset(all_data, size, objective, parent)
                    if plan.get("own_policy_only") is True else all_data)
            x, y, mask = data["features"], data["targets"], data["valid"]
            state = torch.load(parent, map_location="cpu", weights_only=True)
            if (state["source_sha256"] != base.source_hashes()
                    or state["encoder_manifest"] != data["encoder_manifest"]
                    or state["spec"]["objective"] != objective):
                raise ValueError("Parent kernel/encoder/objective mismatch")
            head = ConditionalMacroHead(**state["spec"])
            head.load_state_dict(state["model"], strict=True)
            head.input_normalizer.calibration_metadata = copy.deepcopy(state["input_calibration"])
            opt = torch.optim.Adam(head.parameters(), lr=.0003)
            opt.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"])
            directory = output / f"{size}-{objective}"
            directory.mkdir()
            fit_data_path = data_path
            if plan.get("own_policy_only") is True:
                fit_data_path = directory / "own-policy-features.pt"
                base.save_torch(fit_data_path, data)
            before = base.measure(head, x, y, mask)
            losses = []
            for step in range(updates):
                base.remaining(deadline)
                opt.zero_grad(set_to_none=True)
                loss = equal_state_objective(head, x, y, mask)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 5.,
                                                     error_if_nonfinite=True)
                opt.step()
                losses.append(dict(update=step + 1, loss=float(loss.detach()),
                                   gradient_norm=float(norm)))
            saved = base.checkpoint(head, opt, data, updates=state["updates"] + updates,
                         phase="fresh_student_state_OPD", data_path=fit_data_path)
            saved.update(parent_sha256=base.sha(parent), new_updates=updates,
                fresh_on_policy_states=data["current_student_on_policy_states"],
                own_on_policy_states=sum(r.get("selection", {}).get("size") == size
                    and r.get("selection", {}).get("objective") == objective for r in data["rows"]),
                round_source_sha256=base.sha(__file__),
                collection_summary_sha256=data["collection_summary_sha256"])
            base.save_torch(directory / "checkpoint.pt", saved)
            base.save(directory / "updates.json", losses)
            row = dict(size=size, objective=objective, before=before,
                       after=base.measure(head, x, y, mask), new_updates=updates,
                       own_student_states=saved["own_on_policy_states"],
                       shared_student_states=saved["fresh_on_policy_states"],
                       checkpoint_sha256=base.sha(directory / "checkpoint.pt"))
            base.save(directory / "summary.json", row)
            results.append(row)
    return dict(phase="fit", results=results, new_teacher_queries=0, native_actions=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    base = check(plan)
    output = Path(args.output).absolute()
    if args.worker:
        try:
            summary = globals()[plan["phase"]](plan, output, args.deadline, base)
            check(plan)
            base.save(output / "summary.json", dict(kind=KIND, **summary,
                      completed_epoch=time.time(), no_cloud=True))
        except BaseException as exc:
            base.save(output / "error.json", dict(type=type(exc).__name__, message=str(exc)))
            raise
        return
    output.mkdir(parents=True, exist_ok=False)
    base.save(output / "plan.json", plan)
    start = time.time()
    deadline = start + plan["wall_seconds"]
    process, error = None, None

    def stop(*_):
        raise InterruptedError("Round supervisor stopped")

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
            for sig, wait in ((signal.SIGTERM, 3), (signal.SIGKILL, 2)):
                try:
                    os.killpg(process.pid, sig)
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
