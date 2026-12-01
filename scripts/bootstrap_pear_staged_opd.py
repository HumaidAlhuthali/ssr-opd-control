"""Two fresh K2 labels on archived GPU600 TRAIN states, followed by bounded OPD.

This separate schema does not relax the live continuation validator. Encoding,
CPU fitting and validation are separate commands. No command creates a teacher
or simulator. The only fitting objective is the existing marginal sample NLL.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

KIND = "staged-gpu600-pear-opd-v1"
PARENT_SHA = "609a1cef6cc632fbd3df32871c924b6f4165d50a693545639298b2ebfa95c3b5"
SOURCE_SHA = "836c41e83650ceb88345fd15e556894408717133ff9061a6964092e40724f751"
EVALUATION_SHA = "5d98bd27577665e042638242333f12fb21b34ab8406425d10aa547ab0cefc62d"
WRAPPER_SHA = "6173b93bb3c4c5ef8a7154165134db16b32a22473a701180b2dc980c50854745"
RUNTIME_SHA = "6e9653e89bd68a0b7e8e04083d7ad6531bb67fd9e1ad55da3e4b5372719efb97"
REQUEST_BINDING_SHA = "afb24c63872bc55f4fc57b93ba4fe433d9e8f0290ea4a3973b35c07770971466"
SERVER_SHA = "3b9d519e779736375352b0cc11287c0a8fd001f5d803574f3b10f10978c638ff"
OBJECTIVE = "unchanged uniform-state marginal sample NLL"
PARENT_COUNTS = dict(new_labels=21, teacher_queries=25, student_executed_actions=54, updates=600)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def child(root, name):
    path = Path(name)
    require(not path.is_absolute() and ".." not in path.parts, "Unsafe artifact path")
    result = Path(root) / path
    require(not any(p.is_symlink() for p in (result, *result.parents)), "Symlink artifact")
    return result


def verify_bundle(root, expected=None):
    root = Path(root)
    if expected is not None:
        require(sha(root / "integrity.json") == expected, "Bundle identity differs")
    binding = read(root / "integrity.json")
    files = binding["files"]
    actual = {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p != root / "integrity.json"
    }
    require(set(files) == actual, "Bundle inventory differs")
    for name, digest in files.items():
        require(sha(child(root, name)) == digest, "Bundle file changed: " + name)
    return binding


def bind(root):
    write(
        Path(root) / "integrity.json",
        dict(
            kind=KIND,
            files={
                str(p.relative_to(root)): sha(p)
                for p in sorted(Path(root).rglob("*"))
                if p.is_file()
            },
        ),
    )


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def load_parent(plan, deadline):
    """Use the parent's complete frozen validator, with no source migration."""
    require(plan["kind"] == KIND, "Wrong staged plan")
    require(plan["staged_source_sha256"] == sha(__file__), "Staged implementation differs")
    require(
        plan["parent_checkpoint_sha256"] == PARENT_SHA
        and plan["source_manifest_sha256"] == SOURCE_SHA
        and plan["source_evaluation_integrity_sha256"] == EVALUATION_SHA,
        "This bounded stage requires the reviewed GPU600 parent",
    )
    root = Path(plan["code_root"])
    require(sha(root / "snapshot-manifest.json") == SOURCE_SHA, "Frozen snapshot differs")
    for name, digest in read(root / "snapshot-manifest.json")["files"].items():
        require(sha(child(root, name)) == digest, "Frozen source differs")
    sys.path.insert(0, str(root / "src"))
    core = module("_staged_frozen_opd", root / "scripts/bootstrap_pear_opd.py")
    student, config, state, replay, receipt = core.load_opd_parent(
        plan["parent_run"], "batch-001", root, PARENT_SHA, deadline
    )
    prior = receipt["continuation_parent"]
    require(
        {key: state[key] for key in PARENT_COUNTS} == PARENT_COUNTS
        and prior["lineage_counters"] == PARENT_COUNTS
        and prior["round_index"] == 8
        and state["total_labels"] == 29
        and len(replay["corrections"]) == 21,
        "Parent counters or replay differ",
    )
    require(
        prior["source_migration"]["source_before"] == prior["source_migration"]["source_after"],
        "Staged kernel migration forbidden",
    )
    return core, student, config, state, replay, receipt


def restore_context(audited, root, core):
    value = copy.deepcopy(audited)
    frames = [value]
    if value.get("previous_transition") is not None:
        frames.append(value["previous_transition"]["before"])
    for frame in frames:
        images = []
        for image in frame["images"]:
            require(image["path"] == "images/" + image["sha256"] + ".png", "Image naming differs")
            path = child(root, image["path"])
            require(sha(path) == image["sha256"], "Source PNG changed")
            images.append(base64.b64encode(path.read_bytes()).decode())
        frame["images"] = images
    core.validate_transition_context(value, allow_unbounded_actions=True)
    return value


def validate_source_turn(row, previous, descriptor, config, core):
    require(
        type(descriptor["trial_id"]) is int
        and descriptor["trial_id"] == 3
        and descriptor["trial_id"] in config.train_trials
        and descriptor["trial_id"] not in config.validation_trials + config.test_trials,
        "Staged labels must use the declared TRAIN trial",
    )
    require(
        row["actor"] == "student"
        and row["action_selection"] == "deterministic"
        and row["execution_status"] == "confirmed"
        and row["requested_action"]
        == row["executed_action"]
        == descriptor["confirmed_student_action"],
        "Source action is not confirmed student behavior",
    )
    require(row["before"] == previous["after"], "Source predecessor differs")
    require(
        row["before"]["native_steps"] == descriptor["native_step"]
        and row["before"]["native_steps"] < row["after"]["native_steps"] <= 280,
        "Source native continuity differs",
    )
    require(
        descriptor["policy_version"] == 600 and descriptor["actor_checkpoint_sha256"] == PARENT_SHA,
        "Source actor differs from the restored parent",
    )
    require(
        json_sha(row["before"]) == descriptor["before_context_sha256"]
        and json_sha(row["after"]) == descriptor["after_context_sha256"],
        "Source before/after identity differs",
    )


def label_metadata(config, descriptor, source, body, protocol, core):
    return dict(
        behavior="student",
        policy_version=600,
        iteration=9,
        episode_id="staged:" + EVALUATION_SHA + ":trial3",
        trial_id=3,
        step=descriptor["turn"],
        suite=config.suite,
        task_id=config.task_id,
        teacher_model=config.teacher_model,
        teacher_samples=2,
        teacher_temperature=config.teacher_temperature,
        teacher_context_mode="one_transition",
        teacher_context_sha256=core.protocol_sha256(protocol),
        robot_action_contract="upstream",
        executed_action=source["executed_action"],
        action_selection="deterministic",
        success_after=source["success"],
        native_steps_after=source["after"]["native_steps"],
        teacher_request_id=body.get("id"),
    )


def decode_complete_pair(core, body, model):
    """Keep both fresh samples; any invalid choice rejects the complete state."""
    choices = body.get("choices")
    require(
        body.get("model") == model and isinstance(choices, list) and len(choices) == 2,
        "Fresh teacher response must contain the exact model and complete K2",
    )
    require(
        all(type(choice.get("index")) is int for choice in choices)
        and [choice["index"] for choice in choices] == [0, 1]
        and all(choice.get("finish_reason") == "stop" for choice in choices),
        "Fresh K2 must contain two ordered, normally finished choices",
    )
    return np.stack(
        [core.decode_action(core.extract_choice_action_text(choice)[0]) for choice in choices]
    )


def validate_labels(plan, core, config, parent):
    """Validate only artifacts. Reconstruct the causal wire request independently."""
    from ssr_opd.observation_archive import _verify_teacher_evidence
    from ssr_opd.types import Observation

    labels, source = Path(plan["labels"]), Path(plan["source_evaluation"])
    verify_bundle(labels, plan["labels_integrity_sha256"])
    verify_bundle(source, EVALUATION_SHA)
    audit = Path(plan["label_closure_audit"])
    verify_bundle(audit, plan["label_closure_audit_sha256"])
    closure = read(audit / "label-closure.json")
    require(
        closure["labels_integrity_sha256"] == plan["labels_integrity_sha256"]
        and closure["summary_sha256"] == sha(labels / "summary.json")
        and closure["finished_sha256"] == plan["label_finished_sha256"]
        and closure["preparation_integrity_sha256"] == plan["label_preparation_integrity_sha256"]
        and closure["server_manifest_sha256"] == SERVER_SHA
        and closure["source_eval_integrity_sha256"] == EVALUATION_SHA
        and closure["owned_processes"] == []
        and closure["actual_new_teacher_posts"] == 2
        and closure["new_native_actions"]
        == closure["optimizer_updates"]
        == closure["features_encoded"]
        == 0,
        "Collection closure audit differs",
    )
    preparation = Path(plan["label_preparation"])
    require(
        sha(preparation / "preparation-integrity.json")
        == plan["label_preparation_integrity_sha256"],
        "Collection preparation differs",
    )
    for name, digest in read(preparation / "preparation-integrity.json")["files"].items():
        require(sha(child(preparation, name)) == digest, "Collection preparation changed")
    require(
        sha(preparation / "launch-plan.json") == closure["authorized_plan_sha256"],
        "Collection authorized plan differs",
    )
    launch = read(preparation / "launch-plan.json")
    require(
        launch["authorized_for_launch"] is True
        and launch["max_http_posts"] == 2
        and launch["request_binding_sha256"] == REQUEST_BINDING_SHA
        and launch["server_manifest_sha256"] == SERVER_SHA
        and sha(launch["server_manifest_path"]) == SERVER_SHA,
        "Collection authorization or actual teacher weights differ",
    )
    require(
        sha(preparation / "finished.json") == plan["label_finished_sha256"],
        "Collection closure identity differs",
    )
    finished = read(preparation / "finished.json")
    require(
        finished["exit_code"] == 0 and finished["timed_out"] is False and finished["error"] is None,
        "Label collection worker must be closed",
    )
    preflight = read(labels / "preflight.json")
    models = read(labels / "teacher-models.json")["data"]
    require(
        preflight["server_manifest_sha256"] == SERVER_SHA
        and len(models) == 1
        and core.stable_discovery(models[0])
        == core.stable_discovery(parent["provenance"]["teacher_server_manifest"]),
        "Recorded teacher discovery/profile differs",
    )
    manifest, summary = read(source / "manifest.json"), read(source / "summary.json")
    require(
        manifest["checkpoint_sha256"] == PARENT_SHA
        and manifest["source_snapshot_sha256"] == SOURCE_SHA
        and manifest["wrapper_sha256"] == WRAPPER_SHA
        and manifest["config"] == parent["config"],
        "Source evaluation actor/config/runtime differs",
    )
    require(
        summary["complete"] is True
        and summary["error"] is None
        and summary["cleanup_error"] is None
        and summary["optimizer_updates"] == 0
        and summary["new_teacher_queries"] == 0
        and summary["weights_unchanged"] is True,
        "Source evaluation must be closed and unchanged",
    )
    require(
        manifest["runtime_override"]
        == dict(
            encoder_device="cuda:0",
            head_device="cpu",
            dtype="float32",
            tf32=False,
            sdpa_backend="math",
            original_runtime="CPU encoder and CPU head",
            configuration_identical=False,
            runtime_proof_sha256=RUNTIME_SHA,
        ),
        "Wrong source runtime",
    )
    require(
        sha(labels / "request-binding.json") == REQUEST_BINDING_SHA, "Unreviewed state selection"
    )
    binding = read(labels / "request-binding.json")
    require(
        binding["actor_checkpoint_sha256"] == PARENT_SHA
        and binding["actor_policy_version"] == 600
        and binding["source_evaluation_integrity_sha256"] == EVALUATION_SHA
        and binding["source_evaluation_manifest_sha256"] == sha(source / "manifest.json")
        and binding["source_actor_wrapper_sha256"] == WRAPPER_SHA
        and binding["source_runtime_proof_sha256"] == RUNTIME_SHA
        and binding["teacher_protocol"] == parent["provenance"]["new_teacher_protocol"],
        "Label source or teacher protocol changed",
    )
    closed = read(labels / "summary.json")
    require(
        closed["completed"] is True
        and closed.get("error") is None
        and closed["all_pairs_valid"] is True
        and closed["started_http_posts"] == 2
        and closed["new_native_actions"] == 0
        and closed["optimizer_updates"] == 0
        and closed["features_encoded"] == 0
        and closed["imported_training_labels"] == 0
        and closed["source_unchanged"] is True
        and closed["source_episode_unchanged"] is True,
        "Both fresh K2 requests must be complete before import",
    )
    require(
        closed["request_binding_sha256"] == REQUEST_BINDING_SHA
        and closed["actor_checkpoint_sha256"] == PARENT_SHA
        and closed["source_evaluation_integrity_sha256"] == EVALUATION_SHA,
        "Closed label summary has different provenance",
    )
    require(
        [item["turn"] for item in binding["states"]] == [8, 9]
        and len({item["uid"] for item in binding["states"]}) == 2,
        "Duplicate/wrong source states",
    )
    prompts = dict(
        system=(Path(config.pear_root) / "pear/envs/system_prompt.md").read_text(),
        environment=(Path(config.pear_root) / "pear/envs/libero/environment_prompt.md")
        .read_text()
        .strip(),
    )
    result = []
    for descriptor in binding["states"]:
        turn = descriptor["turn"]
        path = source / f"evaluation-deterministic-trial-3/turn-{turn:03d}.json"
        require(sha(path) == descriptor["source_turn_sha256"], "Source turn changed")
        row = read(path)
        previous = read(path.with_name(f"turn-{turn - 1:03d}.json"))
        validate_source_turn(row, previous, descriptor, config, core)
        require(
            read(child(labels, descriptor["observation_file"])) == row["before"],
            "Labels must use before context, never future observations",
        )
        context = restore_context(row["before"], source, core)
        after = restore_context(row["after"], source, core)
        core._checked_student_transition(context, after, dict(row, teacher_executed=False))
        payload_path = child(labels, descriptor["request_file"])
        require(sha(payload_path) == descriptor["request_sha256"], "Sealed request changed")
        payload = read(payload_path)
        directory = labels / f"turn-{turn:03d}"
        response = (directory / "response.bin").read_bytes()
        http = read(directory / "response-metadata.json")
        require(hashlib.sha256(response).hexdigest() == http["response_sha256"], "Response changed")
        body = json.loads(response)
        samples = decode_complete_pair(core, body, config.teacher_model)
        metadata = label_metadata(config, descriptor, row, body, binding["teacher_protocol"], core)
        observation = Observation(
            np.zeros(parent["model_spec"]["feature_dim"], np.float32), context
        )
        target = core.TeacherTarget("samples", samples)
        evidence = core.make_teacher_evidence(
            descriptor["uid"],
            observation,
            payload,
            response,
            http,
            binding["teacher_protocol"],
            prompts,
            dict(variant="current"),
        )
        _verify_teacher_evidence(evidence, descriptor["uid"], observation, target, metadata)
        result.append(
            dict(
                descriptor=descriptor,
                context=context,
                samples=samples,
                metadata=metadata,
                evidence=evidence,
            )
        )
    return result


def action_parity(student, features, expected):
    with torch.inference_mode():
        action = student.deterministic_action_tensor(torch.from_numpy(features)[None])[0].numpy()
    expected = np.asarray(expected, dtype=np.float32)
    require(
        np.isfinite(features).all()
        and np.isfinite(action).all()
        and np.allclose(action[:6], expected[:6], atol=1e-4, rtol=0)
        and action[6] == expected[6],
        "Reconstructed GPU state changes the recorded parent action",
    )
    return dict(
        recorded_action=expected.tolist(),
        reconstructed_action=action.tolist(),
        arm_max_abs=float(np.max(np.abs(action[:6] - expected[:6]))),
        exact_gripper=True,
    )


def gpu_empty():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    require(not result, "Teacher/other GPU process must close before encoding")


def validate_runtime(plan):
    """Check the sealed environment without creating a model or CUDA context."""
    require(not torch.cuda.is_initialized(), "Runtime preflight must not initialize CUDA")
    runtime_path = Path(plan["runtime_proof"])
    require(sha(runtime_path) == RUNTIME_SHA, "CUDA runtime proof changed")
    runtime = read(runtime_path)
    require(
        {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
        == runtime["packages"],
        "Use the pinned student CUDA environment",
    )
    for name, path in runtime["module_files"].items():
        imported = __import__(name)
        require(
            imported.__file__ == path and sha(path) == runtime["module_sha256"][name],
            "CUDA runtime module changed",
        )


def make_cuda_encoder(core, config):
    # The historical CPU convenience helper intentionally hides CUDA; do not use it.
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "Select the single student GPU explicitly"
    )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return core.bootstrap.FrozenVLMEncoder(
        config.vlm_model,
        config.vlm_revision,
        "cpu",
        config.vlm_cache_dir,
        spatial_side=16,
        state_encoding="continuous",
        history_mode="one_transition",
        action_contract="upstream",
    )


def encode(plan, output, deadline):
    core, student, config, parent, _, _ = load_parent(plan, deadline)
    labels = validate_labels(plan, core, config, parent)
    validate_runtime(plan)
    require(not torch.cuda.is_initialized(), "GPU initialized before ownership check")
    gpu_empty()
    encoder = make_cuda_encoder(core, config)
    require(
        encoder.manifest == parent["encoder_manifest"] and encoder.model.dtype == torch.float32,
        "Encoder contract differs",
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    gpu_empty()
    encoder.model.to(device="cuda:0", dtype=torch.float32)
    encoder.device = torch.device("cuda:0")
    versions = [p._version for p in encoder.model.parameters()]
    from ssr_opd.types import Observation

    features, proof = [], []
    for item in labels:
        deadline.remaining()
        feature = encoder.encode(Observation(np.empty(0, np.float32), item["context"]))
        require(
            feature.dtype == np.float32 and feature.shape == (student.spec["feature_dim"],),
            "GPU feature shape/dtype changed",
        )
        proof.append(
            dict(
                uid=item["descriptor"]["uid"],
                **action_parity(student, feature, item["descriptor"]["confirmed_student_action"]),
            )
        )
        features.append(torch.from_numpy(feature.copy()))
    require(versions == [p._version for p in encoder.model.parameters()], "Encoder weights changed")
    del encoder
    torch.cuda.empty_cache()
    torch.set_rng_state(parent["rng_state"])
    output = Path(output)
    output.mkdir(exist_ok=False)
    torch.save(torch.stack(features), output / "features.pt")
    write(
        output / "proof.json",
        dict(
            kind=KIND,
            source_sha256=sha(__file__),
            plan=plan,
            parent_checkpoint_sha256=PARENT_SHA,
            labels_integrity_sha256=plan["labels_integrity_sha256"],
            runtime_proof_sha256=RUNTIME_SHA,
            encoder_manifest=parent["encoder_manifest"],
            origin="Reconstructed CUDA float32 features of confirmed GPU600 observations",
            original_features_were_recorded=False,
            parent_actions_reproduced=proof,
            rng_restored=True,
            optimizer_updates=0,
            new_native_actions=0,
            teacher_queries=0,
            qualification_evidence=False,
        ),
    )
    bind(output)


def load_features(plan, directory, expected_sha, student, parent, labels):
    verify_bundle(directory, expected_sha)
    proof = read(Path(directory) / "proof.json")
    require(
        proof["plan"] == plan
        and proof["source_sha256"] == sha(__file__)
        and proof["parent_checkpoint_sha256"] == PARENT_SHA
        and proof["labels_integrity_sha256"] == plan["labels_integrity_sha256"]
        and proof["runtime_proof_sha256"] == RUNTIME_SHA
        and proof["encoder_manifest"] == parent["encoder_manifest"]
        and proof["original_features_were_recorded"] is False
        and proof["rng_restored"] is True
        and proof["qualification_evidence"] is False
        and proof["optimizer_updates"]
        == proof["new_native_actions"]
        == proof["teacher_queries"]
        == 0,
        "Feature proof contract changed",
    )
    features = torch.load(Path(directory) / "features.pt", map_location="cpu", weights_only=True)
    require(
        features.dtype == torch.float32
        and features.shape == (2, student.spec["feature_dim"])
        and torch.isfinite(features).all(),
        "Invalid staged features",
    )
    checks = [
        dict(
            uid=item["descriptor"]["uid"],
            **action_parity(
                student, feature.numpy(), item["descriptor"]["confirmed_student_action"]
            ),
        )
        for item, feature in zip(labels, features, strict=True)
    ]
    require(proof["parent_actions_reproduced"] == checks, "Feature/source action proof mismatch")
    return features


def staged_counts(updates):
    require(type(updates) is int and updates in (600, 700), "Only initial600/final700 supported")
    return dict(new_labels=23, teacher_queries=27, student_executed_actions=54, updates=updates)


def fit_diagnostics(core, student, demonstrations, rows):
    """Marginal NLL and categorical command agreement, never raw-width equality."""
    cases = [
        (x, y[None])
        for x, y in zip(demonstrations["features"], demonstrations["actions"], strict=True)
    ]
    cases += [(row["features"], row["samples"]) for row in rows]
    result = []
    with torch.no_grad():
        for index, (feature, samples) in enumerate(cases):
            distribution = student.distribution(feature[None])
            action = student.deterministic_action_tensor(feature[None])[0]
            result.append(
                dict(
                    index=index,
                    nll=float(-distribution.log_prob(samples[:, None]).mean()),
                    action=action.tolist(),
                    gripper_in_sample_support=bool(
                        (action[-1].sign() == samples[:, -1].sign()).any()
                    ),
                )
            )
    return dict(
        mean_nll=float(core.state_mean_nll(student, demonstrations, rows).detach()), rows=result
    )


def snapshot_state(student, optimizer, parent, manifest, updates):
    result = copy.deepcopy(parent)
    for name in ("continuation_version", "continuation"):
        result.pop(name, None)
    result.update(
        kind=KIND,
        staged_version=1,
        **staged_counts(updates),
        total_labels=31,
        model=copy.deepcopy(student.state_dict()),
        optimizer=copy.deepcopy(optimizer.state_dict()),
        rng_state=torch.get_rng_state(),
        staged_provenance=manifest,
        qualification_evidence=False,
        long_run_authorized=False,
    )
    return result


def fit(plan, features_dir, features_sha, output, deadline):
    core, student, config, parent, inherited, receipt = load_parent(plan, deadline)
    require(not torch.cuda.is_initialized(), "Fitting must use the CPU learner environment")
    labels = validate_labels(plan, core, config, parent)
    features = load_features(plan, features_dir, features_sha, student, parent, labels)
    old_ids = {row["uid"] for row in inherited["corrections"]}
    require(
        not old_ids.intersection(item["descriptor"]["uid"] for item in labels),
        "Duplicate staged import",
    )
    output = Path(output)
    output.mkdir(exist_ok=False)
    shutil.copytree(Path(plan["parent_run"]) / "archive", output / "archive")
    replay = copy.deepcopy(inherited)
    from ssr_opd.types import Observation

    for item, feature in zip(labels, features, strict=True):
        observation = Observation(feature.numpy().copy(), item["context"])
        target = core.TeacherTarget("samples", item["samples"])
        archived = core.save_labeled_observation(
            output / "archive",
            item["descriptor"]["uid"],
            observation,
            target,
            item["metadata"],
            teacher_evidence=item["evidence"],
        )
        replay["corrections"].append(
            dict(
                uid=item["descriptor"]["uid"],
                features=feature.clone(),
                samples=torch.from_numpy(item["samples"].copy()),
                metadata=item["metadata"],
                archive_record=str(archived["record"].relative_to(output)),
                record_sha256=archived["record_sha256"],
                source_observation=item["descriptor"],
                feature_origin="reconstructed_gpu600",
                new_native_actions=0,
            )
        )
    manifest = dict(
        kind=KIND,
        staged_version=1,
        source_sha256=sha(__file__),
        plan=plan,
        parent=receipt["continuation_parent"],
        features_directory=str(Path(features_dir).resolve()),
        features_integrity_sha256=features_sha,
        source_runtime_proof_sha256=RUNTIME_SHA,
        incoming_round=8,
        round_index=9,
        original_states=29,
        new_states=2,
        actual_new_teacher_queries=2,
        actual_new_student_actions=0,
        actual_new_native_steps=0,
        referenced_historical_source_actions=2,
        referenced_turns=[8, 9],
        fitting_objective=OBJECTIVE,
        planned_updates=100,
        fixed_calibration_unchanged=True,
        fixed_covariance_unchanged=True,
        qualification_evidence=False,
        long_run_authorized=False,
    )
    optimizer = core.validate_optimizer(
        student, copy.deepcopy(parent["optimizer"]), 600, config.learning_rate
    ).optimizer
    torch.set_rng_state(parent["rng_state"])
    require(
        core._same(student.state_dict(), parent["model"])
        and core._same(optimizer.state_dict(), parent["optimizer"]),
        "Initial learner restore differs",
    )
    torch.save(
        snapshot_state(student, optimizer, parent, manifest, 600), output / "initial-checkpoint.pt"
    )
    torch.save(replay, output / "data.pt")
    before = fit_diagnostics(core, student, replay["demonstrations"], replay["corrections"])
    diagnostics, counters = [], staged_counts(600)
    core.update_steps(
        student,
        optimizer,
        replay["demonstrations"],
        replay["corrections"],
        100,
        counters,
        deadline,
        diagnostics,
        {},
        replay_only=False,
    )
    require(counters == staged_counts(700), "Staged counter mutation")
    for name in (
        "input_normalizer.mean",
        "input_normalizer.scale",
        "input_normalizer.fitted",
        "fixed_action_std",
    ):
        require(
            torch.equal(student.state_dict()[name], parent["model"][name]), "Fixed buffer changed"
        )
    require(
        core._same(replay["demonstrations"], inherited["demonstrations"])
        and core._same(replay["corrections"][:21], inherited["corrections"]),
        "Inherited data changed",
    )
    torch.save(snapshot_state(student, optimizer, parent, manifest, 700), output / "checkpoint.pt")
    write(output / "manifest.json", manifest)
    write(output / "update-diagnostics.json", diagnostics)
    after = fit_diagnostics(core, student, replay["demonstrations"], replay["corrections"])
    write(output / "fit-diagnostics.json", dict(before=before, after=after))
    write(
        output / "summary.json",
        dict(
            kind=KIND,
            completed=True,
            **counters,
            total_unique_states=31,
            new_native_actions=0,
            referenced_source_actions=2,
            optimizer_updates=100,
            initial_nll=before["mean_nll"],
            final_nll=after["mean_nll"],
            qualification_evidence=False,
            long_run_authorized=False,
        ),
    )
    bind(output)


def load_staged_batch(directory, expected_sha, deadline):
    """Explicit staged evaluator entry point; no encoder, teacher or training calls."""
    directory = Path(directory)
    verify_bundle(directory)
    require(sha(directory / "checkpoint.pt") == expected_sha, "Staged checkpoint pin differs")
    manifest = read(directory / "manifest.json")
    require(
        manifest["kind"] == KIND
        and manifest["staged_version"] == 1
        and manifest["source_sha256"] == sha(__file__),
        "Staged source/schema changed",
    )
    plan = manifest["plan"]
    core, student, config, parent, inherited, receipt = load_parent(plan, deadline)
    labels = validate_labels(plan, core, config, parent)
    features = load_features(
        plan,
        manifest["features_directory"],
        manifest["features_integrity_sha256"],
        student,
        parent,
        labels,
    )
    require(
        manifest["parent"] == receipt["continuation_parent"]
        and manifest["incoming_round"] == 8
        and manifest["round_index"] == 9
        and manifest["original_states"] == 29
        and manifest["new_states"] == 2
        and manifest["actual_new_teacher_queries"] == 2
        and manifest["actual_new_student_actions"] == manifest["actual_new_native_steps"] == 0
        and manifest["referenced_historical_source_actions"] == 2
        and manifest["referenced_turns"] == [8, 9]
        and manifest["planned_updates"] == 100
        and manifest["fitting_objective"] == OBJECTIVE
        and manifest["fixed_calibration_unchanged"] is True
        and manifest["fixed_covariance_unchanged"] is True
        and manifest["source_runtime_proof_sha256"] == RUNTIME_SHA
        and manifest["qualification_evidence"] is False
        and manifest["long_run_authorized"] is False,
        "Staged provenance/counters changed",
    )
    initial = torch.load(directory / "initial-checkpoint.pt", weights_only=True, map_location="cpu")
    state = torch.load(directory / "checkpoint.pt", weights_only=True, map_location="cpu")
    data = torch.load(directory / "data.pt", weights_only=True, map_location="cpu")
    require(
        core._same(initial["model"], parent["model"])
        and core._same(initial["optimizer"], parent["optimizer"])
        and torch.equal(initial["rng_state"], parent["rng_state"]),
        "Initial model/Adam/RNG changed",
    )
    require(
        torch.equal(state["rng_state"], parent["rng_state"]), "Deterministic fit changed saved RNG"
    )
    for saved, updates in ((initial, 600), (state, 700)):
        require(
            saved["kind"] == KIND
            and saved["staged_version"] == 1
            and "continuation_version" not in saved
            and "continuation" not in saved
            and {key: saved[key] for key in PARENT_COUNTS} == staged_counts(updates)
            and saved["total_labels"] == 31
            and saved["staged_provenance"] == manifest
            and saved["qualification_evidence"] is False
            and saved["long_run_authorized"] is False,
            "Staged state accounting changed",
        )
        for name in ("model_spec", "config", "encoder_manifest", "input_calibration"):
            require(saved[name] == parent[name], "Staged model/input contract changed")
        for name in (
            "input_normalizer.mean",
            "input_normalizer.scale",
            "input_normalizer.fitted",
            "fixed_action_std",
        ):
            require(
                torch.equal(saved["model"][name], parent["model"][name]),
                "Staged calibration/covariance changed",
            )
    require(
        core._same(data["demonstrations"], inherited["demonstrations"])
        and core._same(data["corrections"][:21], inherited["corrections"])
        and len(data["corrections"]) == 23
        and len({row["uid"] for row in data["corrections"]}) == 23,
        "Staged replay changed",
    )
    for path in (Path(plan["parent_run"]) / "archive").rglob("*"):
        if path.is_file():
            require(
                path.read_bytes()
                == (
                    directory / "archive" / path.relative_to(Path(plan["parent_run"]) / "archive")
                ).read_bytes(),
                "Inherited archive bytes changed",
            )
    for row, label, feature in zip(data["corrections"][21:], labels, features, strict=True):
        require(
            row["uid"] == label["descriptor"]["uid"]
            and row["source_observation"] == label["descriptor"]
            and row["metadata"] == label["metadata"]
            and row["new_native_actions"] == 0
            and row["feature_origin"] == "reconstructed_gpu600"
            and read(child(directory, row["archive_record"]))["record_sha256"]
            == row["record_sha256"]
            and row["archive_record"]
            == "archive/observations/" + hashlib.sha256(row["uid"].encode()).hexdigest() + ".json"
            and torch.equal(row["features"], feature)
            and np.array_equal(row["samples"].numpy(), label["samples"]),
            "Staged row changed",
        )
        observation, target, metadata = core.load_labeled_observation(
            directory / "archive", row["uid"], require_teacher_evidence=True
        )
        require(
            np.array_equal(observation.features, feature.numpy())
            and observation.context == label["context"]
            and np.array_equal(target.values, label["samples"])
            and metadata == label["metadata"],
            "Staged archive differs from original source/teacher evidence",
        )
    diagnostics = read(directory / "update-diagnostics.json")
    require(
        len(diagnostics) == 100
        and [d["update"] for d in diagnostics] == list(range(601, 701))
        and all(np.isfinite([d["loss"], d["gradient_norm"]]).all() for d in diagnostics),
        "Staged update evidence differs",
    )
    summary = read(directory / "summary.json")
    require(
        summary["kind"] == KIND
        and summary["completed"] is True
        and {key: summary[key] for key in PARENT_COUNTS} == staged_counts(700)
        and summary["total_unique_states"] == 31
        and summary["new_native_actions"] == 0
        and summary["referenced_source_actions"] == 2
        and summary["optimizer_updates"] == 100
        and summary["qualification_evidence"] is False
        and summary["long_run_authorized"] is False,
        "Staged summary counters changed",
    )
    saved_fit = read(directory / "fit-diagnostics.json")
    actual_before = fit_diagnostics(core, student, data["demonstrations"], data["corrections"])
    student.load_state_dict(state["model"], strict=True)
    actual_after = fit_diagnostics(core, student, data["demonstrations"], data["corrections"])
    require(
        saved_fit == dict(before=actual_before, after=actual_after)
        and summary["initial_nll"] == actual_before["mean_nll"]
        and summary["final_nll"] == actual_after["mean_nll"],
        "Staged fit diagnostics differ",
    )
    require(
        all(torch.isfinite(t).all() for t in student.state_dict().values()),
        "Nonfinite staged model",
    )
    core.validate_optimizer(student, state["optimizer"], 700, config.learning_rate)
    torch.Generator().set_state(state["rng_state"])
    return student.eval(), config, state, data


class Deadline:
    def __init__(self):
        self.end = time.monotonic() + 570

    def remaining(self):
        remaining = self.end - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Staged work deadline reached")
        return remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("validate-labels", "validate-runtime", "encode", "fit", "validate")
    )
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--features-sha256")
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    require(sha(args.plan) == args.plan_sha256, "Plan pin differs")
    if not args.worker:
        worker = None

        def stop(signum, frame):
            raise InterruptedError("Staged supervisor stopped")

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        end = time.monotonic() + 600
        try:
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--worker",
                ],
                start_new_session=True,
            )
            raise SystemExit(worker.wait(timeout=max(0.001, end - time.monotonic())))
        finally:
            if worker is not None:
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                worker.wait(timeout=10)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    deadline = Deadline()
    plan = read(args.plan)
    require(args.command in plan["authorized_commands"], "Stage is absent from the reviewed plan")
    if args.command == "validate-runtime":
        validate_runtime(plan)
    elif args.command == "encode":
        encode(plan, args.output, deadline)
    elif args.command == "fit":
        fit(plan, args.features, args.features_sha256, args.output, deadline)
    elif args.command == "validate":
        load_staged_batch(args.output, args.checkpoint_sha256, deadline)
    else:
        core, _, config, parent, _, _ = load_parent(plan, deadline)
        validate_labels(plan, core, config, parent)
    print(json.dumps(dict(completed=True, command=args.command, qualification_evidence=False)))


if __name__ == "__main__":
    main()
