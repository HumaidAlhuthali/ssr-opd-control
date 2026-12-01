"""Synthetic legacy reference archives; no training, model, physics, or network."""

import base64
import copy
import importlib.util
import json
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from test_pear_reference import make_teacher
from test_pear_reference import robot as robot

from ssr_opd import pear_demonstrations as demo
from ssr_opd.transition_history import PRIOR_KEY, RAW_FIELDS, validate_transition_context


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@pytest.fixture
def source(tmp_path, monkeypatch, robot):
    folder = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location(
        "_demo_reference", folder / "diagnose_pear_reference.py"
    )
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    root = tmp_path / "reference"
    root.mkdir()
    teacher, requests = make_teacher(reference)
    counter = dict(
        model_id=demo.MODEL_ID,
        revision=demo.BF16_REVISION,
        assets_sha256=demo.BF16_ASSET_SHA256,
        max_model_len=65536,
        image_limit=64,
        counter_source_sha256="1" * 64,
    )
    teacher.prompt_budget.manifest = counter
    teacher.model = demo.MODEL_ALIAS
    old_transport = teacher.client._transport

    def transport(request):
        response = old_transport.handle_request(request)
        body = response.json()
        body.update(id=f"chatcmpl-synthetic-{len(requests)}", model=demo.MODEL_ALIAS)
        body["usage"]["total_tokens"] = (
            body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
        )
        return httpx.Response(200, json=body)

    teacher.client._transport = httpx.MockTransport(transport)
    result = reference.evaluate_episode(
        robot,
        teacher,
        "full_history",
        0,
        root,
        time.monotonic() + 30,
    )
    teacher.close()
    assert result["success"]
    parameters = demo.sampling_parameters(max_tokens=8192, **demo.SAMPLING)
    protocol = dict(
        model=demo.MODEL_ALIAS,
        action_samples=1,
        label_samples=2,
        context_mode="full_history",
        history_schema="pear-complete-confirmed-conversation-v1",
        action_contract="upstream",
        prompt_budget=counter,
        **parameters,
    )
    server = dict(
        model_id=demo.MODEL_ID,
        revision=demo.BF16_REVISION,
        precision="BF16",
        settings=dict(dtype="bfloat16"),
    )
    binding = dict(
        model_id=demo.MODEL_ID,
        revision=demo.BF16_REVISION,
        sampling=demo.SAMPLING,
        action_contract="upstream",
        suite="libero_object",
        task_id=1,
        trials=[0, 1, 2],
        source_hashes={"teacher_prompt_budget.py": "1" * 64},
        review_sha256="2" * 64,
        server_manifest_sha256=demo._sha(json.dumps(server, indent=2).encode()),
    )
    write(root / "setup.json", dict(binding=binding, server=server, review={}))
    write(
        root / "summary.json",
        dict(
            kind="bounded-actual-pear-reference-v1",
            teacher_only=True,
            training_updates=0,
            binding=binding,
            episodes={"full_history": [result]},
        ),
    )
    write(root / "full_history-protocol.json", protocol)
    write(
        root / "full_history-model.json",
        dict(
            id=demo.MODEL_ALIAS,
            root=demo.MODEL_ID,
            max_model_len=65536,
        ),
    )
    for index, request in enumerate(requests):
        images = [
            part["image_url"]["url"].split(",", 1)[1]
            for message in request["messages"]
            if isinstance(message["content"], list)
            for part in message["content"]
            if part["type"] == "image_url"
        ]
        write(
            root / f"full_history/trial-0/turn-{index:03d}/token-budget.json",
            dict(
                prompt_tokens=100,
                max_tokens=8192,
                total_token_budget=8292,
                remaining_context_margin=65536 - 8292,
                image_count=len(images),
                image_grid_thw=[[1, 32, 32]] * len(images),
                images_sha256=[demo._sha(base64.b64decode(x)) for x in images],
                request_sha256=demo._sha(demo._canonical(request)),
                counter_manifest=counter,
                assets_sha256=demo.BF16_ASSET_SHA256,
                counter_source_sha256="1" * 64,
                transformers_version="5.10.4",
                generation_requests=0,
                loaded_model_weights=False,
                device="cpu",
            ),
        )
    excluded = root / "full_history/trial-1/turn-000"
    excluded.mkdir(parents=True)
    (excluded / "interrupted.txt").write_text("No valid action or successful episode exists")
    return root


def test_verified_import_is_causal_single_action_read_only_and_portable(source):
    hashes = {str(p): demo._sha(p.read_bytes()) for p in source.rglob("*") if p.is_file()}
    dataset = demo.load_pear_demonstrations(source)
    assert len(dataset.records) == 3
    assert dataset.provenance["teacher_actions"] == 3
    assert dataset.provenance["excluded_episodes"] == ["trial-1"]
    assert not dataset.provenance["source_run_finalized"]
    assert not dataset.provenance["original_final_artifact_map_present"]
    assert not dataset.provenance["raw_http_schema3"]
    assert not dataset.provenance["is_distributional_opd"]
    assert not dataset.provenance["teacher_qualified"]
    assert dataset.provenance["teacher_samples_per_observation"] == 1
    assert all("trial-1" not in key for key in dataset.provenance["artifact_sha256"])
    for index, record in enumerate(dataset.records):
        assert record.action.shape == (7,) and record.action.dtype == np.float32
        assert record.action[0] > 1  # The >20 cm upstream command was never clipped.
        assert record.action[6] == -1  # Even a tiny negative raw width remains CLOSE.
        assert record.raw_action["gripper"]["width"] == -0.000000001
        assert record.observation.features.shape == (0,)  # Encoder work is a separate step.
        assert set(record.observation.context) == RAW_FIELDS | {PRIOR_KEY}
        assert record.native_step == index * 7
        prior = validate_transition_context(
            record.observation.context, allow_unbounded_actions=True
        )
        if index == 0:
            assert prior is None
        else:
            assert prior["executed_action"] == dataset.records[index - 1].raw_action
            assert prior["before"]["native_steps"] == dataset.records[index - 1].native_step
        assert "reasoning" not in json.dumps(record.observation.context)
        assert "success" not in json.dumps(record.observation.context)
    assert hashes == {str(p): demo._sha(p.read_bytes()) for p in source.rglob("*") if p.is_file()}
    expected = json.loads(json.dumps(dataset.provenance))
    assert demo.load_pear_demonstrations(source, expected_manifest=expected).provenance == expected
    expected["artifact_sha256"]["setup.json"] = "0" * 64
    with pytest.raises(ValueError, match="expected frozen import"):
        demo.load_pear_demonstrations(source, expected_manifest=expected)


@pytest.mark.parametrize(
    "fault",
    [
        "png",
        "request_hash",
        "future_current",
        "privileged_state",
        "wrong_action",
        "truncated_response",
        "http_error",
        "wrong_usage",
        "wrong_teacher",
        "failed_episode",
        "incomplete_turns",
        "unconfirmed_action",
        "server_checksum",
        "extra_candidate",
    ],
)
def test_corrupt_or_inexact_evidence_is_rejected(source, fault):
    turn = source / "full_history/trial-0/turn-000"
    if fault == "png":
        image = next((source / "images").glob("*.png"))
        image.write_bytes(image.read_bytes() + b"changed")
    elif fault == "incomplete_turns":
        (source / "full_history/trial-0/turn-003").mkdir()
    else:
        filename = {
            "request_hash": "token-budget.json",
            "future_current": "observation-before.json",
            "privileged_state": "observation-before.json",
            "wrong_action": "action.json",
            "unconfirmed_action": "action.json",
            "http_error": "response-metadata.json",
            "truncated_response": "response.txt",
            "wrong_usage": "response.txt",
            "extra_candidate": "response.txt",
            "wrong_teacher": "response.txt",
        }.get(fault)
        path = (
            source / "setup.json"
            if fault == "server_checksum"
            else source / "full_history/trial-0/result.json"
            if fault == "failed_episode"
            else turn / filename
        )
        value = json.loads(path.read_text())
        if fault == "request_hash":
            value["request_sha256"] = "0" * 64
        elif fault == "future_current":
            value["images"] = json.loads((turn / "observation-after.json").read_text())["images"]
            value["native_steps"] = 7
        elif fault == "privileged_state":
            value["object_pose"] = [0, 0, 0]
        elif fault == "wrong_action":
            value["executed_macro"]["arm"]["x"] = 20
        elif fault == "unconfirmed_action":
            value["action_executed"] = False
        elif fault == "truncated_response":
            value["choices"][0]["finish_reason"] = "length"
        elif fault == "http_error":
            value["status_code"] = 500
        elif fault == "wrong_usage":
            value["usage"]["prompt_tokens"] += 1
        elif fault == "wrong_teacher":
            value["model"] = "numerical-controller"
        elif fault == "failed_episode":
            value["success"] = False
        elif fault == "server_checksum":
            value["server"]["precision"] = "FP4"
        elif fault == "extra_candidate":
            value["choices"].append(copy.deepcopy(value["choices"][0]))
        write(path, value)
    with pytest.raises(ValueError):
        demo.load_pear_demonstrations(source)


def test_existing_final_artifact_map_is_verified_including_unselected_files(source):
    path = source / "summary.json"
    summary = json.loads(path.read_text())
    unselected = "full_history/trial-1/turn-000/interrupted.txt"
    summary["artifacts"] = {unselected: demo._sha((source / unselected).read_bytes())}
    write(path, summary)
    dataset = demo.load_pear_demonstrations(source)
    assert dataset.provenance["original_final_artifact_map_present"]
    assert len(dataset.records) == 3
    (source / unselected).write_text("changed after binding")
    with pytest.raises(ValueError, match="checksum mismatch"):
        demo.load_pear_demonstrations(source)


@pytest.mark.parametrize("escape", ["../outside.png", "/outside.png"])
def test_image_path_escape_is_rejected(source, escape):
    path = source / "full_history/trial-0/turn-000/observation-before.json"
    value = json.loads(path.read_text())
    value["images"][0]["path"] = escape
    write(path, value)
    with pytest.raises(ValueError):
        demo.load_pear_demonstrations(source)
