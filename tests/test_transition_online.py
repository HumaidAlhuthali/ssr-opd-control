"""Pure bounded OPD preserves causal visual history through archives/continuation."""
import base64
import copy
import io
import json
import sys
import uuid

import httpx
import numpy as np
import pytest
import torch
from PIL import Image
from test_student_online_diagnostic import FakeEncoder, FakeRawEnv, config, diagnostic

from ssr_opd import diagnostic_continuation as continuation
from ssr_opd import observation_archive as archive
from ssr_opd import teacher_prompt_budget
from ssr_opd.config import Config
from ssr_opd.pear import PearTeacher, encode_action, image_to_base64
from ssr_opd.teacher_protocol import configured_manifest, protocol_sha256
from ssr_opd.transition_history import (
    EPISODE_KEY,
    OBSERVATION_KEY,
    PRIOR_KEY,
    RAW_FIELDS,
    confirmed_transition,
)


class TransitionEnv(FakeRawEnv):
    def __init__(self, events, **kwargs):
        super().__init__(events, **kwargs)
        self.episode, self.actors, self.before_snapshots = None, [], []
        self.macros = []

    def make_observation(self, native, x):
        observation = super().make_observation(native, x)
        observation.context["images"] = [
            image_to_base64(Image.new("RGB", (512, 512), (native, int(x) % 256, channel)))
            for channel in (20, 40)
        ]
        observation.context.update({EPISODE_KEY: self.episode, OBSERVATION_KEY: native,
                                    PRIOR_KEY: None})
        return observation

    def reset(self, trial):
        self.episode = uuid.uuid4().hex
        return super().reset(trial)

    def step_with_actor(self, action, *, actor):
        before = copy.deepcopy(self.observation)
        original = self.observation
        after, done, success = super().step(action)
        # The original live observation is adversarially mutated after dispatch.
        # The request and archived prestate must retain its original pair/context.
        original.context["images"][0] = image_to_base64(Image.new("RGB", (512, 512), "yellow"))
        unbounded = getattr(self, "action_contract", "bounded") == "upstream"
        macro = encode_action(action, clip=not unbounded)
        after.context[PRIOR_KEY] = confirmed_transition(
            before.context, macro, after.context, actor, allow_unbounded_actions=unbounded,
        )
        self.actors.append(actor)
        self.macros.append(macro)
        self.before_snapshots.append(before)
        return after, done, success


class BudgetCounter:
    def __init__(self, snapshot_path, max_model_len, image_limit=4, python_executable=None):
        self.manifest = dict(kind="test-only-offline-count", snapshot=str(snapshot_path),
                             max_model_len=max_model_len, image_limit=image_limit,
                             python_executable=python_executable)

    def validate(self, payload):
        images = [block for message in payload["messages"]
                  if isinstance(message["content"], list) for block in message["content"]
                  if block["type"] == "image_url"]
        assert len(images) in (2, 4)
        for block in images:
            with Image.open(io.BytesIO(base64.b64decode(
                block["image_url"]["url"].split(",", 1)[1], validate=True,
            ))) as image:
                assert image.size == (512, 512) and image.format == "PNG" and image.mode == "RGB"
        return dict(prompt_tokens=100, image_count=len(images), total_token_budget=5100)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher_prompt_budget, "LocalPromptBudget", BudgetCounter)
    pear = tmp_path / "pear"
    folder = pear / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}TASK {instruction}")
    (folder / "environment_prompt.md").write_text("robot camera orientation")
    (folder / "controller.py").write_text("unit fixture, no controller execution\n")
    (folder / "env.py").write_text("unit fixture, no environment execution\n")
    return config(
        pear_root=str(pear), teacher_context_mode="one_transition",
        teacher_tokenizer_snapshot="unit-test-pinned-snapshot",
        teacher_tokenizer_python=sys.executable, teacher_context_limit=10240,
        teacher_reasoning_effort="medium", teacher_top_p=.95, teacher_top_k=20,
        teacher_repetition_penalty=1., teacher_enable_thinking=True,
        teacher_preserve_thinking=True, teacher_control_contract=True, teacher_max_tokens=5000,
    )


def dependencies(monkeypatch, cfg, *, fault=False):
    events, requests, teachers = [], [], []
    env = TransitionEnv(events, horizon=10)

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [dict(
                id=cfg.teacher_model, root="mit-han-lab/Qwen3.8-27B-PEAR-NVFP4",
                max_model_len=10240,
            )]})
        assert events[-1] == "student_step"  # No request until actual execution confirmation.
        events.append("teacher_query")
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["n"] == 2  # Labels retain the entire requested distribution.
        text = "```json\n" + json.dumps(encode_action(np.array([1, 0, 0, 0, 0, 0, -1]))) + "\n```"
        return httpx.Response(200, json={
            "id": "mock-label", "model": cfg.teacher_model, "choices": [
            dict(index=index, finish_reason="length" if fault else "stop",
                 message=dict(content=text)) for index in range(2)
        ]})

    def factory(*args, **kwargs):
        teacher = PearTeacher(*args, **kwargs, transport=httpx.MockTransport(handler))
        teachers.append(teacher)
        return teacher

    def environment(*args, **kwargs):
        assert kwargs["teacher_context_mode"] == "one_transition"
        env.action_contract = kwargs.get("action_contract", "bounded")
        return env

    monkeypatch.setattr(diagnostic, "FrozenVLMEncoder", FakeEncoder)
    monkeypatch.setattr(diagnostic, "PearLibero", environment)
    monkeypatch.setattr(diagnostic, "PearTeacher", factory)
    return env, events, requests, teachers


def run(monkeypatch, cfg, output, *, labels=3, continue_from=None, fault=False):
    env, events, requests, teachers = dependencies(monkeypatch, cfg, fault=fault)
    summary = diagnostic.run(
        cfg, diagnostic.Settings(), output, [0],
        diagnostic.Budget(labels=labels, label_batch=labels, updates_per_batch=1),
        continue_from=continue_from,
    )
    return summary, env, events, requests, teachers


def saved(output):
    return torch.load(output / "checkpoint.pt", weights_only=True)


def image_pair(message):
    return [part["image_url"]["url"].split(",", 1)[1] for part in message["content"]
            if part["type"] == "image_url"]


def test_real_online_path_labels_only_student_prestate_with_one_prior_transition(
    monkeypatch, tmp_path, cfg,
):
    output = tmp_path / "online"
    summary, env, events, requests, teachers = run(monkeypatch, cfg, output)
    assert events == ["student_step", "teacher_query"] * 3
    assert env.actors == ["student"] * 3 and env.resets == [0, 1, 2, 0]
    assert summary["teacher_executed_actions"] == 0
    assert summary["labels"] == summary["teacher_queries"] == 3
    assert summary["optimizer_updates"] == 1
    assert summary["long_run_authorized"] is False
    contract = configured_manifest(cfg, require_explicit=True)
    state = saved(output)
    assert state["teacher_context_manifest"] == contract == teachers[0].request_manifest
    assert state["teacher_context_manifest"]["prior_assistant_semantics"] == (
        "confirmed_dispatched_action_json_without_reasoning"
    )
    assert state["total_labels"] == 3
    trace = json.loads((output / "trace.json").read_text())
    for index, (request, row) in enumerate(zip(requests, trace, strict=True)):
        assert request["n"] == 2
        current = env.before_snapshots[index]
        messages = request["messages"]
        assert image_pair(messages[-1]) == current.context["images"]
        assert json.loads(messages[-1]["content"][0]["text"].split("\n\n", 1)[0]) == (
            current.context["state"]
        )
        if index == 0:
            assert len(messages) == 2 and current.context[PRIOR_KEY] is None
        else:
            assert [message["role"] for message in messages] == [
                "system", "user", "assistant", "user",
            ]
            assert image_pair(messages[1]) == env.before_snapshots[index - 1].context["images"]
            encoded = messages[2]["content"].split("```json\n", 1)[1].split("\n```", 1)[0]
            assert json.loads(encoded) == env.macros[index - 1]
            assert current.context[PRIOR_KEY]["executed_action"] == env.macros[index - 1]
            assert set(current.context[PRIOR_KEY]["before"]) == RAW_FIELDS
            assert PRIOR_KEY not in current.context[PRIOR_KEY]["before"]
        restored, target, metadata = archive.load_labeled_observation(
            output / "archive", row["uid"],
        )
        assert {key: value for key, value in restored.context.items()
                if key != "student_encoding_ms"} == current.context
        assert target.values.shape == (2, 7)
        assert metadata["behavior"] == "student"
        assert metadata["teacher_context_mode"] == "one_transition"
        assert metadata["teacher_context_sha256"] == protocol_sha256(contract)
        assert metadata["executed_action"] == env.actions[index].tolist()
        record = json.loads((output / row["archive_record"]).read_text())
        assert record["schema_version"] == 3
        if index:
            prior_images = record["context"][PRIOR_KEY]["before"]["images"]
            assert all(set(item) == {"path", "sha256", "width", "height"} for item in prior_images)
            assert all(item["width"] == item["height"] == 512 for item in prior_images)
    verified = continuation.load_verified_replay_chain(output)
    assert len(verified["replay"]) == 3
    assert verified["state"]["teacher_context_manifest"] == contract


def test_v5_history_encoder_and_initial_checkpoint_survive_online_continuation(
    monkeypatch, tmp_path, cfg,
):
    cfg = Config(**{**cfg.to_dict(), "vlm_state_encoding": "continuous",
                    "vlm_history_mode": "one_transition"})
    parent, child = tmp_path / "parent", tmp_path / "child"
    summary, _, _, _, _ = run(monkeypatch, cfg, parent, labels=3)
    initial = torch.load(parent / "initial-checkpoint.pt", weights_only=True)
    final = saved(parent)
    assert initial["updates"] == initial["total_labels"] == 0
    assert initial["input_calibration"] == final["input_calibration"]
    assert final["input_calibration"]["kind"] == "continuous-history-v5-fixed-physical-v1"
    assert final["model_spec"]["feature_dim"] == 32  # Fake semantic width1, real v5 layout.
    assert summary["initial_checkpoint_sha256"] == continuation.sha256(
        parent / "initial-checkpoint.pt",
    )
    assert len(summary["update_diagnostics"]) == summary["optimizer_updates"] == 1
    run(monkeypatch, cfg, child, labels=1, continue_from=parent)
    assert saved(child)["input_calibration"] == final["input_calibration"]


def test_upstream_contract_keeps_actual_unclipped_student_macro_in_label_history(
    monkeypatch, tmp_path, cfg,
):
    cfg = Config(**{**cfg.to_dict(), "robot_action_contract": "upstream",
                    "teacher_control_contract": False})
    action = np.array([1.5, 0, 0, 0, 0, 0, -1.25], dtype=np.float32)
    monkeypatch.setattr(diagnostic.Student, "act", lambda *a, **k: (action.copy(), 0.0))
    output = tmp_path / "upstream"
    _, env, _, requests, _ = run(monkeypatch, cfg, output, labels=2)
    assert env.macros[0]["arm"]["x"] == 30.0
    assert env.macros[0]["gripper"]["width"] == -10.0
    assistant = json.loads(requests[1]["messages"][2]["content"][8:-4])
    assert assistant == env.macros[0]
    verified = continuation.load_verified_replay_chain(output, require_teacher_evidence=True)
    assert all(row["metadata"]["robot_action_contract"] == "upstream"
               for row in verified["raw_records"].values())


def test_continuation_restores_replay_but_starts_new_empty_physics_history(
    monkeypatch, tmp_path, cfg,
):
    parent, child = tmp_path / "parent", tmp_path / "child"
    _, oldenv, _, _, _ = run(monkeypatch, cfg, parent, labels=2)
    summary, env, events, requests, _ = run(monkeypatch, cfg, child, labels=1, continue_from=parent)
    assert env.resets == [0]  # Never refit on resume.
    assert events == ["student_step", "teacher_query"]
    assert len(requests[0]["messages"]) == 2
    assert env.before_snapshots[0].context[PRIOR_KEY] is None
    assert (env.before_snapshots[0].context[EPISODE_KEY]
            != oldenv.before_snapshots[0].context[EPISODE_KEY])
    state = saved(child)
    assert state["teacher_context_manifest"] == saved(parent)["teacher_context_manifest"]
    assert state["updates"] == 2 and state["total_labels"] == 3
    assert summary["physics_resume"] is False
    assert summary["cumulative_counters"]["labels"] == 3
    verified = continuation.load_verified_replay_chain(child)
    assert len(verified["replay"]) == 3 and len(verified["nodes"]) == 2


def test_changed_context_contract_rejects_continuation_before_environment(
    monkeypatch, tmp_path, cfg,
):
    parent = tmp_path / "parent"
    run(monkeypatch, cfg, parent, labels=2)
    changed = copy.deepcopy(cfg)
    changed.teacher_context_limit = 11000
    monkeypatch.setattr(diagnostic, "FrozenVLMEncoder", lambda *a, **k: pytest.fail("No encoder"))
    monkeypatch.setattr(diagnostic, "PearLibero", lambda *a, **k: pytest.fail("No simulator"))
    with pytest.raises(ValueError, match="request contract|protocol|config"):
        diagnostic.run(changed, diagnostic.Settings(), tmp_path / "rejected", [0],
                       diagnostic.Budget(labels=1, updates_per_batch=1), continue_from=parent)
    assert not (tmp_path / "rejected").exists()


def test_rehashed_raw_context_metadata_cannot_disagree_with_checkpoint(monkeypatch, tmp_path, cfg):
    parent = tmp_path / "parent"
    run(monkeypatch, cfg, parent, labels=2)
    traces = json.loads((parent / "trace.json").read_text())
    path = parent / traces[1]["archive_record"]
    record = json.loads(path.read_text())
    record["metadata"]["teacher_context_sha256"] = "0" * 64
    record.pop("record_sha256")
    record["record_sha256"] = archive._sha(archive._json_bytes(record))
    path.write_text(json.dumps(record))
    traces[1]["record_sha256"] = record["record_sha256"]
    (parent / "trace.json").write_text(json.dumps(traces))
    continuation.bind_finished_run(parent, True)  # Rebind outer hashes to exercise semantic checks.
    monkeypatch.setattr(diagnostic, "FrozenVLMEncoder", lambda *a, **k: pytest.fail("No encoder"))
    monkeypatch.setattr(diagnostic, "PearLibero", lambda *a, **k: pytest.fail("No simulator"))
    with pytest.raises(ValueError, match="teacher context differs from its owning checkpoint"):
        diagnostic.run(cfg, diagnostic.Settings(), tmp_path / "rejected", [0],
                       diagnostic.Budget(labels=1, updates_per_batch=1), continue_from=parent)
    assert not (tmp_path / "rejected").exists()


def test_prior_image_blob_corruption_rejects_raw_archive_and_continuation(
    monkeypatch, tmp_path, cfg,
):
    parent = tmp_path / "parent"
    run(monkeypatch, cfg, parent, labels=2)
    traces = json.loads((parent / "trace.json").read_text())
    record = json.loads((parent / traces[1]["archive_record"]).read_text())
    descriptor = record["context"][PRIOR_KEY]["before"]["images"][0]
    (parent / "archive" / descriptor["path"]).write_bytes(b"corrupted prior PNG")
    with pytest.raises(ValueError, match="blob hash"):
        archive.load_labeled_observation(parent / "archive", traces[1]["uid"])
    with pytest.raises(ValueError, match="blob hash"):
        continuation.load_verified_replay_chain(parent)


def test_invalid_teacher_sample_stops_after_student_action_without_archive_or_update(
    monkeypatch, tmp_path, cfg,
):
    env, events, _, _ = dependencies(monkeypatch, cfg, fault=True)
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="truncated"):
        diagnostic.run(cfg, diagnostic.Settings(), output, [0],
                       diagnostic.Budget(labels=2, updates_per_batch=1))
    assert events == ["student_step", "teacher_query"] and env.actors == ["student"]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["labels"] == summary["optimizer_updates"] == 0
    assert summary["teacher_queries"] == summary["student_executed_actions"] == 1
    assert (output / "label-000/response.txt").exists()
    assert not (output / "archive/observations").exists()
