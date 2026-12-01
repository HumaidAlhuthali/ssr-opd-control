"""A bounded diagnostic must preserve pure on-policy ordering and stop on faults."""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch
from PIL import Image

from ssr_opd.config import Config
from ssr_opd.observation_archive import load_labeled_observation
from ssr_opd.pear import PearTeacher, encode_action, image_to_base64
from ssr_opd.types import Observation
from ssr_opd.vlm import encoder_preprocessing_manifest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "student_online_diagnostic",
    ROOT / "scripts/diagnose_student_online.py",
)
diagnostic = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = diagnostic
SPEC.loader.exec_module(diagnostic)


def config(**changes):
    values = dict(
        environment="pear_libero",
        mode="opd",
        student_encoder="smolvlm",
        student_mean_initialization="zero",
        student_initial_action_std=diagnostic.INITIAL_STD,
        pear_root=str(ROOT / "tests/fixtures/fake_pear"),
        simulator_python="unused",
        train_trials=[0, 1, 2],
        validation_trials=list(range(10, 40)),
        test_trials=list(range(40, 50)),
        hidden=8,
        components=2,
        batch_size=2,
        learning_rate=0.0001,
        device="cpu",
        teacher_samples=2,
        handoff={"min_validation_episodes": 10},
    )
    values.update(changes)
    return Config(**values)


class FakeRawEnv:
    feature_dim, action_dim, action_kind = 8, 7, "samples"

    def __init__(self, events, *, horizon=10):
        self.events, self.horizon = events, horizon
        self.resets, self.actions = [], []
        self.observation = None
        self.closed = False
        self.image = image_to_base64(Image.new("RGB", (2, 2), "red"))

    def make_observation(self, native, x):
        return Observation(
            np.zeros(8, dtype=np.float32),
            dict(
                state=dict(
                    arm=dict(x=x, y=0.0, z=20.0, roll=0.0, pitch=0.0, yaw=0.0),
                    gripper=dict(width=8.0),
                ),
                instruction="put the black bowl on the plate",
                images=[self.image] * 2,
                native_steps=native,
                native_step_limit=self.horizon,
                gripper_command=1.0,
                motion_outcome="reached",
            ),
        )

    def reset(self, trial):
        self.resets.append(trial)
        self.observation = self.make_observation(0, float(trial))
        return self.observation

    def step(self, action):
        self.events.append("student_step")
        self.actions.append(action.copy())
        current = self.observation.context["native_steps"] + 1
        x = self.observation.context["state"]["arm"]["x"] + 1
        # Catch accidental use of a live pre-action context after env.step.
        self.observation.context["state"]["arm"]["x"] = -999.0
        self.observation = self.make_observation(current, x)
        return self.observation, current == self.horizon, False

    def close(self):
        self.closed = True


class FakeEncoder:
    def __init__(self, *args, spatial_side=0, state_encoding="legacy", history_mode="none",
                 action_contract="bounded"):
        self.manifest = encoder_preprocessing_manifest("test", "test", 1,
                                                      spatial_side, state_encoding, history_mode,
                                                      action_contract)
        self.feature_dim = self.manifest["feature_dim"]

    def encode(self, observation):
        values = np.zeros(self.feature_dim, dtype=np.float32)
        offset = (self.manifest["observation_feature_dim"]
                  if self.manifest.get("history_mode") == "one_transition" else 0)
        values[offset] = observation.context["state"]["arm"]["x"]
        values[-1] = (float(observation.context.get("previous_transition") is not None)
                      if offset else 1.0)
        if offset:
            values[:offset] = values[offset:2 * offset]
            if observation.context.get("previous_transition") is not None:
                values[0] = observation.context["previous_transition"]["before"][
                    "state"]["arm"]["x"]
        return values


def dependencies(monkeypatch, cfg, *, fault=False, horizon=10):
    events, requests = [], []
    env = FakeRawEnv(events, horizon=horizon)
    teacher_action = encode_action(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))

    def handler(request):
        events.append("teacher_query")
        payload = json.loads(request.content)
        requests.append(payload)
        choice = dict(
            finish_reason="length" if fault else "stop",
            message=dict(content="```json\n" + json.dumps(teacher_action) + "\n```"),
        )
        return httpx.Response(200, json={
            "id": "test-request", "model": cfg.teacher_model,
            "choices": [dict(choice, index=index) for index in range(2)],
        })

    teacher = PearTeacher(
        cfg.teacher_url,
        cfg.teacher_model,
        cfg.pear_root,
        samples=2,
        transport=httpx.MockTransport(handler),
    )
    teacher.healthcheck = lambda: None
    teacher.manifest = {"id": cfg.teacher_model}
    monkeypatch.setattr(diagnostic, "FrozenVLMEncoder", FakeEncoder)
    monkeypatch.setattr(diagnostic, "PearLibero", lambda *a, **kw: env)
    monkeypatch.setattr(diagnostic, "PearTeacher", lambda *a, **kw: teacher)
    return env, events, requests


@pytest.mark.parametrize("anneal", [False, True])
def test_student_executes_before_immutable_prestate_label_and_keeps_episode(
    monkeypatch, tmp_path, anneal
):
    cfg = config(
        **(
            dict(student_covariance_mode="fixed", student_fixed_action_std=diagnostic.INITIAL_STD)
            if anneal
            else {}
        )
    )
    env, events, requests = dependencies(monkeypatch, cfg)
    output = tmp_path / "bounded"
    summary = diagnostic.run(
        cfg,
        diagnostic.Settings(),
        output,
        [0, 1],
        diagnostic.Budget(labels=4, label_batch=2, updates_per_batch=2),
        anneal_covariance=anneal,
    )
    assert events == ["student_step", "teacher_query"] * 4
    # Every training start calibrates features, then one collection episode runs.
    assert env.resets == [0, 1, 2, 0]
    assert len({item["path"] for item in summary["video_recordings"]}) == 4
    assert len(env.actions) == summary["labels"] == summary["teacher_queries"] == 4
    assert summary["optimizer_updates"] == 4
    assert summary["teacher_executed_actions"] == 0
    assert summary["long_run_authorized"] is False
    assert env.closed and summary["collection_segments"][0]["truncated"]
    assert [
        json.loads(r["messages"][-1]["content"][0]["text"].split("\n\n")[0])["arm"]["x"]
        for r in requests
    ] == [0.0, 1.0, 2.0, 3.0]
    trace = json.loads((output / "trace.json").read_text())
    for index, row in enumerate(trace):
        observation, target, metadata = load_labeled_observation(output / "archive", row["uid"])
        assert observation.context["state"]["arm"]["x"] == index
        assert metadata["behavior"] == "student" and metadata["action_selection"] == "sample"
        assert metadata["policy_version"] == (0 if index < 2 else 2)
        assert target.values.shape == (2, 7)
        np.testing.assert_array_equal(metadata["executed_action"], env.actions[index])
        assert (output / f"label-{index:03d}/response.txt").exists()
    state = torch.load(output / "checkpoint.pt", weights_only=True)
    assert state["updates"] == state["total_labels"] == 4
    assert state["config"] == json.loads((output / "config.json").read_text())
    assert state["model_spec"] == diagnostic.student_parameters(cfg, FakeEncoder().feature_dim)
    assert state["model"]["input_normalizer.fitted"].item()
    if anneal:
        assert state["covariance_schedule"]["fraction"] == 1.0
        assert state["model_spec"]["fixed_action_std"] == diagnostic.INITIAL_STD
        torch.testing.assert_close(
            state["model"]["fixed_action_std"], torch.tensor(diagnostic.FINAL_STD)
        )
    assert not (output / "preflight.json").exists()


def test_teacher_failure_stops_after_one_student_action_and_keeps_raw_response(
    monkeypatch, tmp_path
):
    cfg = config()
    env, events, _ = dependencies(monkeypatch, cfg, fault=True)
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="truncated"):
        diagnostic.run(
            cfg,
            diagnostic.Settings(),
            output,
            [0, 1],
            diagnostic.Budget(labels=4, label_batch=2, updates_per_batch=2),
        )
    assert events == ["student_step", "teacher_query"]
    assert len(env.actions) == 1 and env.closed
    assert (output / "label-000/response.txt").exists()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["labels"] == summary["optimizer_updates"] == 0
    assert summary["teacher_queries"] == summary["student_executed_actions"] == 1
    assert summary["error"]["type"] == "ValueError"
    assert not (output / "archive/observations").exists()


def test_continuous_calibration_uses_all_training_starts_and_fixed_physical_rules(
    monkeypatch, tmp_path,
):
    cfg = config(vlm_state_encoding="continuous")
    env, _, _ = dependencies(monkeypatch, cfg)
    output = tmp_path / "continuous-calibration"
    summary = diagnostic.run(
        cfg, diagnostic.Settings(), output, [0],
        diagnostic.Budget(labels=2, label_batch=2, updates_per_batch=1),
    )
    assert env.resets == [0, 1, 2, 0]
    initialization = summary["initialization"]
    assert initialization["calibration_trials"] == cfg.train_trials
    metadata = initialization["input_calibration"]
    assert metadata["kind"] == "continuous-v4-fixed-physical-v1"
    assert metadata["unique_observations"] == 3
    assert metadata["rules"]["gripper_command"] == {"mean": 0.0, "scale": 1.0}
    state = torch.load(output / "checkpoint.pt", weights_only=True)
    assert state["input_calibration"] == metadata
    assert state["model"]["input_normalizer.scale"][-1] == 1
    assert state["model"]["input_normalizer.mean"][-1] == 0


def test_duplicate_continuous_calibration_stops_before_teacher_or_motion(monkeypatch, tmp_path):
    cfg = config(vlm_state_encoding="continuous")
    env, events, _ = dependencies(monkeypatch, cfg)
    monkeypatch.setattr(FakeEncoder, "encode", lambda self, obs: np.ones(self.feature_dim))
    with pytest.raises(ValueError, match="three unique observations"):
        diagnostic.run(cfg, diagnostic.Settings(), tmp_path / "duplicates", [0])
    assert env.resets == [0, 1, 2]
    assert events == [] and env.closed


def continuous_checkpoint(tmp_path):
    cfg = config(vlm_state_encoding="continuous", vlm_spatial_side=2)
    encoder = FakeEncoder(spatial_side=2, state_encoding="continuous")
    student = diagnostic.Student(**diagnostic.student_parameters(cfg, encoder.feature_dim))
    features = torch.zeros(3, encoder.feature_dim)
    features[:, 0] = torch.arange(3.)
    student.fit_input_normalizer(features, encoder_manifest=encoder.manifest)
    student.input_normalizer.calibration_metadata["training_trial_ids"] = cfg.train_trials
    checkpoint = dict(
        config=cfg.to_dict(), model_spec=student.spec, model=student.state_dict(),
        encoder_manifest=encoder.manifest,
        input_calibration=student.input_normalizer.calibration_metadata,
    )
    path = tmp_path / "candidate.pt"
    return cfg, encoder, student, checkpoint, path


@pytest.mark.parametrize("changed", [
    "missing_manifest", "missing_field", "field_order", "command_semantics",
    "missing_calibration", "legacy_calibration", "duplicate_trials", "few_observations",
    "rgb_scale", "angle_mean", "width_scale", "command_mean", "command_scale",
])
def test_continuous_checkpoint_reuse_rejects_incomplete_or_old_calibration_before_motion(
    monkeypatch, tmp_path, changed,
):
    cfg, _, _, state, path = continuous_checkpoint(tmp_path)
    if changed == "missing_manifest":
        state.pop("encoder_manifest")
    elif changed == "missing_field":
        state["encoder_manifest"].pop("prompt_template")
    elif changed == "field_order":
        state["encoder_manifest"]["proprio_fields"].reverse()
    elif changed == "command_semantics":
        state["encoder_manifest"]["gripper_command"]["required"] = False
    elif changed == "missing_calibration":
        state.pop("input_calibration")
    elif changed == "legacy_calibration":
        state["input_calibration"]["kind"] = "training-feature-standardization-v1"
    elif changed == "duplicate_trials":
        state["input_calibration"]["training_trial_ids"] = [0, 1, 1]
    elif changed == "few_observations":
        state["input_calibration"]["unique_observations"] = 2
    else:
        # semantic width=1, two 2x2 RGB cameras=24, followed by 11 proprio fields.
        key, index, value = {
            "rgb_scale": ("scale", 1, 0.05), "angle_mean": ("mean", 28, 1.0),
            "width_scale": ("scale", 34, 0.05), "command_mean": ("mean", 35, 1.0),
            "command_scale": ("scale", 35, 0.05),
        }[changed]
        state["model"][f"input_normalizer.{key}"][index] = value
    torch.save(state, path)
    env, events, _ = dependencies(monkeypatch, cfg)
    with pytest.raises(ValueError, match="encoder manifest|calibration"):
        diagnostic.run(
            cfg, diagnostic.Settings(), tmp_path / "rejected", [0],
            diagnostic.Budget(labels=1, updates_per_batch=1), path,
        )
    assert events == [] and env.resets == [] and env.closed


def test_corrected_continuous_checkpoint_reuse_preserves_exact_statistics_without_refit(tmp_path):
    cfg, encoder, original, state, path = continuous_checkpoint(tmp_path)
    torch.save(state, path)
    # No environment is supplied: any reset or recalibration would fail this load.
    loaded, provenance = diagnostic.make_student(cfg, encoder, None, [0], path, False)
    assert provenance["kind"] == "checkpoint"
    assert loaded.input_normalizer.calibration_metadata == state["input_calibration"]
    for key, value in original.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0, atol=0)


def test_legacy_checkpoint_without_new_metadata_still_loads(tmp_path):
    cfg = config()
    encoder = FakeEncoder()
    original = diagnostic.Student(**diagnostic.student_parameters(cfg, encoder.feature_dim))
    original.fit_input_normalizer(torch.stack([torch.zeros(8), torch.ones(8)]))
    path = tmp_path / "legacy.pt"
    torch.save(dict(config=cfg.to_dict(), model_spec=original.spec,
                    model=original.state_dict()), path)
    loaded, _ = diagnostic.make_student(cfg, encoder, None, [0], path, False)
    assert loaded.input_normalizer.calibration_metadata is None
    for key, value in original.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0, atol=0)


def test_diagnostic_source_binding_includes_execution_history_and_shared_validator():
    sources = diagnostic.source_hashes(config())
    for name in ("execution_history", "robotics_preflight", "config", "sim_worker", "replay",
                 "types"):
        path = ROOT / "src/ssr_opd" / f"{name}.py"
        assert sources[name] == dict(path=str(path), sha256=diagnostic.control.digest(path))


@pytest.mark.parametrize(
    "budget",
    [
        diagnostic.Budget(labels=17),
        diagnostic.Budget(updates_per_batch=401),
        diagnostic.Budget(labels=16, label_batch=1, updates_per_batch=400),
        diagnostic.Budget(max_evaluation_actions=221),
        diagnostic.Budget(labels=True),
    ],
)
def test_hard_limits_reject_before_any_external_work(monkeypatch, tmp_path, budget):
    monkeypatch.setattr(diagnostic, "FrozenVLMEncoder", lambda *a, **kw: pytest.fail("No load"))
    with pytest.raises(ValueError, match="Diagnostic"):
        diagnostic.run(config(), diagnostic.Settings(), tmp_path / "forbidden", [0], budget)
    assert not (tmp_path / "forbidden").exists()


@pytest.mark.parametrize("trials", [[0, 1, 2, 3], [0, 0], [10], [40]])
def test_only_three_unique_training_starts_allowed(tmp_path, trials):
    with pytest.raises(ValueError, match="training trial"):
        diagnostic.run(config(), diagnostic.Settings(), tmp_path / "forbidden", trials)
    assert not (tmp_path / "forbidden").exists()


def test_larger_explicit_optimizer_ceiling_is_cpu_only():
    budget = diagnostic.Budget(
        labels=10, label_batch=1, updates_per_batch=400, max_total_updates=4000
    )
    assert diagnostic.validate_request(config(), diagnostic.Settings(), [0], budget, None, ())
    with pytest.raises(ValueError, match="CPU-only"):
        diagnostic.validate_request(
            config(device="mps"), diagnostic.Settings(), [0], budget, None, ()
        )


@pytest.mark.parametrize("field,value", [("vlm_spatial_side", 16),
                                        ("vlm_state_encoding", "continuous")])
def test_feature_incompatible_checkpoint_is_rejected_before_teacher_call(monkeypatch, tmp_path,
                                                                       field, value):
    cfg = config()
    dependencies(monkeypatch, cfg)
    output = tmp_path / "initial"
    diagnostic.run(
        cfg, diagnostic.Settings(), output, [0, 1], diagnostic.Budget(labels=1, updates_per_batch=1)
    )
    changed = config(**{field: value})
    env, events, _ = dependencies(monkeypatch, changed)
    with pytest.raises(ValueError, match=f"feature/context mismatch: {field}"):
        diagnostic.run(
            changed,
            diagnostic.Settings(),
            tmp_path / "mismatch",
            [0, 1],
            diagnostic.Budget(labels=1, updates_per_batch=1),
            output / "checkpoint.pt",
        )
    assert events == [] and env.resets == []


def test_student_evaluation_distinguishes_native_completion_from_truncation(tmp_path):
    class Student:
        def eval(self):
            return self

        def act(self, features, deterministic=False):
            return (np.zeros(7) if deterministic else torch.randn(7).numpy()), 0.0

    cfg = config()
    for cap in (1, 3):
        folder = tmp_path / f"cap-{cap}"
        folder.mkdir()
        records = diagnostic.evaluate_student(
            FakeRawEnv([], horizon=3), Student(), cfg, [0], "sample", folder, cap
        )
        record = records[0]
        assert record["teacher_queries"] == 0
        assert record["completed"] == (cap == 3)
        assert record["truncated"] == (cap == 1)
        assert record["native_steps"] == cap
    first = json.loads((tmp_path / "cap-1/evaluation-sample-trial-0/turn-000.json").read_text())
    second = json.loads((tmp_path / "cap-3/evaluation-sample-trial-0/turn-000.json").read_text())
    assert first["requested_action"] == second["requested_action"]
    original = copy.deepcopy(first["before"]["state"])
    assert original["arm"]["x"] == 0  # Fake environment mutates its live old context.


@pytest.mark.parametrize(
    "changes,anneal,match",
    [
        ({"student_mean_initialization": "default"}, False, "zero mean"),
        ({"student_initial_action_std": None}, False, "initial arm scales"),
        ({"student_feature_normalization": "none"}, False, "standardized"),
        ({}, True, "explicit fixed covariance"),
    ],
)
def test_fresh_model_settings_must_be_explicit_before_loading(
    monkeypatch, tmp_path, changes, anneal, match
):
    monkeypatch.setattr(diagnostic, "FrozenVLMEncoder", lambda *a, **kw: pytest.fail("No load"))
    with pytest.raises(ValueError, match=match):
        diagnostic.run(
            config(**changes),
            diagnostic.Settings(),
            tmp_path / "invalid",
            [0],
            anneal_covariance=anneal,
        )
    assert not (tmp_path / "invalid").exists()


def fixed_checkpoint(monkeypatch, output):
    cfg = config(
        student_covariance_mode="fixed",
        student_fixed_action_std=diagnostic.INITIAL_STD,
        student_initial_action_std=None,
    )
    dependencies(monkeypatch, cfg)
    diagnostic.run(
        cfg,
        diagnostic.Settings(),
        output,
        [0, 1],
        diagnostic.Budget(labels=1, updates_per_batch=1),
        anneal_covariance=True,
    )
    return cfg, output / "checkpoint.pt"


def test_fixed_checkpoint_evaluation_needs_no_anneal_flag_or_teacher(monkeypatch, tmp_path):
    cfg, checkpoint = fixed_checkpoint(monkeypatch, tmp_path / "source")
    original = torch.load(checkpoint, weights_only=True)
    assert original["config"]["student_initial_action_std"] is None
    assert original["model_spec"]["initial_action_std"] is None
    env, events, _ = dependencies(monkeypatch, cfg, horizon=3)
    monkeypatch.setattr(diagnostic, "PearTeacher", lambda *a, **kw: pytest.fail("No teacher"))
    output = tmp_path / "evaluation-only"
    summary = diagnostic.run(
        cfg,
        diagnostic.Settings(),
        output,
        [0],
        diagnostic.Budget(labels=0),
        checkpoint,
        evaluation_modes=["deterministic"],
    )
    assert events == ["student_step"] * 3
    assert env.resets == [0]
    assert summary["teacher_queries"] == summary["labels"] == summary["optimizer_updates"] == 0
    assert summary["student_evaluations"][0]["completed"]
    assert summary["covariance_schedule"] is None
    evaluated = torch.load(output / "checkpoint.pt", weights_only=True)
    for name, tensor in original["model"].items():
        torch.testing.assert_close(evaluated["model"][name], tensor, rtol=0, atol=0)
    assert evaluated["model_spec"] == original["model_spec"]
    assert evaluated["config"] == original["config"]


@pytest.mark.parametrize("origin", ["saved", "requested"])
def test_loaded_checkpoint_rejects_model_config_disagreement(monkeypatch, tmp_path, origin):
    cfg, checkpoint = fixed_checkpoint(monkeypatch, tmp_path / "source")
    if origin == "saved":
        state = torch.load(checkpoint, weights_only=True)
        state["config"]["student_mean_initialization"] = "default"
        checkpoint = tmp_path / "misreported.pt"
        torch.save(state, checkpoint)
    else:
        cfg = Config(**{**cfg.to_dict(), "student_mean_initialization": "default"})
    env, events, _ = dependencies(monkeypatch, cfg)
    monkeypatch.setattr(diagnostic, "PearTeacher", lambda *a, **kw: pytest.fail("No teacher"))
    with pytest.raises(ValueError, match=f"Candidate {origin} model/config mismatch"):
        diagnostic.run(
            cfg,
            diagnostic.Settings(),
            tmp_path / "rejected",
            [0],
            diagnostic.Budget(labels=0),
            checkpoint,
            evaluation_modes=["sample"],
        )
    assert events == [] and env.resets == []
