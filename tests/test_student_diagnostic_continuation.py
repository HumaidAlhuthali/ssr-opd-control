"""Exact learner continuation uses unit fakes; no teacher or simulator services."""

import copy
import json
import random

import numpy as np
import pytest
import torch
from test_student_online_diagnostic import FakeEncoder, config, dependencies, diagnostic

from ssr_opd import diagnostic_continuation as continuation
from ssr_opd.policy import Student
from ssr_opd.replay import Example
from ssr_opd.types import TeacherTarget


def saved(path):
    return torch.load(path / "checkpoint.pt", weights_only=True)


def rebind(path, state=None):
    if state is not None:
        torch.save(state, path / "checkpoint.pt")
    continuation.bind_finished_run(path, True)


def start(monkeypatch, path, *, evaluate=(), fixed=False):
    cfg = config(
        **(
            dict(student_covariance_mode="fixed", student_fixed_action_std=diagnostic.INITIAL_STD)
            if fixed
            else {}
        )
    )
    dependencies(monkeypatch, cfg, horizon=3)
    summary = diagnostic.run(
        cfg,
        diagnostic.Settings(),
        path,
        [0],
        diagnostic.Budget(labels=2, label_batch=1, updates_per_batch=2),
        evaluation_modes=evaluate,
        anneal_covariance=fixed,
    )
    return cfg, summary


def invoke(monkeypatch, cfg, parent, output, **kwargs):
    env, events, requests = dependencies(monkeypatch, cfg, horizon=3)
    summary = diagnostic.run(
        cfg,
        diagnostic.Settings(),
        output,
        [0],
        diagnostic.Budget(labels=1, label_batch=1, updates_per_batch=1),
        continue_from=parent,
        **kwargs,
    )
    return summary, env, events, requests


def assert_tensors_exact(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tensors_exact(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_tensors_exact(a, b)
    else:
        assert left == right


def test_next_action_update_and_adam_match_in_memory_reference(monkeypatch, tmp_path):
    parent, child = tmp_path / "parent", tmp_path / "child"
    cfg, first_summary = start(monkeypatch, parent)
    state = saved(parent)
    student = Student(**state["model_spec"])
    student.load_state_dict(state["model"])
    trainer = continuation.validate_optimizer(
        student, state["optimizer"], state["updates"], cfg.learning_rate
    )
    rng = np.random.default_rng()
    continuation.restore_rng(state["rng_state"], rng, cfg.device)
    # The continuation explicitly starts a fresh trial-0 episode: same reset features.
    features = state["replay"][0]["features"].numpy().copy()
    expected_action, _ = student.act(features, deterministic=False)
    replay = [
        Example(
            e["uid"],
            e["features"].numpy(),
            TeacherTarget(e["kind"], e["values"].numpy()),
            e["policy_version"],
            e["behavior"],
            e["iteration"],
        )
        for e in state["replay"]
    ]
    replay.append(Example("new", features, replay[0].target, trainer.updates, "student", 0))
    chosen = rng.integers(len(replay), size=cfg.batch_size)
    expected_loss = trainer.update([replay[i] for i in chosen])
    expected_rng = continuation.capture_rng(rng, cfg.device)
    losses = []
    original_update = diagnostic.DistillationTrainer.update

    def audited_update(self, batch):
        result = original_update(self, batch)
        losses.append(result)
        return result

    monkeypatch.setattr(diagnostic.DistillationTrainer, "update", audited_update)
    summary, env, events, requests = invoke(monkeypatch, cfg, parent, child)
    result = saved(child)
    trace = json.loads((child / "trace.json").read_text())[0]
    np.testing.assert_array_equal(trace["requested_normalized"], expected_action)
    assert losses == [expected_loss]
    assert_tensors_exact(result["model"], student.state_dict())
    assert_tensors_exact(result["optimizer"], trainer.optimizer.state_dict())
    assert_tensors_exact(result["rng_state"], expected_rng)
    assert events == ["student_step", "teacher_query"] and len(requests) == 1
    assert env.resets == [0]  # No refit and no claimed physics resume.
    assert result["updates"] == 5 and result["total_labels"] == 3
    assert summary["labels"] == summary["teacher_queries"] == summary["optimizer_updates"] == 1
    assert summary["cumulative_counters"]["labels"] == first_summary["labels"] + 1
    assert summary["cumulative_counters"]["optimizer_updates"] == 5
    assert summary["physics_resume"] is False
    assert result["lineage"][0]["run_id"] == state["run_id"]
    assert len({e["uid"] for e in result["replay"]}) == 3
    assert all(
        e["uid"].startswith(result["replay_origins"][e["uid"]] + "-episode-")
        for e in result["replay"]
    )


def test_evaluation_does_not_change_future_training_rng(monkeypatch, tmp_path):
    cfg, _ = start(monkeypatch, tmp_path / "no-eval")
    start(monkeypatch, tmp_path / "eval", evaluate=("sample", "deterministic"))
    first, second = saved(tmp_path / "no-eval"), saved(tmp_path / "eval")
    assert_tensors_exact(first["model"], second["model"])
    assert_tensors_exact(first["rng_state"], second["rng_state"])
    invoke(monkeypatch, cfg, tmp_path / "no-eval", tmp_path / "next-a")
    invoke(monkeypatch, cfg, tmp_path / "eval", tmp_path / "next-b")
    assert_tensors_exact(saved(tmp_path / "next-a")["model"], saved(tmp_path / "next-b")["model"])


def test_fixed_covariance_continuation_never_reheats(monkeypatch, tmp_path):
    cfg, _ = start(monkeypatch, tmp_path / "parent", fixed=True)
    before = saved(tmp_path / "parent")
    summary, _, _, _ = invoke(
        monkeypatch, cfg, tmp_path / "parent", tmp_path / "child", anneal_covariance=True
    )
    after = saved(tmp_path / "child")
    assert summary["covariance_schedule"]["start"] == before["model"]["fixed_action_std"].tolist()
    assert (after["model"]["fixed_action_std"] <= before["model"]["fixed_action_std"]).all()
    assert after["model_spec"]["fixed_action_std"] == diagnostic.INITIAL_STD


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("optimizer_step", "Adam step"),
        ("optimizer_lr", "hyperparameters"),
        ("optimizer_moment", "moments"),
        ("optimizer_missing", "state count"),
        ("optimizer_order", "parameter mapping"),
        ("replay_target", "target differs"),
        ("replay_features", "features differs"),
        ("replay_dtype", "features differs"),
        ("replay_duplicate", "UID uniqueness"),
        ("replay_missing", "Replay count"),
        ("origin", "origin"),
        ("rng", "RNG device"),
        ("source", "source code"),
        ("config", "config binding"),
        ("counts", "metadata mismatch"),
    ],
)
def test_deep_corruption_rejected_before_external_work(monkeypatch, tmp_path, mutation, match):
    parent = tmp_path / "parent"
    cfg, _ = start(monkeypatch, parent)
    state = saved(parent)
    identifier = next(iter(state["optimizer"]["state"]))
    if mutation == "optimizer_step":
        state["optimizer"]["state"][identifier]["step"] += 1
    elif mutation == "optimizer_lr":
        state["optimizer"]["param_groups"][0]["lr"] *= 2
    elif mutation == "optimizer_moment":
        state["optimizer"]["state"][identifier]["exp_avg"].flatten()[0] = float("nan")
    elif mutation == "optimizer_missing":
        del state["optimizer"]["state"][identifier]
    elif mutation == "optimizer_order":
        # Same-shaped hidden biases would pass a shape-only Adam mapping check.
        ids = state["optimizer"]["param_groups"][0]["params"]
        ids[1], ids[3] = ids[3], ids[1]
    elif mutation == "replay_target":
        state["replay"][0]["values"][0, 0] += 0.1
    elif mutation == "replay_features":
        state["replay"][0]["features"][0] += 0.1
    elif mutation == "replay_dtype":
        state["replay"][0]["features"] = state["replay"][0]["features"].double()
    elif mutation == "replay_duplicate":
        state["replay"][1] = copy.deepcopy(state["replay"][0])
    elif mutation == "replay_missing":
        state["replay"].pop()
    elif mutation == "origin":
        state["replay_origins"][state["replay"][0]["uid"]] = "invented"
    elif mutation == "rng":
        state["rng_state"]["device"] = "cuda"
    elif mutation == "source":
        state["source_sha256"]["student_diagnostic"] = "wrong"
    elif mutation == "config":
        state["config"]["teacher_temperature"] += 0.1
    elif mutation == "counts":
        state["cumulative_counters"]["labels"] += 1
    rebind(parent, state)  # Test deeper validation, not just the outer checksum.
    monkeypatch.setattr(diagnostic, "FrozenVLMEncoder", lambda *a, **k: pytest.fail("No encoder"))
    with pytest.raises(ValueError, match=match):
        diagnostic.run(
            cfg,
            diagnostic.Settings(),
            tmp_path / "rejected",
            [0],
            diagnostic.Budget(labels=1, updates_per_batch=1),
            continue_from=parent,
        )
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("kind", ["png", "features", "values"])
def test_any_corrupted_raw_blob_rejects_continuation(monkeypatch, tmp_path, kind):
    parent = tmp_path / "parent"
    cfg, _ = start(monkeypatch, parent)
    trace = json.loads((parent / "trace.json").read_text())[0]
    record = json.loads((parent / trace["archive_record"]).read_text())
    descriptor = {
        "png": record["images"][0],
        "features": record["features"],
        "values": record["target"]["values"],
    }[kind]
    (parent / "archive" / descriptor["path"]).write_bytes(b"corrupt")
    monkeypatch.setattr(diagnostic, "FrozenVLMEncoder", lambda *a, **k: pytest.fail("No encoder"))
    with pytest.raises(ValueError, match="blob hash"):
        diagnostic.run(
            cfg,
            diagnostic.Settings(),
            tmp_path / "rejected",
            [0],
            diagnostic.Budget(labels=1, updates_per_batch=1),
            continue_from=parent,
        )


def test_all_ancestor_archives_and_checkpoints_remain_bound(monkeypatch, tmp_path):
    cfg, _ = start(monkeypatch, tmp_path / "parent")
    invoke(monkeypatch, cfg, tmp_path / "parent", tmp_path / "child")
    state = saved(tmp_path / "parent")
    state["model"][next(iter(state["model"]))] += 1
    rebind(tmp_path / "parent", state)
    monkeypatch.setattr(diagnostic, "FrozenVLMEncoder", lambda *a, **k: pytest.fail("No encoder"))
    with pytest.raises(ValueError, match="Ancestor checkpoint changed"):
        diagnostic.run(
            cfg,
            diagnostic.Settings(),
            tmp_path / "rejected",
            [0],
            diagnostic.Budget(labels=1, updates_per_batch=1),
            continue_from=tmp_path / "child",
        )


@pytest.mark.parametrize(
    "labels,updates,ceiling", [(17, 1, 1600), (1, 1601, 1600), (1, 1, 4000), (0, 0, 4000)]
)
def test_per_segment_continuation_caps(labels, updates, ceiling):
    with pytest.raises(ValueError, match="16 new labels"):
        continuation.check_caps(continuation.zero_counts(), labels, updates, ceiling)


@pytest.mark.parametrize("labels,updates", [(64, 100), (3, 6400)])
def test_cumulative_caps_are_independent(labels, updates):
    previous = continuation.zero_counts()
    previous.update(labels=labels, optimizer_updates=updates)
    with pytest.raises(ValueError, match="lineage cap"):
        continuation.check_caps(previous, 1, 1, 1600)


def test_mutually_exclusive_modes_and_weights_only_stays_fresh(monkeypatch, tmp_path):
    cfg, _ = start(monkeypatch, tmp_path / "parent")
    with pytest.raises(ValueError, match="mutually exclusive"):
        diagnostic.run(
            cfg,
            diagnostic.Settings(),
            tmp_path / "invalid",
            [0],
            checkpoint=tmp_path / "parent/checkpoint.pt",
            continue_from=tmp_path / "parent",
        )
    dependencies(monkeypatch, cfg)
    result = diagnostic.run(
        cfg,
        diagnostic.Settings(),
        tmp_path / "weights",
        [0],
        diagnostic.Budget(labels=1, updates_per_batch=1),
        checkpoint=tmp_path / "parent/checkpoint.pt",
    )
    state = saved(tmp_path / "weights")
    assert result["labels"] == state["total_labels"] == state["updates"] == 1
    assert state["lineage"] == [] and len(state["replay"]) == 1
    assert state["initialization"]["source_updates"] == 4


def test_faulted_or_unbound_parent_cannot_continue(monkeypatch, tmp_path):
    cfg, _ = start(monkeypatch, tmp_path / "parent")
    summary_path = tmp_path / "parent/summary.json"
    summary = json.loads(summary_path.read_text())
    summary["execution_uncertain"] = True
    summary_path.write_text(json.dumps(summary))
    rebind(tmp_path / "parent")
    monkeypatch.setattr(diagnostic, "FrozenVLMEncoder", lambda *a, **k: pytest.fail("No encoder"))
    with pytest.raises(ValueError, match="Faulted or incomplete"):
        diagnostic.run(
            cfg,
            diagnostic.Settings(),
            tmp_path / "rejected",
            [0],
            diagnostic.Budget(labels=1, updates_per_batch=1),
            continue_from=tmp_path / "parent",
        )


def test_rng_helpers_restore_numpy_python_and_torch():
    rng = np.random.default_rng(12)
    random.seed(13)
    torch.manual_seed(14)
    state = continuation.capture_rng(rng, "cpu")
    expected = (rng.integers(100, size=4), random.random(), torch.randn(4))
    continuation.restore_rng(state, rng, "cpu")
    np.testing.assert_array_equal(rng.integers(100, size=4), expected[0])
    assert random.random() == expected[1]
    torch.testing.assert_close(torch.randn(4), expected[2], rtol=0, atol=0)


def test_verified_model_is_not_reread_after_encoder_startup(monkeypatch, tmp_path):
    cfg, _ = start(monkeypatch, tmp_path / "parent")
    state = saved(tmp_path / "parent")
    original_digest = continuation.sha256(tmp_path / "parent/checkpoint.pt")
    changed = copy.deepcopy(state)
    name = next(key for key in changed["model"] if key.startswith("body."))
    changed["model"][name].add_(10)
    torch.save(changed, tmp_path / "parent/checkpoint.pt")
    model, provenance = diagnostic.make_student(
        cfg,
        FakeEncoder(),
        None,
        [0],
        tmp_path / "parent/checkpoint.pt",
        False,
        validated_state=state,
        validated_checkpoint_sha256=original_digest,
    )
    assert_tensors_exact(model.state_dict(), state["model"])
    assert provenance["checkpoint_sha256"] == original_digest


def test_actual_four_segment_lineage_stops_at_64_labels(monkeypatch, tmp_path):
    cfg = config()
    previous = None
    budget = diagnostic.Budget(labels=16, label_batch=1, updates_per_batch=1)
    for index in range(4):
        dependencies(monkeypatch, cfg, horizon=3)
        output = tmp_path / f"segment-{index}"
        result = diagnostic.run(
            cfg, diagnostic.Settings(), output, [0], budget, continue_from=previous
        )
        assert result["labels"] == 16
        assert result["cumulative_counters"]["labels"] == (index + 1) * 16
        state = saved(output)
        episodes = {row["episode_id"] for row in state["replay"]}
        assert len(episodes) == (index + 1) * 6  # Horizon3, so 16 states span six resets.
        for row in state["replay"]:
            assert row["uid"].split(":")[0] == row["episode_id"]
            assert row["uid"].rsplit(":", 1)[0] == row["episode_id"]
            assert row["trial_id"] == 0
            assert row["step"] == int(row["uid"].rsplit(":", 1)[1])
        previous = output
    monkeypatch.setattr(diagnostic, "FrozenVLMEncoder", lambda *a, **k: pytest.fail("No encoder"))
    with pytest.raises(ValueError, match="lineage cap"):
        diagnostic.run(
            cfg,
            diagnostic.Settings(),
            tmp_path / "rejected",
            [0],
            diagnostic.Budget(labels=1, updates_per_batch=1),
            continue_from=previous,
        )
    assert not (tmp_path / "rejected").exists()


def test_continuous_v4_calibration_survives_continuation_without_resets(monkeypatch, tmp_path):
    cfg = config(vlm_state_encoding="continuous", vlm_spatial_side=2)
    dependencies(monkeypatch, cfg)
    diagnostic.run(
        cfg,
        diagnostic.Settings(),
        tmp_path / "parent",
        [0],
        diagnostic.Budget(labels=1, updates_per_batch=1),
    )
    before = saved(tmp_path / "parent")
    _, env, _, _ = invoke(monkeypatch, cfg, tmp_path / "parent", tmp_path / "child")
    after = saved(tmp_path / "child")
    assert env.resets == [0]
    assert after["input_calibration"] == before["input_calibration"]
    assert after["encoder_manifest"] == before["encoder_manifest"]
    for name in ("mean", "scale", "fitted"):
        torch.testing.assert_close(
            after["model"]["input_normalizer." + name],
            before["model"]["input_normalizer." + name],
            rtol=0,
            atol=0,
        )


def test_zero_label_evaluation_continuation_preserves_teacher_binding(monkeypatch, tmp_path):
    cfg, _ = start(monkeypatch, tmp_path / "parent")
    dependencies(monkeypatch, cfg, horizon=3)
    monkeypatch.setattr(diagnostic, "PearTeacher", lambda *a, **k: pytest.fail("No query"))
    diagnostic.run(
        cfg,
        diagnostic.Settings(),
        tmp_path / "eval",
        [0],
        diagnostic.Budget(labels=0),
        evaluation_modes=("sample",),
        continue_from=tmp_path / "parent",
    )
    assert (tmp_path / "eval/teacher-model.json").read_bytes() == (
        tmp_path / "parent/teacher-model.json"
    ).read_bytes()
    assert saved(tmp_path / "eval")["updates"] == saved(tmp_path / "parent")["updates"]
    assert_tensors_exact(
        saved(tmp_path / "eval")["rng_state"], saved(tmp_path / "parent")["rng_state"]
    )


def test_read_only_chain_returns_verified_raw_records_without_constructing_model(
    monkeypatch,
    tmp_path,
):
    cfg, _ = start(monkeypatch, tmp_path / "parent")
    invoke(monkeypatch, cfg, tmp_path / "parent", tmp_path / "child")
    monkeypatch.setattr(continuation, "Student", lambda *a, **k: pytest.fail("No model"))
    verified = continuation.load_verified_replay_chain(tmp_path / "child")
    assert len(verified["nodes"]) == 2
    assert len(verified["raw_records"]) == len(verified["replay"]) == 3
    for example in verified["replay"]:
        raw = verified["raw_records"][example.uid]
        np.testing.assert_array_equal(raw["observation"].features, example.features)
        np.testing.assert_array_equal(raw["target"].values, example.target.values)
        assert raw["metadata"]["episode_id"] == example.uid.rsplit(":", 1)[0]
