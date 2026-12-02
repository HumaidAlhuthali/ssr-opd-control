import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1]/"scripts"/(name+".py"))
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


training, handoff = load("simple_opd_train"), load("simple_handoff")


def head(objective="forward_kl"):
    model = training.StableMacroHead(5, objective, hidden=8)
    model.input_normalizer.configure_fixed(torch.zeros(5), torch.ones(5), feature_schema="test")
    return model


def test_floor_in_density_and_portable_reload(tmp_path):
    model = head()
    with torch.no_grad():
        model.log_scales.bias.fill_(-20)
    x = torch.randn(3, 5)
    scales = model.parameters_for(x)[3]
    assert float(scales[..., :3].min().detach()) >= .05 - 1e-7
    torch.testing.assert_close(scales[..., 3:], torch.full_like(scales[..., 3:], .1))
    y = torch.zeros(3, 2, 7)
    y[..., 3] = .1 / torch.pi  # 0.1 radians, not 0.1 normalized units
    loss = model.sample_losses(x, y).mean()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(model.means.bias.grad).all()
    path = tmp_path/"checkpoint.pt"
    training.save_portable_checkpoint(path, model, {}, label_count=3,
                                     round_name="test", objective="forward_kl")
    restored, _ = training.load_portable_checkpoint(path)
    torch.testing.assert_close(restored.parameters_for(x)[3], scales)
    torch.testing.assert_close(restored.deterministic_action_tensor(x),
                               model.deterministic_action_tensor(x))


def test_refinement_has_fresh_adam_and_keeps_mse_trunk_trainable():
    model = head("mse")
    model.arm_body.requires_grad_(False)
    x, y, valid = torch.randn(4, 5), torch.zeros(4, 2, 7), torch.ones(4, 2, dtype=torch.bool)
    y[..., 0] = .3
    first, _ = training.train_head(features=x, targets=y, valid=valid, encoder_manifest={},
                                  objective="mse", parent_head=model, updates=3)
    second, _ = training.train_head(features=x, targets=y, valid=valid, encoder_manifest={},
                                   objective="mse", parent_head=model, updates=3)
    assert all(p.requires_grad for p in first.arm_body.parameters())
    assert not torch.equal(first.means.weight, model.means.weight)
    for key in first.state_dict():
        torch.testing.assert_close(first.state_dict()[key], second.state_dict()[key])


def test_regularization_keeps_discrete_inputs_and_is_disabled_at_evaluation(tmp_path):
    # Two 17-value observations + seven previous-action fields + history-valid.
    excluded = [16, 33, 40, 41]
    model = training.StableMacroHead(42, "forward_kl", hidden=8, dropout=.1,
        input_jitter_std=.02, jitter_excluded_indices=excluded)
    model.input_normalizer.configure_fixed(torch.zeros(42), torch.ones(42), feature_schema="test")
    x = torch.ones(64, 42)
    seen = []
    handle = model.arm_body.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
    model.train()
    model.parameters_for(x)
    handle.remove()
    torch.testing.assert_close(seen[0][:, excluded], x[:, excluded], atol=0, rtol=0)
    continuous = [i for i in range(42) if i not in excluded]
    assert .015 < float((seen[0][:, continuous]-x[:, continuous]).std()) < .025
    assert isinstance(model.arm_body[0], torch.nn.Linear)
    assert isinstance(model.arm_body[2], torch.nn.Dropout)
    model.eval()
    first, second = model.parameters_for(x), model.parameters_for(x)
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    path = tmp_path / "regularized.pt"
    training.save_portable_checkpoint(path, model, {}, label_count=64,
                                     round_name="test", objective="forward_kl")
    restored, _ = training.load_portable_checkpoint(path)
    assert not restored.training
    torch.testing.assert_close(restored.deterministic_action_tensor(x),
                               model.deterministic_action_tensor(x), atol=0, rtol=0)


def test_minibatch_regularization_replays_deterministically_and_rejects_bad_weights():
    model = head("mse")
    x = torch.randn(10, 5)
    y, valid = torch.zeros(10, 2, 7), torch.ones(10, 2, dtype=torch.bool)
    y[..., 0] = .2
    options = dict(features=x, targets=y, valid=valid, encoder_manifest={}, objective="mse",
        parent_head=model, updates=12, batch_size=16, optimizer_kind="adamw", weight_decay=.01,
        min_lr=1e-5, state_weights=torch.tensor([2/3]*3+[1/7]*7))
    first, loss1 = training.train_head(**options)
    second, loss2 = training.train_head(**options)
    assert loss1 == loss2 and len(loss1) == 12
    for key in first.state_dict():
        torch.testing.assert_close(
            first.state_dict()[key], second.state_dict()[key], atol=0, rtol=0)
    with pytest.raises(ValueError, match="weights"):
        training.train_head(**{**options, "state_weights": torch.zeros(10)})


def test_empty_grasp_reads_native_nested_width_and_budget_applies():
    policy = handoff.SimpleAdaptiveHandoff(head("mse"), torch.randn(4, 5),
        handoff.SimpleHandoffConfig(uncertainty_threshold=100, ood_distance_threshold=100,
                                    max_teacher_calls_per_episode=1))
    policy.last_was_close = True
    context = {"state": {"gripper": {"width": .4}}}
    assert policy.choose_actor(torch.zeros(5), context)[:2] == ("teacher", "empty_grasp_detected")
    policy.teacher_calls = 1
    assert policy.choose_actor(torch.zeros(5), context)[:2] == (
        "student", "teacher_budget_exhausted")
    with pytest.raises(ValueError, match="mode"):
        handoff.SimpleHandoffConfig(mode="typo")


def test_empty_grasp_rescue_persists_until_nonempty_close_cue():
    policy = handoff.SimpleAdaptiveHandoff(head("mse"), torch.randn(4, 5),
        handoff.SimpleHandoffConfig(uncertainty_threshold=100, ood_distance_threshold=100))
    context = {"state": {"gripper": {"width": .4}}}
    policy.last_was_close = True
    assert policy.choose_actor(torch.zeros(5), context)[0] == "teacher"
    policy.last_was_close = False
    assert policy.choose_actor(torch.zeros(5), context)[1] == "continuing_empty_grasp_recovery"
    context["state"]["gripper"]["width"] = 4.3
    policy.last_was_close = True
    assert policy.choose_actor(torch.zeros(5), context)[0] == "student"
    assert not policy.recovering_empty_grasp


def test_teacher_and_student_gripper_history_share_physical_semantics(monkeypatch):
    experiment = load("simple_vlm_experiment")
    encoder = object.__new__(experiment.CanonicalHistoryEncoder)
    for value, expected in [(-.125, -1), (-1., -1), (0., 0), (.125, 1), (1., 1)]:
        raw = np.zeros(20, dtype=np.float32)
        raw[-2], raw[-1] = value, 1
        monkeypatch.setattr(experiment.FrozenVLMEncoder, "encode", lambda *_: raw.copy())
        actual = encoder.encode(None)
        assert actual[-2] == expected
        np.testing.assert_array_equal(actual[:-2], raw[:-2])
        assert actual[-1] == 1


def test_archived_teacher_pair_preserves_units_without_clipping_or_averaging():
    experiment = load("simple_vlm_experiment")
    commands = [dict(arm=dict(x=25, y=0, z=-15, roll=0, pitch=0, yaw=0),
                     gripper=dict(width=g)) for g in (-1, 1)]
    values = experiment.teacher_sample_tensor(commands)
    assert values.shape == (2, 7)
    torch.testing.assert_close(values[:, 0], torch.tensor([1.25, 1.25]))
    torch.testing.assert_close(values[:, 2], torch.tensor([-.75, -.75]))
    torch.testing.assert_close(values[:, 6], torch.tensor([-.125, .125]))


def test_reference_encoding_keeps_single_draw_masked(monkeypatch, tmp_path):
    experiment = load("simple_vlm_experiment")
    record = SimpleNamespace(observation=object(), action=np.arange(7, dtype=np.float32),
                             provenance={"source_turn": "trial-0/turn-000"})
    encoder = SimpleNamespace(manifest={"feature_dim": 5},
                              encode=lambda obs: np.arange(5, dtype=np.float32))
    monkeypatch.setattr(experiment, "encoder_for", lambda _: encoder)
    monkeypatch.setattr(experiment, "causal_input_digest", lambda *_: "identical-causal-input")
    monkeypatch.setattr(experiment, "load_pear_demonstrations",
                        lambda _: SimpleNamespace(records=[record, record]))
    experiment.encode(dict(device="cuda", reference_demonstrations=[dict(
        path="archive", name="reference", task_id=1, trial_id=0)]), tmp_path)
    data = torch.load(tmp_path/"features.pt", weights_only=True)
    assert data["valid"].tolist() == [[True, False]]
    torch.testing.assert_close(data["targets"][0, 0], torch.from_numpy(record.action))
    assert data["rows"][0]["teacher_samples"] == 1
    assert data["encoder_device"] == "cuda"
    assert len(data["rows"]) == 1  # Repeated visits do not inflate unique-state budgets.


@pytest.mark.parametrize("actor,same_action,expected", [
    ("teacher", True, True), ("student", True, False), ("teacher", False, False),
])
def test_teacher_reasoning_is_bound_to_its_own_executed_action(
        monkeypatch, actor, same_action, expected):
    load("teacher_reasoning_quality")
    load("pear_recovery_probe")
    collector = load("collect_pear_trajectories")
    teacher = object.__new__(collector.HistoryTeacher)
    teacher.orientation_reference, teacher.ledger, teacher.ledger_turns = False, [], 12
    teacher.prior_reasoning_tokens, teacher.prior_reasoning = 2, "Observed, then decided."
    teacher.prior_reasoning_action = {"command": 1}
    teacher.reasoning_tokenizer = SimpleNamespace(
        encode=lambda *_, **__: SimpleNamespace(ids=[1, 2, 3]),
        decode=lambda ids: str(ids))
    teacher.prompt_budget = SimpleNamespace(validate=lambda _: None)
    monkeypatch.setattr(collector.PearTeacher, "build_payload", lambda *_: dict(messages=[
        dict(role="system", content="Robot"), dict(role="assistant", content="Action"),
        dict(role="user", content=[])]))
    observation = SimpleNamespace(context={collector.PRIOR_KEY: dict(
        actor=actor, executed_action={"command": 1 if same_action else 2})})
    payload = teacher.build_payload(observation, 2)
    assert ("reasoning_content" in payload["messages"][1]) is expected
    assert "reasoning_content" not in observation.context
