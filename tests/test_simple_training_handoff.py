import importlib.util
import sys
from pathlib import Path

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
