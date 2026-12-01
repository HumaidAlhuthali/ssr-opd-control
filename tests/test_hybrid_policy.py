import math

import numpy as np
import pytest
import torch
from torch.distributions import Independent, Normal

from ssr_opd.covariance_annealing import annealed_action_std
from ssr_opd.export import InferencePolicy, export_checkpoint
from ssr_opd.hybrid_distribution import HybridActionMixture
from ssr_opd.losses import sampled_forward_cross_entropy
from ssr_opd.pear import SCALE, encode_action
from ssr_opd.policy import Student


def test_joint_modes_preserve_arm_gripper_correlation():
    torch.manual_seed(21)
    loc = torch.zeros(2, 6)
    loc[:, 0] = torch.tensor([-2.0, 2.0])
    dist = HybridActionMixture(
        torch.zeros(2), loc, torch.full_like(loc, 0.01),
        torch.tensor([[0.0, -100.0, -100.0], [-100.0, -100.0, 0.0]]),
    )
    actions = dist.sample((10000,))
    assert (actions[:, 0] < -1).sum() > 4000
    assert (actions[:, 0] > 1).sum() > 4000
    assert torch.equal(actions[:, 0].sign(), actions[:, 6])
    good = torch.tensor([-2.0, 0, 0, 0, 0, 0, -1])
    mismatched = good.clone()
    mismatched[-1] = 1
    assert dist.log_prob(good) > dist.log_prob(mismatched) + 90


def test_hold_is_an_exact_discrete_action_when_sampled():
    dist = HybridActionMixture(
        torch.zeros(1), torch.zeros(1, 6), torch.ones(1, 6),
        torch.tensor([[-1000.0, 0.0, -1000.0]]),
    )
    assert torch.equal(dist.sample((2000,))[:, 6], torch.zeros(2000))
    assert dist.mean[6] == 0
    assert dist.variance[6] == 0


def test_raw_teacher_width_changes_use_exact_sign_not_a_deadband():
    probs = torch.tensor([[0.2, 0.3, 0.5]])
    dist = HybridActionMixture(torch.zeros(1), torch.zeros(1, 6), torch.ones(1, 6), probs.log())
    targets = torch.zeros(7, 7)
    targets[:, 6] = torch.tensor([-1e6, -1.0, -1e-9, 0.0, 1e-9, 2.0, 1e6])
    arm_log_density = Independent(Normal(torch.zeros(6), torch.ones(6)), 1).log_prob(
        torch.zeros(6)
    )
    expected = arm_log_density + torch.tensor([0.2, 0.2, 0.2, 0.3, 0.5, 0.5, 0.5]).log()
    torch.testing.assert_close(dist.log_prob(targets), expected)


def test_batch_and_sample_dimensions_broadcast_without_mixing_components():
    torch.manual_seed(22)
    dist = HybridActionMixture(
        torch.randn(2, 1, 4), torch.randn(1, 3, 4, 6),
        torch.ones(1, 3, 4, 6), torch.randn(2, 3, 4, 3),
    )
    samples = dist.sample((4, 5))
    assert dist.batch_shape == (2, 3)
    assert samples.shape == (4, 5, 2, 3, 7)
    assert dist.log_prob(samples).shape == (4, 5, 2, 3)
    assert dist.mean.shape == dist.variance.shape == (2, 3, 7)
    assert torch.isfinite(dist.log_prob(samples)).all()
    assert set(samples[..., 6].unique().tolist()) <= {-1, 0, 1}


def test_log_prob_and_variance_match_explicit_joint_reference():
    weights = torch.tensor([0.3, 0.7])
    loc = torch.tensor([[0.0] * 6, [2.0] * 6])
    scale = torch.tensor([[0.4] * 6, [0.8] * 6])
    grip_probs = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    dist = HybridActionMixture(weights.log(), loc, scale, grip_probs.log())
    target = torch.tensor([0.5] * 6 + [-0.00001])
    arms = Independent(Normal(loc, scale), 1)
    expected_log_prob = (
        weights * arms.log_prob(target[:6]).exp() * grip_probs[:, 0]
    ).sum().log()
    torch.testing.assert_close(dist.log_prob(target), expected_log_prob)
    torch.manual_seed(23)
    sampled = dist.sample((30000,))
    torch.testing.assert_close(sampled.mean(0), dist.mean, rtol=0, atol=0.025)
    torch.testing.assert_close(sampled.var(0), dist.variance, rtol=0, atol=0.04)


def test_joint_distillation_gradients_reach_arm_gripper_and_mixture():
    torch.manual_seed(24)
    student = Student(5, 7, "samples", hidden=12, components=2, gripper_mode="categorical")
    features = torch.randn(3, 5)
    targets = torch.randn(3, 2, 7, requires_grad=True)
    loss = sampled_forward_cross_entropy(student.distribution(features), targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert targets.grad is None
    for gradient in torch.split(student.head.bias.grad, [2, 12, 12, 6]):
        assert torch.isfinite(gradient).all()
        assert gradient.norm() > 0


def test_logsumexp_stays_finite_for_extreme_mixture_and_gripper_logits():
    logits = torch.tensor([1000.0, -1000.0], requires_grad=True)
    grip = torch.tensor([[1000.0, 0.0, -1000.0], [-1000.0, 0.0, 1000.0]], requires_grad=True)
    dist = HybridActionMixture(logits, torch.zeros(2, 6), torch.ones(2, 6), grip)
    target = torch.tensor([0.0] * 6 + [1.0])
    loss = -dist.log_prob(target)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert torch.isfinite(grip.grad).all()


def test_deterministic_action_uses_gripper_from_the_selected_arm_component():
    student = Student(3, 7, "samples", hidden=8, components=2, gripper_mode="categorical")
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.zero_()
        # Component 1 wins. Its gripper chooses HOLD; component 0 would choose CLOSE.
        student.head.bias.copy_(torch.tensor(
            [0.0, 2.0] + [-1.0] * 6 + [1.0] * 6 + [0.0] * 12
            + [9.0, 0.0, 0.0, 0.0, 9.0, 0.0]
        ))
    inputs = torch.randn(4, 3)
    expected = torch.tensor([[1.0] * 6 + [0.0]]).expand(4, -1)
    torch.testing.assert_close(student.deterministic_action_tensor(inputs), expected)
    torch.testing.assert_close(InferencePolicy(student)(inputs), expected)
    for features in inputs:
        action, uncertainty = student.act(features.numpy(), deterministic=True)
        np.testing.assert_array_equal(action, expected[0].numpy())
        assert np.isfinite(uncertainty)


def test_exported_hybrid_policy_matches_runtime_with_variable_batches(tmp_path):
    torch.manual_seed(25)
    student = Student(5, 7, "samples", hidden=12, components=3, gripper_mode="categorical")
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(dict(model_spec=student.spec, model=student.state_dict(),
                    config={"environment": "pear_libero"}), checkpoint)
    metadata = export_checkpoint(str(checkpoint), str(tmp_path / "export"))
    exported = torch.export.load(tmp_path / "export/student.pt2").module()
    for batch in (1, 4, 17):
        features = torch.randn(batch, 5)
        actual = exported(features)
        torch.testing.assert_close(actual, student.deterministic_action_tensor(features))
        assert set(actual[:, 6].unique().tolist()) <= {-1, 0, 1}
        for row, expected in zip(features, actual):
            action, _ = student.act(row.numpy(), deterministic=True)
            np.testing.assert_allclose(action, expected.detach().numpy(), atol=1e-6)
    assert "exact gripper" in metadata["output"]


def test_separate_gripper_checkpoint_and_export_preserve_joint_action_contract(tmp_path):
    torch.manual_seed(33)
    student = Student(5, 7, "samples", hidden=12, components=2, gripper_mode="categorical",
                      feature_normalization="standardize", separate_gripper_body=True)
    student.fit_input_normalizer(torch.randn(8, 5) + 40)
    assert student.spec["separate_gripper_body"] is True
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(dict(model_spec=student.spec, model=student.state_dict(),
                    config={"environment": "pear_libero"}), checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    restored = Student(**saved["model_spec"])
    restored.load_state_dict(saved["model"], strict=True)
    export_checkpoint(str(checkpoint), str(tmp_path / "export"))
    exported = torch.export.load(tmp_path / "export/student.pt2").module()
    for batch in (1, 4, 11):
        features = torch.randn(batch, 5) + 40
        torch.testing.assert_close(restored(features), student(features), rtol=0, atol=0)
        actual = exported(features)
        torch.testing.assert_close(actual, student.deterministic_action_tensor(features))
        assert set(actual[:, 6].unique().tolist()) <= {-1, 0, 1}
        samples = restored.distribution(features).sample((3,))
        assert samples.shape == (3, batch, 7)
        assert set(samples[..., 6].unique().tolist()) <= {-1, 0, 1}


def test_disabled_separate_gripper_preserves_legacy_spec_state_and_random_stream():
    torch.manual_seed(34)
    old = Student(5, 7, "samples", hidden=12, components=1, gripper_mode="categorical")
    old_rng = torch.get_rng_state()
    torch.manual_seed(34)
    disabled = Student(5, 7, "samples", hidden=12, components=1, gripper_mode="categorical",
                       separate_gripper_body=False)
    assert "separate_gripper_body" not in old.spec
    assert old.spec == disabled.spec
    assert torch.equal(old_rng, torch.get_rng_state())
    assert not any(key.startswith("gripper_") for key in disabled.state_dict())
    disabled.load_state_dict(old.state_dict(), strict=True)
    restored = Student(**old.spec)
    restored.load_state_dict(old.state_dict(), strict=True)
    inputs = torch.randn(3, 5)
    torch.testing.assert_close(restored(inputs), old(inputs), rtol=0, atol=0)


@pytest.mark.parametrize("kwargs", [
    {"gripper_mode": "continuous"}, {"image_side": 2}, {"separate_gripper_body": 1},
])
def test_separate_gripper_rejects_nonvector_or_nonhybrid_and_nonboolean_settings(kwargs):
    options = dict(gripper_mode="categorical", separate_gripper_body=True)
    options.update(kwargs)
    with pytest.raises(ValueError, match="[Ss]eparate gripper|separate_gripper_body"):
        Student(31, 7, "samples", **options)


def test_old_continuous_checkpoint_spec_and_weights_still_load():
    old = Student(5, 7, "samples", hidden=12)
    with torch.no_grad():
        scale_offset = old.components * (1 + old.action_dim)
        old.head.weight[scale_offset:] = 0
        old.head.bias[scale_offset:] = -100  # exercise the legacy floor after loading
    legacy_spec = {
        key: value for key, value in old.spec.items()
        if key not in ("gripper_mode", "feature_normalization", "min_action_std",
                       "mean_initialization", "initial_action_std", "covariance_mode",
                       "fixed_action_std")
    }
    restored = Student(**legacy_spec)
    restored.load_state_dict(old.state_dict())
    inputs = torch.randn(2, 5)
    torch.testing.assert_close(old(inputs), restored(inputs))
    torch.testing.assert_close(
        old.deterministic_action_tensor(inputs), restored.deterministic_action_tensor(inputs)
    )
    assert restored.gripper_mode == "continuous"
    assert restored.feature_normalization == "none"
    assert restored.min_action_std == math.exp(-4)
    # Check actual distribution parameters against the old seven-dimensional rule.
    output = restored(inputs)
    k, a = restored.components, restored.action_dim
    _, expected_loc, expected_log_scale = torch.split(output, [k, k * a, k * a], -1)
    distribution = restored.distribution(inputs).component_distribution.base_dist
    torch.testing.assert_close(distribution.loc, expected_loc.reshape(-1, k, a))
    torch.testing.assert_close(
        distribution.scale, expected_log_scale.reshape(-1, k, a).clamp(-4, 1).exp()
    )


def test_normalized_hybrid_policy_preserves_calibration_across_checkpoint_and_export(tmp_path):
    torch.manual_seed(26)
    student = Student(
        5, 7, "samples", hidden=12, components=2,
        gripper_mode="categorical", feature_normalization="standardize",
    )
    inputs = torch.randn(8, 5) + 40
    with pytest.raises(RuntimeError, match="[Ff]it"):
        student(inputs)
    student.fit_input_normalizer(inputs)
    original_mean = student.input_normalizer.mean.clone()
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(dict(model_spec=student.spec, model=student.state_dict(),
                    config={"environment": "pear_libero"}), checkpoint)
    metadata = export_checkpoint(str(checkpoint), str(tmp_path / "export"))
    assert metadata["input_normalization"] == {
        "kind": "standardize", "included_in_artifact": True, "fit_at_inference": False,
    }
    exported = torch.export.load(tmp_path / "export/student.pt2").module()
    for size in (1, 3):
        features = torch.randn(size, 5) + 40
        torch.testing.assert_close(
            exported(features), student.deterministic_action_tensor(features)
        )
    torch.testing.assert_close(student.input_normalizer.mean, original_mean)
    with pytest.raises(RuntimeError, match="already"):
        student.fit_input_normalizer(inputs + 100)


@pytest.mark.parametrize("kind, action_dim", [("categorical", 7), ("samples", 6)])
def test_hybrid_gripper_requires_the_robot_action_shape(kind, action_dim):
    with pytest.raises(ValueError, match="six arm"):
        Student(5, action_dim, kind, gripper_mode="categorical")


def test_hybrid_noise_floor_quantiles_are_below_pinned_controller_tolerances():
    # PEAR MotionController.POS_TOL_M=0.003 and ROT_TOL_RAD=0.02. This isolates
    # irreducible floor noise around zero means, not total noise of a trained policy.
    torch.manual_seed(27)
    student = Student(3, 7, "samples", hidden=8, components=1, gripper_mode="categorical")
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.zero_()
        student.head.bias[7:13] = -100  # six log standard deviations
        student.head.bias[13:] = torch.tensor([-1000.0, 0.0, -1000.0])
    distribution = student.distribution(torch.zeros(1, 3))
    torch.testing.assert_close(distribution.arm_scale, torch.full((1, 1, 6), 0.001))
    actions = distribution.sample((30000,))[:, 0]
    physical_deltas = actions * torch.as_tensor(SCALE)
    translation_norm_m = physical_deltas[:, :3].norm(dim=-1) / 100
    # Sum of absolute Euler deltas bounds the rotation contributed by the three
    # elementary turns, avoiding a claim that an Euler norm is exact pose error.
    rotation_angle_bound = physical_deltas[:, 3:6].abs().sum(-1)
    assert translation_norm_m.quantile(0.99) < 0.003
    assert rotation_angle_bound.quantile(0.99) < 0.02
    assert torch.equal(actions[:, 6], torch.zeros(30000))
    assert student.spec["min_action_std"] == 0.001


def test_custom_noise_floor_is_saved_and_restored_in_model_spec():
    original = Student(
        3, 7, "samples", hidden=8, components=1,
        gripper_mode="categorical", min_action_std=0.002,
    )
    with torch.no_grad():
        original.head.weight.zero_()
        original.head.bias.zero_()
        original.head.bias[7:13] = -100
    restored = Student(**original.spec)
    restored.load_state_dict(original.state_dict())
    assert restored.min_action_std == original.spec["min_action_std"] == 0.002
    torch.testing.assert_close(
        restored.distribution(torch.zeros(1, 3)).arm_scale, torch.full((1, 1, 6), 0.002)
    )


@pytest.mark.parametrize("floor", [0, -0.1, float("nan"), float("inf"), 3.0, True])
def test_invalid_noise_floors_are_rejected(floor):
    with pytest.raises(ValueError, match="min_action_std"):
        Student(3, 7, "samples", gripper_mode="categorical", min_action_std=floor)


def test_hybrid_samples_encode_only_exact_native_gripper_commands():
    torch.manual_seed(28)
    student = Student(3, 7, "samples", hidden=8, components=2, gripper_mode="categorical")
    actions = student.distribution(torch.randn(1, 3)).sample((200,))[:, 0].numpy()
    commands = [encode_action(action)["gripper"]["width"] for action in actions]
    assert set(commands) == {-8.0, 0.0, 8.0}


@pytest.mark.parametrize("gripper_mode, dimensions", [("continuous", 7), ("categorical", 6)])
def test_opt_in_zero_means_and_axis_scales_are_exact_and_checkpointed(
    gripper_mode, dimensions, tmp_path,
):
    scales = [0.25, 0.20, 0.15] + [0.02] * (dimensions - 3)
    torch.manual_seed(29)
    student = Student(
        5, 7, "samples", hidden=12, components=3, gripper_mode=gripper_mode,
        mean_initialization="zero", initial_action_std=scales,
    )
    inputs = torch.randn(11, 5) * 40
    distribution = student.distribution(inputs)
    actual = (distribution.arm_distribution.base_dist if gripper_mode == "categorical"
              else distribution.component_distribution.base_dist)
    torch.testing.assert_close(actual.loc, torch.zeros(11, 3, dimensions), rtol=0, atol=0)
    torch.testing.assert_close(actual.scale, torch.tensor(scales).expand(11, 3, -1))
    # Calibration metadata is retained, but loading trained weights must never
    # overwrite learned means or scales with those initial values.
    with torch.no_grad():
        student.head.weight.add_(0.1)
        student.head.bias.add_(0.2)
    path = tmp_path / "initialized.pt"
    torch.save({"model_spec": student.spec, "model": student.state_dict()}, path)
    saved = torch.load(path, weights_only=True)
    restored = Student(**saved["model_spec"])
    restored.load_state_dict(saved["model"])
    torch.testing.assert_close(restored(inputs), student(inputs), rtol=0, atol=0)
    assert restored.spec["mean_initialization"] == "zero"
    assert restored.spec["initial_action_std"] == scales


def test_zero_rotation_targets_do_not_create_inverse_variance_rotation_gradients():
    torch.manual_seed(30)
    student = Student(
        5, 7, "samples", hidden=12, components=2, gripper_mode="categorical",
        mean_initialization="zero", initial_action_std=[0.25] * 3 + [0.001] * 3,
    )
    features = torch.randn(6, 5)
    targets = torch.zeros(6, 2, 7)
    targets[:, 0, :3] = torch.tensor([0.2, -0.4, 0.1])
    targets[:, 1, :3] = torch.tensor([-0.1, 0.3, -0.2])
    targets[:, 0, 6], targets[:, 1, 6] = -1, 1
    optimizer = torch.optim.Adam(student.parameters(), lr=0.001)
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        loss = sampled_forward_cross_entropy(student.distribution(features), targets)
        loss.backward()
        mean_gradient = student.head.weight.grad[2:14].reshape(2, 6, -1)
        assert torch.count_nonzero(mean_gradient[:, 3:]) == 0
        assert mean_gradient[:, :3].norm() > 0
        assert student.head.weight.grad[-6:].norm() > 0
        optimizer.step()
    # No unseen-input rotations appear while every observed rotation target is zero.
    dist = student.distribution(torch.randn(13, 5))
    assert torch.count_nonzero(dist.arm_loc[..., 3:]) == 0


@pytest.mark.parametrize("scales", [
    0.25, [0.25] * 5, [0.25] * 7, [0.25] * 5 + [True],
    [0.25] * 5 + [float("nan")], [0.25] * 5 + [float("inf")],
    [0.25] * 5 + [0.0005], [0.25] * 5 + [3.0],
])
def test_invalid_initial_action_scales_are_rejected(scales):
    with pytest.raises(ValueError, match="initial_action_std"):
        Student(5, 7, "samples", gripper_mode="categorical", initial_action_std=scales)


def test_initialization_is_rejected_for_categorical_actions_and_unknown_modes():
    with pytest.raises(ValueError, match="mean_initialization"):
        Student(5, 7, "samples", mean_initialization="unsupported")
    with pytest.raises(ValueError, match="requires sampled"):
        Student(5, 3, "categorical", mean_initialization="zero")


def test_fixed_covariance_updates_are_checkpointed_without_rewriting_initial_spec(tmp_path):
    initial = [0.25] * 3 + [0.001] * 3
    final = [0.025] * 3 + [0.001] * 3
    student = Student(5, 7, "samples", hidden=12, components=3, gripper_mode="categorical",
                      covariance_mode="fixed", fixed_action_std=initial)
    inputs = torch.randn(9, 5)
    torch.testing.assert_close(student.distribution(inputs).arm_scale,
                               torch.tensor(initial).expand(9, 3, 6))
    student.set_fixed_action_std(final)
    assert student.spec["fixed_action_std"] == initial
    assert "fixed_action_std" in dict(student.named_buffers())
    assert "fixed_action_std" not in dict(student.named_parameters())
    path = tmp_path / "annealed.pt"
    torch.save({"model_spec": student.spec, "model": student.state_dict()}, path)
    saved = torch.load(path, weights_only=True)
    restored = Student(**saved["model_spec"])
    restored.load_state_dict(saved["model"])
    torch.testing.assert_close(restored.fixed_action_std, torch.tensor(final), rtol=0, atol=0)
    torch.testing.assert_close(restored.distribution(inputs).arm_scale,
                               torch.tensor(final).expand(9, 3, 6))
    assert restored.spec["fixed_action_std"] == initial
    # Old learned-covariance state dicts gain no new persistent key.
    legacy = Student(5, 7, "samples", gripper_mode="categorical")
    assert "fixed_action_std" not in legacy.state_dict()


def test_fixed_covariance_excludes_scale_gradients_but_trains_the_joint_policy():
    torch.manual_seed(31)
    student = Student(5, 7, "samples", hidden=12, components=2, gripper_mode="categorical",
                      covariance_mode="fixed", fixed_action_std=[0.25] * 6)
    features, targets = torch.randn(4, 5), torch.randn(4, 2, 7)
    loss = sampled_forward_cross_entropy(student.distribution(features), targets)
    loss.backward()
    for grads in (student.head.weight.grad, student.head.bias.grad):
        mixture, means, scales, gripper = torch.split(grads, [2, 12, 12, 6], dim=0)
        assert mixture.norm() > 0 and means.norm() > 0 and gripper.norm() > 0
        assert torch.count_nonzero(scales) == 0
    assert student.body[0].weight.grad.norm() > 0
    assert student.fixed_action_std.grad is None
    # Unused scale outputs cannot silently change likelihood or uncertainty.
    before = student.distribution(features)
    with torch.no_grad():
        student.head.weight[14:26].fill_(1000)
        student.head.bias[14:26].fill_(-1000)
    after = student.distribution(features)
    torch.testing.assert_close(before.log_prob(targets.transpose(0, 1)),
                               after.log_prob(targets.transpose(0, 1)))
    torch.testing.assert_close(before.variance, after.variance)


def test_hybrid_variance_retains_narrow_and_rare_modes_far_from_zero():
    # E[X²]-E[X]² cancels to zero in float32 here despite nonzero arm noise
    # and a rare OPEN mode. Both are actual variability used by handoff scoring.
    distribution = HybridActionMixture(
        torch.zeros(1), torch.full((1, 6), 10_000.0), torch.full((1, 6), 0.001),
        torch.tensor([[0.0, -float("inf"), math.log(1e-8)]]),
    )
    torch.testing.assert_close(distribution.variance[:6], torch.full((6,), 1e-6))
    torch.testing.assert_close(distribution.variance[6], torch.tensor(4e-8), rtol=1e-5, atol=0)
    # Translation of all component means must not change within/between-mode
    # variance. The integer-valued offsets are exactly representable in float32.
    means = torch.tensor([[-1.0] * 6, [1.0] * 6])
    parameters = (torch.zeros(2), torch.full((2, 6), 0.001), torch.zeros(2, 3))
    centered = HybridActionMixture(parameters[0], means, parameters[1], parameters[2])
    shifted = HybridActionMixture(parameters[0], means + 10_000, parameters[1], parameters[2])
    torch.testing.assert_close(centered.variance, shifted.variance)


def test_fixed_covariance_checkpoint_export_matches_runtime_after_annealing(tmp_path):
    torch.manual_seed(32)
    student = Student(5, 7, "samples", hidden=12, components=2, gripper_mode="categorical",
                      covariance_mode="fixed", fixed_action_std=[0.25] * 6,
                      mean_initialization="zero", feature_normalization="standardize")
    student.fit_input_normalizer(torch.randn(8, 5) + 40)
    student.set_fixed_action_std([0.025] * 3 + [0.001] * 3)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"model_spec": student.spec, "model": student.state_dict(),
                "config": {"environment": "pear_libero"}}, checkpoint)
    export_checkpoint(str(checkpoint), str(tmp_path / "export"))
    exported = torch.export.load(tmp_path / "export/student.pt2").module()
    for batch in (1, 4, 11):
        features = torch.randn(batch, 5) + 40
        torch.testing.assert_close(
            exported(features), student.deterministic_action_tensor(features)
        )


@pytest.mark.parametrize("scales", [
    None, 0.25, [0.25] * 5, [0.25] * 7, [0.25] * 5 + [True],
    [0.25] * 5 + [float("nan")], [0.25] * 5 + [float("inf")],
    [0.25] * 5 + [0], [0.25] * 5 + [0.0005], [0.25] * 5 + [3.0],
])
def test_fixed_covariance_constructor_and_setter_reject_invalid_scales(scales):
    with pytest.raises(ValueError, match="fixed_action_std"):
        Student(5, 7, "samples", gripper_mode="categorical",
                covariance_mode="fixed", fixed_action_std=scales)
    student = Student(5, 7, "samples", gripper_mode="categorical",
                      covariance_mode="fixed", fixed_action_std=[0.25] * 6)
    previous = student.fixed_action_std.clone()
    with pytest.raises(ValueError, match="fixed_action_std"):
        student.set_fixed_action_std(scales)
    torch.testing.assert_close(student.fixed_action_std, previous, rtol=0, atol=0)


def test_fixed_covariance_mode_and_saved_buffer_validation():
    with pytest.raises(ValueError, match="covariance_mode"):
        Student(5, 7, "samples", covariance_mode="unknown")
    with pytest.raises(ValueError, match="hybrid"):
        Student(5, 7, "samples", covariance_mode="fixed", fixed_action_std=[0.25] * 6)
    learned = Student(5, 7, "samples", gripper_mode="categorical")
    with pytest.raises(ValueError, match="covariance_mode"):
        learned.set_fixed_action_std([0.25] * 6)
    with pytest.raises(ValueError, match="covariance_mode"):
        Student(5, 7, "samples", gripper_mode="categorical", fixed_action_std=[0.25] * 6)
    fixed = Student(5, 7, "samples", gripper_mode="categorical", min_action_std=0.03,
                    covariance_mode="fixed", fixed_action_std=[0.03] * 6)
    # Saved float32 values at the floor must survive precision rounding.
    fixed.load_state_dict(fixed.state_dict())
    corrupted = {k: v.clone() for k, v in fixed.state_dict().items()}
    corrupted["fixed_action_std"][0] = float("nan")
    with pytest.raises(ValueError, match="fixed_action_std"):
        fixed.load_state_dict(corrupted)


def test_covariance_interpolation_is_bounded_geometric_and_preserves_constant_axes():
    start, end = [0.25] * 3 + [0.001] * 3, [0.025] * 3 + [0.001] * 3
    assert annealed_action_std(start, end, 0) == start
    assert annealed_action_std(start, end, 1) == end
    middle = annealed_action_std(start, end, 0.5)
    assert middle[:3] == pytest.approx([math.sqrt(0.25 * 0.025)] * 3)
    assert middle[3:] == pytest.approx([0.001] * 3)
    assert all(low <= value <= high for low, value, high in zip(end, middle, start))


@pytest.mark.parametrize("fraction", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_covariance_interpolation_rejects_unbounded_fraction(fraction):
    with pytest.raises(ValueError, match="fraction"):
        annealed_action_std([0.25] * 6, [0.025] * 6, fraction)


@pytest.mark.parametrize("values", [[0.25] * 5, [0.25] * 5 + [0], [0.25] * 5 + [float("nan")]])
def test_covariance_interpolation_rejects_invalid_endpoints(values):
    with pytest.raises(ValueError):
        annealed_action_std(values, [0.025] * 6, 0.5)
    with pytest.raises(ValueError):
        annealed_action_std([0.25] * 6, values, 0.5)
