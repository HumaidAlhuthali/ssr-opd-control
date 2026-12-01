import copy
import math

import pytest
import torch
from torch.distributions import Categorical, Independent, Normal, kl_divergence

from ssr_opd.gaussian_opd import (
    GaussianOPDTrainer,
    HybridGaussianOPDTrainer,
    diagonal_gaussian_forward_kl,
    hybrid_gaussian_forward_kl,
)
from ssr_opd.losses import categorical_forward_kl
from ssr_opd.policy import Student


def test_exact_gaussian_kl_matches_reference_and_detaches_teacher():
    student_mean = torch.tensor([[0.2, -0.4], [-0.1, 0.3]], dtype=torch.float64,
                                requires_grad=True)
    student_std = torch.tensor([[0.3, 0.8], [1.0, 0.2]], dtype=torch.float64,
                               requires_grad=True)
    teacher_mean = torch.tensor([[0.1, -0.6], [0.7, 0.4]], dtype=torch.float64,
                                requires_grad=True)
    teacher_std = torch.tensor([[0.2, 0.7], [0.8, 0.5]], dtype=torch.float64,
                               requires_grad=True)
    actual = diagonal_gaussian_forward_kl(
        student_mean, student_std, teacher_mean, teacher_std,
    )
    reference = kl_divergence(
        Independent(Normal(teacher_mean.detach(), teacher_std.detach()), 1),
        Independent(Normal(student_mean, student_std), 1),
    ).mean()
    torch.testing.assert_close(actual, reference)
    expected_gradients = torch.autograd.grad(reference, (student_mean, student_std))
    actual.backward()
    torch.testing.assert_close(student_mean.grad, expected_gradients[0])
    torch.testing.assert_close(student_std.grad, expected_gradients[1])
    assert teacher_mean.grad is None and teacher_std.grad is None


def test_gaussian_kl_zero_and_variance_signal_are_not_mean_action_regression():
    mean = torch.tensor([[0.3, -0.5]])
    teacher_std = torch.tensor([[0.2, 0.4]])
    assert diagonal_gaussian_forward_kl(mean, teacher_std, mean, teacher_std).item() == 0
    student_std = (teacher_std / 2).requires_grad_()
    loss = diagonal_gaussian_forward_kl(mean, student_std, mean, teacher_std)
    loss.backward()
    assert loss > 0 and (student_std.grad < 0).all()
    # Close standard deviations retain a small, nonnegative divergence.
    near = diagonal_gaussian_forward_kl(
        mean.double(), teacher_std.double(), mean.double(), teacher_std.double() * (1 + 1e-6),
    )
    assert 0 < near < 1e-10


@pytest.mark.parametrize("case", ["batch", "action", "empty", "zero", "negative", "nan"])
def test_gaussian_kl_rejects_ambiguous_shapes_and_invalid_scales(case):
    mean, std = torch.zeros(2, 3), torch.ones(2, 3)
    teacher_mean, teacher_std = mean.clone(), std.clone()
    if case == "batch":
        teacher_mean = torch.zeros(1, 3)
    elif case == "action":
        teacher_std = torch.ones(2, 1)
    elif case == "empty":
        mean, std, teacher_mean, teacher_std = [torch.empty(0, 3) for _ in range(4)]
    else:
        teacher_std[0, 0] = {"zero": 0, "negative": -0.1, "nan": float("nan")}[case]
    with pytest.raises(ValueError):
        diagonal_gaussian_forward_kl(mean, std, teacher_mean, teacher_std)


def test_gaussian_trainer_rejects_non_gaussian_policies():
    for student in (
        Student(2, 3), Student(2, 2, "samples", components=2),
        Student(2, 7, "samples", components=1, gripper_mode="categorical"),
    ):
        with pytest.raises(ValueError, match="single continuous"):
            GaussianOPDTrainer(student, 0.001)


def test_gaussian_student_learns_input_conditioned_mean_and_variance_on_unseen_inputs():
    torch.manual_seed(173)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        student = Student(
            1, 2, "samples", hidden=24, components=1, min_action_std=0.01,
            mean_initialization="zero", initial_action_std=[0.4, 0.3],
        )
        trainer = GaussianOPDTrainer(student, 0.01)
        # Interleaved train/evaluation observations are disjoint. The evaluation
        # points and shuffle are used only after the fixed 300-update budget.
        train = torch.linspace(-1, 1, 17).unsqueeze(-1)
        evaluation = (train[:-1] + train[1:]) / 2

        def teacher(x):
            return (
                torch.cat((0.6 * x + 0.1, 0.2 * x.square() - 0.1), dim=-1),
                torch.cat((0.12 + 0.025 * (x + 1), 0.18 + 0.03 * x.square()), dim=-1),
            )

        for _ in range(300):
            assert math.isfinite(trainer.update(train, *teacher(train)))
        teacher_mean, teacher_std = teacher(evaluation)
        with torch.no_grad():
            gaussian = student.distribution(evaluation).component_distribution.base_dist
            mean, std = gaussian.loc[:, 0], gaussian.scale[:, 0]
            matched = diagonal_gaussian_forward_kl(mean, std, teacher_mean, teacher_std)
            shuffled = diagonal_gaussian_forward_kl(
                mean.flip(0), std.flip(0), teacher_mean, teacher_std,
            )
        assert trainer.updates == 300
        assert matched < 0.02
        assert shuffled > matched + 1
        assert (mean - teacher_mean).abs().max() < 0.03
        assert (std - teacher_std).abs().max() < 0.02
    finally:
        torch.set_num_threads(previous_threads)


def test_invalid_teacher_target_does_not_change_optimizer_or_update_count():
    student = Student(2, 2, "samples", components=1)
    trainer = GaussianOPDTrainer(student, 0.001)
    before = {key: value.clone() for key, value in student.state_dict().items()}
    with pytest.raises(ValueError, match="strictly positive"):
        trainer.update(torch.zeros(3, 2), torch.zeros(3, 2), torch.zeros(3, 2))
    assert trainer.updates == 0 and not trainer.optimizer.state
    for key, value in student.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_hybrid_kl_is_exact_product_kl_and_detaches_all_teacher_parameters():
    torch.manual_seed(174)
    mean = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    std = torch.full((4, 6), 0.4, dtype=torch.float64, requires_grad=True)
    logits = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    teacher_mean = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    teacher_std = torch.full((4, 6), 0.2, dtype=torch.float64, requires_grad=True)
    teacher_gripper = torch.tensor([[0.1, 0.2, 0.7]], dtype=torch.float64).repeat(4, 1)
    teacher_gripper.requires_grad_()
    actual = hybrid_gaussian_forward_kl(
        mean, std, logits, teacher_mean, teacher_std, teacher_gripper,
    )
    reference = (
        kl_divergence(Independent(Normal(teacher_mean.detach(), teacher_std.detach()), 1),
                      Independent(Normal(mean, std), 1))
        + kl_divergence(Categorical(probs=teacher_gripper.detach()), Categorical(logits=logits))
    ).mean()
    torch.testing.assert_close(actual, reference)
    gradients = torch.autograd.grad(reference, (mean, std, logits))
    actual.backward()
    for parameter, expected in zip((mean, std, logits), gradients, strict=True):
        torch.testing.assert_close(parameter.grad, expected)
    assert all(value.grad is None for value in (teacher_mean, teacher_std, teacher_gripper))
    with pytest.raises(ValueError, match="paired gripper"):
        hybrid_gaussian_forward_kl(mean, std, logits[:1], teacher_mean, teacher_std,
                                   teacher_gripper[:1])


@pytest.mark.parametrize("separate_gripper", [False, True])
def test_hybrid_update_holds_visited_state_and_teacher_fixed_and_resumes_exactly(separate_gripper):
    torch.manual_seed(176)
    student = Student(2, 7, "samples", hidden=8, components=1, gripper_mode="categorical",
                      separate_gripper_body=separate_gripper)
    trainer = HybridGaussianOPDTrainer(student, 0.001)
    features = torch.randn(3, 2, requires_grad=True)
    teacher_mean = torch.zeros(3, 6, requires_grad=True)
    teacher_std = torch.full((3, 6), 0.1, requires_grad=True)
    teacher_gripper = torch.full((3, 3), 1 / 3, requires_grad=True)
    trainer.update(features, teacher_mean, teacher_std, teacher_gripper)
    assert all(value.grad is None for value in (
        features, teacher_mean, teacher_std, teacher_gripper,
    ))
    # The new trainer retains the existing model/Adam/count checkpoint contract.
    saved = copy.deepcopy({
        "model": student.state_dict(), "optimizer": trainer.optimizer.state_dict(),
        "updates": trainer.updates,
    })
    restored_student = Student(**student.spec)
    restored_student.load_state_dict(saved["model"])
    restored = HybridGaussianOPDTrainer(restored_student, 0.001)
    restored.optimizer.load_state_dict(saved["optimizer"])
    restored.updates = saved["updates"]
    expected = trainer.update(features, teacher_mean, teacher_std, teacher_gripper)
    actual = restored.update(features, teacher_mean, teacher_std, teacher_gripper)
    assert actual == expected and restored.updates == trainer.updates == 2
    for key, value in student.state_dict().items():
        torch.testing.assert_close(value, restored_student.state_dict()[key], rtol=0, atol=0)
    for key, moment in trainer.optimizer.state_dict()["state"].items():
        for name, value in moment.items():
            torch.testing.assert_close(value, restored.optimizer.state_dict()["state"][key][name],
                                       rtol=0, atol=0)


@pytest.mark.parametrize("covariance", ["fixed", "learned"])
@pytest.mark.parametrize("separate_gripper", [False, True])
def test_hybrid_student_learns_conditional_arms_and_gripper_with_exact_distributions(
    covariance, separate_gripper,
):
    torch.manual_seed(175)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        scales = [0.1] * 6
        student = Student(
            1, 7, "samples", hidden=24, components=1, gripper_mode="categorical",
            covariance_mode=covariance,
            fixed_action_std=scales if covariance == "fixed" else None,
            mean_initialization="zero", initial_action_std=scales,
            separate_gripper_body=separate_gripper,
        )
        trainer = HybridGaussianOPDTrainer(student, 0.01)
        train = torch.linspace(-1, 1, 17).unsqueeze(-1)
        evaluation = (train[:-1] + train[1:]) / 2

        def teacher(x):
            mean = torch.cat((0.2 * x, 0.1 * x.square(), -0.15 * x,
                              torch.zeros(len(x), 3)), dim=-1)
            gripper = torch.cat((-3 * x, 2 - 8 * x.square(), 3 * x), dim=-1).softmax(-1)
            return mean, torch.full_like(mean, 0.1), gripper

        for _ in range(300):
            trainer.update(train, *teacher(train))
        with torch.no_grad():
            distribution = student.distribution(evaluation)
            mean, std = distribution.arm_loc[:, 0], distribution.arm_scale[:, 0]
            logits = distribution.gripper_distribution.logits[:, 0]
            expected_mean, expected_std, expected_gripper = teacher(evaluation)
            matched = hybrid_gaussian_forward_kl(
                mean, std, logits, expected_mean, expected_std, expected_gripper,
            )
            shuffled = hybrid_gaussian_forward_kl(
                mean.flip(0), std.flip(0), logits.flip(0),
                expected_mean, expected_std, expected_gripper,
            )
        assert trainer.updates == 300
        assert matched < 0.03 and shuffled > matched + 1
        torch.testing.assert_close(logits.exp(), expected_gripper, atol=0.04, rtol=0)
        assert torch.equal(logits.argmax(-1), expected_gripper.argmax(-1))
    finally:
        torch.set_num_threads(previous_threads)


def test_separate_gripper_gradients_do_not_change_the_arm_representation():
    torch.manual_seed(177)
    student = Student(2, 7, "samples", hidden=8, components=1, gripper_mode="categorical",
                      separate_gripper_body=True)
    features = torch.randn(5, 2)
    distribution = student.distribution(features)
    arms = (*student.body.parameters(), *student.head.parameters())
    gripper = (*student.gripper_body.parameters(), *student.gripper_head.parameters())
    arm_loss = diagonal_gaussian_forward_kl(
        distribution.arm_loc[:, 0], distribution.arm_scale[:, 0],
        torch.ones(5, 6), torch.full((5, 6), .1),
    )
    grip_loss = categorical_forward_kl(
        distribution.gripper_distribution.logits[:, 0],
        torch.tensor([[1., 0., 0.]]).expand(5, -1),
    )
    arm_loss.backward(retain_graph=True)
    assert sum(p.grad.abs().sum() for p in arms if p.grad is not None) > 0
    assert all(p.grad is None or not p.grad.any() for p in gripper)
    student.zero_grad(set_to_none=True)
    grip_loss.backward()
    assert sum(p.grad.abs().sum() for p in gripper if p.grad is not None) > 0
    assert all(p.grad is None or not p.grad.any() for p in arms)


def test_large_arm_residual_cannot_rescale_independent_gripper_adam_updates():
    torch.manual_seed(178)
    student = Student(2, 7, "samples", hidden=8, components=1, gripper_mode="categorical",
                      separate_gripper_body=True, covariance_mode="fixed",
                      fixed_action_std=[.001] * 6)
    reference = copy.deepcopy(student)
    trainer = HybridGaussianOPDTrainer(student, .001)
    reference_optimizer = torch.optim.Adam(reference.parameters(), lr=.001)
    features = torch.randn(5, 2)
    means, stds = torch.full((5, 6), 1000.), torch.full((5, 6), .001)
    gripper = torch.tensor([[1., 0., 0.]]).expand(5, -1)
    for _ in range(3):
        before = student.distribution(features)
        expected_joint = hybrid_gaussian_forward_kl(
            before.arm_loc[:, 0], before.arm_scale[:, 0],
            before.gripper_distribution.logits[:, 0], means, stds, gripper,
        ).detach().item()
        assert trainer.update(features, means, stds, gripper) == expected_joint
        reference_optimizer.zero_grad(set_to_none=True)
        reference_loss = categorical_forward_kl(
            reference.distribution(features).gripper_distribution.logits[:, 0], gripper,
        )
        reference_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            (*reference.gripper_body.parameters(), *reference.gripper_head.parameters()),
            5, error_if_nonfinite=True,
        )
        reference_optimizer.step()
        # Test the optimizer moments as well as weights: Adam can hide a common
        # gradient multiplier in its first parameter update, but not its moments.
        for name, parameter in student.named_parameters():
            if name.startswith("gripper_"):
                expected = dict(reference.named_parameters())[name]
                torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
                for key, value in trainer.optimizer.state[parameter].items():
                    torch.testing.assert_close(
                        value, reference_optimizer.state[expected][key], rtol=0, atol=0,
                    )
