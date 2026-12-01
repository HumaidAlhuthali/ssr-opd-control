import numpy as np
import pytest
import torch
from torch.distributions import Independent, Normal

from ssr_opd.losses import categorical_forward_kl, sampled_forward_cross_entropy
from ssr_opd.policy import Student
from ssr_opd.replay import Example
from ssr_opd.trainer import DistillationTrainer
from ssr_opd.types import TeacherTarget


def test_forward_kl_matches_reference_and_detaches_teacher():
    p = torch.tensor([[0.2, 0.8, 0.0]], requires_grad=True)
    logits = torch.tensor([[0.1, -0.5, 0.3]], requires_grad=True)
    loss = categorical_forward_kl(logits, p)
    expected = torch.distributions.kl_divergence(
        torch.distributions.Categorical(probs=p), torch.distributions.Categorical(logits=logits)
    ).mean()
    assert torch.allclose(loss, expected)
    loss.backward()
    assert p.grad is None
    assert torch.isfinite(logits.grad).all()
    assert torch.allclose(logits.grad, logits.detach().softmax(-1) - p.detach())


def test_matching_multimodal_distribution_has_zero_kl():
    p = torch.tensor([[0.2, 0.3, 0.5]])
    assert abs(float(categorical_forward_kl(p.log(), p))) < 1e-6


def test_exact_zero_modes_have_finite_kl_and_correct_student_gradient():
    p = torch.tensor([[0.3, 0.7, 0.0], [1.0, 0.0, 0.0]], requires_grad=True)
    logits = torch.tensor(
        [[-0.2, 0.4, -float("inf")], [0.0, -float("inf"), -float("inf")]],
        requires_grad=True,
    )
    loss = categorical_forward_kl(logits, p)
    expected = (p[0, :2] * (p[0, :2].log() - logits[0, :2].log_softmax(-1))).sum() / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(logits.grad, (logits.detach().softmax(-1) - p.detach()) / 2)
    assert p.grad is None
    # A positive teacher probability outside student support really has infinite
    # KL; do not hide it by clamping either distribution to an arbitrary epsilon.
    assert torch.isposinf(categorical_forward_kl(
        torch.tensor([[0.0, -float("inf")]]), torch.tensor([[0.5, 0.5]])
    ))


@pytest.mark.parametrize("logits", [
    [[float("nan"), 0.0]], [[float("inf"), 0.0]],
    [[-float("inf"), -float("inf")]],
])
def test_invalid_student_categorical_distributions_are_rejected(logits):
    with pytest.raises(ValueError, match="student logits"):
        categorical_forward_kl(torch.tensor(logits), torch.tensor([[0.5, 0.5]]))


@pytest.mark.parametrize("shape", [(1, 3, 2), (2, 3, 1), (0, 3, 2)])
def test_sampled_objective_rejects_silent_batch_or_action_broadcasting(shape):
    student = Independent(Normal(torch.zeros(2, 2), torch.ones(2, 2)), 1)
    with pytest.raises(ValueError):
        sampled_forward_cross_entropy(student, torch.zeros(shape))


def test_sampled_objective_requires_joint_event_density_and_pairs_each_state():
    locations = torch.tensor([[0.5, -0.3], [-0.8, 1.2]], requires_grad=True)
    scales = torch.tensor([[0.2, 0.8], [1.1, 0.4]])
    coordinates = Normal(locations, scales)
    targets = torch.tensor([
        [[0.1, 0.2], [0.7, -0.8], [1.0, -0.4]],
        [[-0.2, 0.4], [-0.9, 0.8], [-0.7, 1.4]],
    ], requires_grad=True)
    with pytest.raises(ValueError, match="batch/event"):
        sampled_forward_cross_entropy(coordinates, targets)
    loss = sampled_forward_cross_entropy(Independent(coordinates, 1), targets)
    reference = torch.stack([
        -Normal(locations[i], scales[i]).log_prob(targets[i].detach()).sum(-1).mean()
        for i in range(2)
    ]).mean()
    torch.testing.assert_close(loss, reference)
    actual_gradient, = torch.autograd.grad(loss, locations, retain_graph=True)
    expected_gradient, = torch.autograd.grad(reference, locations)
    torch.testing.assert_close(actual_gradient, expected_gradient)
    assert targets.grad is None


def test_empty_update_does_not_change_parameters_or_counts():
    student = Student(2, 3)
    trainer = DistillationTrainer(student, 0.001)
    before = {key: value.clone() for key, value in student.state_dict().items()}
    with pytest.raises(ValueError, match="nonempty"):
        trainer.update([])
    assert trainer.updates == 0
    assert not trainer.optimizer.state
    for key, value in student.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_sampled_objective_keeps_variance_instead_of_regressing_mean():
    loc = torch.zeros((1, 1), requires_grad=True)
    log_scale = torch.zeros((1, 1), requires_grad=True)
    dist = Independent(Normal(loc, log_scale.exp()), 1)
    samples = torch.tensor([[[-2.0], [2.0]]], requires_grad=True)
    loss = sampled_forward_cross_entropy(dist, samples)
    loss.backward()
    assert samples.grad is None
    assert log_scale.grad.item() < 0  # Gradient descent expands to cover both modes.
    assert abs(loc.grad.item()) < 1e-6


@pytest.mark.parametrize("p", [[-0.1, 1.1], [0.1, 0.2], [float("nan"), 1]])
def test_rejects_bad_distributions(p):
    with pytest.raises(ValueError):
        TeacherTarget("categorical", np.array(p))


def test_sample_targets_need_multiple_actions():
    with pytest.raises(ValueError):
        TeacherTarget("samples", np.zeros((1, 3)))


def test_mixture_learns_two_separated_modes():
    torch.set_num_threads(1)
    torch.manual_seed(4)
    student = Student(1, 1, "samples", hidden=16, components=2)
    trainer = DistillationTrainer(student, 0.01)
    rng = np.random.default_rng(4)
    values = np.concatenate((rng.normal(-2, 0.1, (32, 1)), rng.normal(2, 0.1, (32, 1))))
    example = Example(
        "a", np.zeros(1, np.float32), TeacherTarget("samples", values), 0, "student", 1
    )
    for _ in range(300):
        trainer.update([example])
    with torch.no_grad():
        samples = student.distribution(torch.zeros(1, 1)).sample((5000,)).numpy().reshape(-1)
    assert np.mean(samples < -1) > 0.3
    assert np.mean(samples > 1) > 0.3
    assert np.mean(np.abs(samples) < 0.5) < 0.1
