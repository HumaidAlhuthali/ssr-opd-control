import math

import pytest
import torch

from ssr_opd.vlm_comparison import ConditionalMacroHead, equal_state_objective


def head(kind, components=4):
    torch.manual_seed(7)
    model = ConditionalMacroHead(5, kind, hidden=8, components=components)
    model.input_normalizer.configure_fixed(torch.zeros(5), torch.ones(5), feature_schema="test")
    return model


def test_fixed_gaussian_equals_weighted_mse_and_gripper_ce():
    mse, kl = head("mse"), head("forward_kl", components=1)
    kl.load_state_dict(mse.state_dict(), strict=True)
    x = torch.randn(3, 5)
    y = torch.randn(3, 2, 7)
    expected = mse.sample_losses(x, y)
    actual = kl.sample_losses(x, y)
    constant = mse.arm_std.log().sum() + 3 * math.log(2 * math.pi)
    torch.testing.assert_close(actual, expected + constant)


@pytest.mark.parametrize("kind", ["mse", "forward_kl"])
def test_sample_and_state_weighting(kind):
    m = head(kind)
    x = torch.randn(2, 5)
    y = torch.zeros(2, 2, 7)
    y[1, :, 0] = torch.tensor([.2, .8])
    mask = torch.tensor([[True, False], [True, True]])
    losses = m.sample_losses(x, y)
    expected = (losses[0, 0] + losses[1].mean()) / 2
    torch.testing.assert_close(equal_state_objective(m, x, y, mask), expected)
    # Padding never becomes an extra supervised zero-action label.
    y[0, 1] = 100
    torch.testing.assert_close(equal_state_objective(m, x, y, mask), expected)


def test_gripper_width_uses_sign_not_magnitude():
    m = head("forward_kl")
    x = torch.randn(1, 5)
    y = torch.zeros(1, 2, 7)
    y[0, :, -1] = torch.tensor([.001, 100.])
    losses = m.sample_losses(x, y)
    torch.testing.assert_close(losses[:, 0], losses[:, 1])


def test_gripper_selects_its_own_conditional_arm():
    m = head("mse")
    with torch.no_grad():
        m.grip.weight.zero_()
        m.grip.bias.copy_(torch.tensor([-10., -10., 10.]))
        m.means.bias.reshape(3, 1, 6)[2, 0, 0] = .7
    action = m.deterministic_action_tensor(torch.zeros(1, 5))
    torch.testing.assert_close(action, torch.tensor([[.7, 0, 0, 0, 0, 0, 1.]]))


@pytest.mark.parametrize("kind", ["mse", "forward_kl"])
def test_gradients_can_fit_real_supervision_without_backpropagating_through_inputs(kind):
    m = head(kind)
    x = torch.randn(4, 5)
    y = torch.zeros(4, 2, 7)
    y[..., 0] = .3
    y[..., 6] = 1
    mask = torch.ones(4, 2, dtype=torch.bool)
    opt = torch.optim.Adam(m.parameters(), lr=.01)
    before = equal_state_objective(m, x, y, mask).item()
    for _ in range(30):
        opt.zero_grad()
        equal_state_objective(m, x, y, mask).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5., error_if_nonfinite=True)
        opt.step()
    assert equal_state_objective(m, x, y, mask).item() < before
    assert x.grad is None


def test_missing_actual_labels_rejected():
    with pytest.raises(ValueError, match="Every state"):
        equal_state_objective(head("mse"), torch.zeros(1, 5), torch.zeros(1, 2, 7),
                              torch.zeros(1, 2, dtype=torch.bool))
