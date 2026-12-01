"""Optimizer restoration must not move any frozen parent state."""
import copy
import importlib.util
from pathlib import Path

import pytest
import torch

from ssr_opd.vlm_comparison import ConditionalMacroHead, equal_state_objective

spec = importlib.util.spec_from_file_location(
    "stable_update", Path(__file__).parents[1]/"scripts/vlm_stable_update.py")
stable = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stable)


@pytest.mark.parametrize("objective", ["mse", "forward_kl"])
def test_restored_adam_updates_only_allowed_outputs(objective):
    torch.manual_seed(4)
    head = ConditionalMacroHead(6, objective, hidden=4)
    x = torch.randn(3, 6)
    head.input_normalizer.fit(x)
    y = torch.randn(3, 2, 7)*.1
    y[:, :, 3:6] = 0
    valid = torch.ones(3, 2, dtype=torch.bool)
    opt = torch.optim.Adam(head.parameters(), lr=.0003)
    equal_state_objective(head, x, y, valid).backward()
    opt.step()
    parent = copy.deepcopy(head.state_dict())
    inherited = copy.deepcopy(opt.state_dict())
    trainable = stable.freeze_trunks(head)
    restored = torch.optim.Adam(head.parameters(), lr=.0001)
    restored.load_state_dict(inherited)
    for group in restored.param_groups:
        group["lr"] = .0001
    restored.zero_grad(set_to_none=True)
    equal_state_objective(head, x, y, valid).backward()
    restored.step()
    stable.verify_frozen(head, parent, trainable)
    assert any(not torch.equal(head.state_dict()[n], parent[n]) for n in trainable)
    assert not any(n.startswith(("arm_body", "grip_body", "log_scales")) for n in trainable)
    with torch.no_grad():
        head.arm_body[0].bias.add_(1)
    with pytest.raises(ValueError, match="Frozen parent tensor changed"):
        stable.verify_frozen(head, parent, trainable)
