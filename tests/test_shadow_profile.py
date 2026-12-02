import copy
import importlib.util
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"))
spec = importlib.util.spec_from_file_location(
    "profile_shadow_student", Path(__file__).parents[1]/"scripts/profile_shadow_student.py")
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)
from simple_opd_train import (  # noqa: E402
    StableMacroHead,
    load_portable_checkpoint,
    save_portable_checkpoint,
)


def test_shadow_update_leaves_active_immutable_and_publishes_complete_checkpoint(tmp_path):
    active = StableMacroHead(5, "mse", hidden=8)
    active.input_normalizer.configure_fixed(torch.zeros(5), torch.ones(5), feature_schema="test")
    active.eval()
    original = {k:v.clone() for k,v in active.state_dict().items()}
    initial = tmp_path/"initial.pt"
    save_portable_checkpoint(initial, active, {}, label_count=3, round_name="test", objective="mse")
    _, payload = load_portable_checkpoint(initial)
    shadow = copy.deepcopy(active).train()
    optimizer = torch.optim.AdamW(shadow.parameters(), lr=.01)
    batch = (torch.randn(3, 5), torch.ones(3, 2, 7)*.3,
             torch.ones(3, 2, dtype=torch.bool))
    profile.update_step(shadow, optimizer, batch)
    final = tmp_path/"shadow.pt"
    profile.atomic_shadow_save(final, payload, shadow, 1)
    restored, saved = load_portable_checkpoint(final)
    assert saved["shadow_profile_only"] and saved["shadow_version"] == 1
    assert not final.with_suffix(".pending").exists()
    for k,v in original.items():
        torch.testing.assert_close(active.state_dict()[k], v, atol=0, rtol=0)
        torch.testing.assert_close(restored.state_dict()[k], shadow.state_dict()[k])
    assert not torch.equal(active.means.weight, restored.means.weight)
