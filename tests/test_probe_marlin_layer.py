import importlib.util
import sys
from pathlib import Path

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "probe_marlin_layer", Path(__file__).parents[1] / "scripts/probe_marlin_layer.py"
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_fp4_bit_order_sign_and_representable_levels():
    # Independent E2M1 table: low nibble is the first input feature.
    packed = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8)
    expected = torch.tensor(
        [[0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]], dtype=torch.float64
    )
    torch.testing.assert_close(probe.unpack_codes(packed), expected, rtol=0, atol=0)


def test_reference_applies_group_and_global_scales_without_input_quantization():
    # All packed weights encode +1; sixteen entries per scale block.
    tensors = dict(
        weight=torch.full((1, 16), 0x22, dtype=torch.uint8),
        weight_scale=torch.tensor([[2.0, 4.0]], dtype=torch.float8_e4m3fn),
        weight_scale_2=torch.tensor(0.5),
        input_scale=torch.tensor(999.0),
    )
    inputs = torch.stack([torch.ones(32), torch.arange(32)]).bfloat16()
    exact, rounded = probe.references(tensors, inputs)
    expected = torch.tensor([[48.0], [872.0]], dtype=torch.float64)
    torch.testing.assert_close(exact, expected, rtol=0, atol=0)
    torch.testing.assert_close(rounded, expected, rtol=0, atol=0)


def test_scalar_hash_retains_raw_scale_bits():
    assert probe.tensor_hash(torch.tensor(0.5)) != probe.tensor_hash(torch.tensor(1.0))


def test_cpu_helpers_load_when_optional_checkpoint_dependency_is_absent(monkeypatch, tmp_path):
    # Force the dev-only CI environment even if the local environment has VLM extras.
    monkeypatch.setitem(sys.modules, "safetensors", None)
    spec = importlib.util.spec_from_file_location("probe_without_safetensors", SPEC.origin)
    without_optional = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(without_optional)
    codes = without_optional.unpack_codes(torch.tensor([[0x32]], dtype=torch.uint8))
    torch.testing.assert_close(codes, torch.tensor([[1.0, 1.5]], dtype=torch.float64))
    monkeypatch.setattr(sys, "argv", ["probe", "--checkpoint", str(tmp_path),
                                     "--output", str(tmp_path / "unused-report.json")])
    with pytest.raises(ModuleNotFoundError, match="safetensors"):
        without_optional.main()
    assert not (tmp_path / "unused-report.json").exists()
