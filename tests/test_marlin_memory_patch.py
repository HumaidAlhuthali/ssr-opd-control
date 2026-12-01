import ast
import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

SPEC = importlib.util.spec_from_file_location(
    "marlin_patch", Path(__file__).parents[1] / "scripts/patch_vllm_marlin_memory.py"
)
patcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(patcher)


def helper(source):
    namespace = {"torch": torch}
    exec(compile(source, "<scale-helper>", "exec"), namespace)
    return namespace["_nvfp4_compute_scale_factor"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_bounded_reduction_exactly_matches_original(dtype):
    original = helper(patcher.ORIGINAL_FUNCTION)
    bounded = helper(patcher.PATCHED_FUNCTION)
    generator = torch.Generator().manual_seed(17)
    cases = [
        torch.tensor([], dtype=dtype),
        torch.tensor(0.0, dtype=dtype),
        torch.zeros(11, 19, dtype=dtype),
        torch.tensor([-2.0, 0.0, float("nan"), float("inf")], dtype=dtype),
        torch.tensor([-2.0, 0.0, float("nan"), 0.001], dtype=dtype),
        torch.tensor([-2.0, float("-inf"), float("nan")], dtype=dtype),
        torch.tensor([448.0, 224.0, 112.0], dtype=dtype),
    ]
    for exponent in (-20, -10, -5, 0, 5, 9):
        values = (torch.rand(513, 1024, generator=generator) * 2**exponent).to(dtype)
        values[::7] = 0
        cases.extend([values, values.T, values[:1].expand(513, -1)])
    for values in cases:
        saved = values.clone()
        for activation_dtype in (None, torch.half, torch.bfloat16):
            assert bounded(values, activation_dtype) == original(values, activation_dtype)
        torch.testing.assert_close(values, saved, rtol=0, atol=0, equal_nan=True)


def fixture_source():
    return (
        patcher.ORIGINAL_FUNCTION + "\n\ndef prepare_fp4_layer_for_marlin(layer):\n"
        "    qweight = layer.weight\n"
        "    marlin_qweight = qweight.clone()\n"
        "    layer.weight = torch.nn.Parameter(marlin_qweight, requires_grad=False)\n"
        "    layer.weight_scale = layer.weight_scale.clone()\n"
    )


def test_noncontiguous_input_does_not_create_full_size_temporaries():
    values = torch.rand(2049, 1025, dtype=torch.bfloat16).T
    input_storage = values.untyped_storage().data_ptr()
    allocations = []

    class AllocationCheck(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            for item in tree_flatten(output)[0]:
                if isinstance(item, torch.Tensor):
                    storage = item.untyped_storage()
                    if storage.data_ptr() != input_storage:
                        allocations.append(storage.nbytes())
            return output

    with AllocationCheck():
        helper(patcher.PATCHED_FUNCTION)(values, torch.bfloat16)
    assert allocations
    assert max(allocations) <= 262144 * 4


def test_patch_is_idempotent_reversible_and_preserves_original(tmp_path):
    path = tmp_path / "marlin.py"
    original = fixture_source().encode()
    path.write_bytes(original)
    original_hash = patcher.digest(original)
    options = {"expected_original_hash": original_hash}
    first = patcher.patch_file(path, "0.28.0", **options)
    assert first["changed"]
    patched = path.read_bytes()
    assert first["before_sha256"] == original_hash
    assert first["after_sha256"] == patcher.digest(patched)
    assert Path(first["backup"]).read_bytes() == original
    tree = ast.parse(patched)
    prepare = patcher.function(tree, "prepare_fp4_layer_for_marlin")
    assert isinstance(prepare.body[3], ast.Delete)
    assert prepare.body[3].targets[0].id == "qweight"
    second = patcher.patch_file(path, "0.28.0", **options)
    assert not second["changed"] and path.read_bytes() == patched
    restored = patcher.patch_file(path, "0.28.0", restore=True, **options)
    assert restored["changed"] and path.read_bytes() == original
    assert Path(first["backup"]).read_bytes() == original
    assert not patcher.patch_file(path, "0.28.0", restore=True, **options)["changed"]
    assert patcher.patch_file(path, "0.28.0", **options)["changed"]


def test_refuses_wrong_version_source_or_later_modification(tmp_path):
    path = tmp_path / "marlin.py"
    original = fixture_source().encode()
    path.write_bytes(original)
    options = {"expected_original_hash": patcher.digest(original)}
    with pytest.raises(ValueError, match="requires vLLM"):
        patcher.patch_file(path, "0.29.0", **options)
    with pytest.raises(ValueError, match="hash differs"):
        patcher.patch_file(path, "0.28.0")
    assert path.read_bytes() == original
    assert not path.with_name(path.name + ".ssr-opd-original").exists()
    patcher.patch_file(path, "0.28.0", **options)
    modified = path.read_bytes() + b"# independent edit\n"
    path.write_bytes(modified)
    with pytest.raises(ValueError, match="modified outside"):
        patcher.patch_file(path, "0.28.0", **options)
    with pytest.raises(ValueError, match="modified outside"):
        patcher.patch_file(path, "0.28.0", restore=True, **options)
    assert path.read_bytes() == modified


def test_source_guards_reject_changed_math_or_reused_weight():
    with pytest.raises(ValueError, match="scale-factor function differs"):
        patcher.transform_source(fixture_source().replace("448", "449"))
    with pytest.raises(ValueError, match="qweight is used after"):
        patcher.transform_source(fixture_source() + "    return qweight\n")
