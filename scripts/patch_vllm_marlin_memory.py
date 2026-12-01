"""Reversibly reduce vLLM 0.28.0 NVFP4 conversion memory without changing weights.

Run with the isolated vLLM Python while the teacher is stopped. --restore restores
the verified original. Other vLLM versions or locally modified sources are refused.
"""

import argparse
import ast
import copy
import hashlib
import importlib.metadata
import json
import os
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PATCH_ID = "ssr-opd-vllm-0.28.0-marlin-memory-v1"
MODULE = "vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py"
ORIGINAL_SHA256 = "a7c61d4f67b5d23c4236645ffc0f6f1fe6f8ef2577e83229c479b311c1cddd8b"

ORIGINAL_FUNCTION = """def _nvfp4_compute_scale_factor(
    marlin_scales: torch.Tensor,
    a_dtype: torch.dtype | None = None,
) -> float:
    if a_dtype is not None and a_dtype == torch.half:
        return 1.0
    ws_float = marlin_scales.float() * (2**7)
    nonzero_mask = ws_float > 0
    if nonzero_mask.any():
        max_val = ws_float[nonzero_mask].max()
        if max_val < 448 * (2**7):
            sf = (448 * (2**7) / max_val).log2().floor().exp2()
            return sf.item()
    return 1.0
"""

PATCHED_FUNCTION = '''def _nvfp4_compute_scale_factor(
    marlin_scales: torch.Tensor,
    a_dtype: torch.dtype | None = None,
) -> float:
    """Same positive maximum and rescaling as upstream, with bounded temporaries."""
    # SSR OPD memory patch: split views, including non-contiguous inputs.
    if a_dtype is not None and a_dtype == torch.half:
        return 1.0
    if marlin_scales.numel() == 0:
        return 1.0
    max_val = torch.tensor(float("-inf"), device=marlin_scales.device, dtype=torch.float32)
    pending = [marlin_scales]
    while pending:
        block = pending.pop()
        if block.numel() > 262144:
            axis = max(range(block.ndim), key=lambda dim: block.shape[dim])
            pending.extend(block.chunk(2, dim=axis))
            continue
        values = block.float() * (2**7)
        positive_max = torch.where(values > 0, values, float("-inf")).amax()
        max_val = torch.maximum(max_val, positive_max)
        del values, positive_max
    if max_val > 0 and max_val < 448 * (2**7):
        sf = (448 * (2**7) / max_val).log2().floor().exp2()
        return sf.item()
    return 1.0
'''


def digest(data):
    return hashlib.sha256(data).hexdigest()


def function(tree, name):
    matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one function named {name}")
    return matches[0]


def executable_ast(node):
    node = copy.deepcopy(node)
    if node.body and isinstance(node.body[0], ast.Expr):
        value = node.body[0].value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            node.body.pop(0)
    return ast.dump(node, include_attributes=False)


def transform_source(source):
    tree = ast.parse(source)
    helper = function(tree, "_nvfp4_compute_scale_factor")
    original = ast.parse(ORIGINAL_FUNCTION).body[0]
    if executable_ast(helper) != executable_ast(original):
        raise ValueError("Original scale-factor function differs from verified vLLM 0.28.0")
    prepare = function(tree, "prepare_fp4_layer_for_marlin")
    assignment = ast.parse(
        "layer.weight = torch.nn.Parameter(marlin_qweight, requires_grad=False)"
    ).body[0]
    assignments = [node for node in prepare.body if ast.dump(node) == ast.dump(assignment)]
    if len(assignments) != 1:
        raise ValueError("Expected exactly one verified repacked-weight assignment")
    assigned = assignments[0]
    if any(
        isinstance(node, ast.Name) and node.id == "qweight" and node.lineno > assigned.end_lineno
        for node in ast.walk(prepare)
    ):
        raise ValueError("qweight is used after repacking; cannot release it early")
    lines = source.splitlines(keepends=True)
    indentation = lines[assigned.lineno - 1].split("layer.weight", 1)[0]
    edits = [
        (helper.lineno - 1, helper.end_lineno, PATCHED_FUNCTION.splitlines(keepends=True)),
        (
            assigned.end_lineno,
            assigned.end_lineno,
            [indentation + "del qweight  # SSR OPD: packed copy is no longer needed.\n"],
        ),
    ]
    for start, end, replacement in sorted(edits, reverse=True):
        lines[start:end] = replacement
    result = "".join(lines)
    patched = function(ast.parse(result), "_nvfp4_compute_scale_factor")
    if executable_ast(patched) != executable_ast(ast.parse(PATCHED_FUNCTION).body[0]):
        raise ValueError("Patched function verification failed")
    return result


def atomic_write(path, data, mode=0o644):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def patch_file(
    path,
    version,
    *,
    restore=False,
    manifest_path=None,
    expected_original_hash=ORIGINAL_SHA256,
):
    if version != "0.28.0":
        raise ValueError(f"This patch requires vLLM 0.28.0; found {version}")
    path = Path(path).resolve()
    backup = path.with_name(path.name + ".ssr-opd-original")
    current = path.read_bytes()
    original = backup.read_bytes() if backup.exists() else current
    if digest(original) != expected_original_hash:
        raise ValueError("Original module hash differs from the verified source; nothing changed")
    patched = transform_source(original.decode()).encode()
    if current not in (original, patched):
        raise ValueError("Module was modified outside this patch; nothing changed")
    if restore and not backup.exists():
        raise ValueError("Cannot restore without the original backup")
    mode = stat.S_IMODE(path.stat().st_mode)
    if not backup.exists():
        # Exclusive creation preserves the first original and refuses races.
        with backup.open("xb") as stream:
            stream.write(original)
            stream.flush()
            os.fsync(stream.fileno())
        backup.chmod(mode)
    destination = original if restore else patched
    changed = current != destination
    if changed:
        atomic_write(path, destination, mode)
    manifest = dict(
        patch_id=PATCH_ID,
        vllm_version=version,
        target=str(path),
        backup=str(backup),
        before_sha256=digest(original),
        after_sha256=digest(patched),
        current_sha256=digest(destination),
        status="restored" if restore else "patched",
        changed=changed,
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    manifest_path = Path(manifest_path or path.with_name(path.name + ".ssr-opd-patch.json"))
    atomic_write(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode())
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--manifest", help="Optional manifest destination")
    args = parser.parse_args()
    distribution = importlib.metadata.distribution("vllm")
    result = patch_file(
        distribution.locate_file(MODULE),
        distribution.version,
        restore=args.restore,
        manifest_path=args.manifest,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
