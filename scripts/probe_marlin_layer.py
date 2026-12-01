"""Bounded numerical audit of one checkpoint layer; never starts a model server.

The default computes only CPU references. --gpu additionally calls the installed
Marlin conversion/kernel on the full layer, after an idle/free-memory guard.
"""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import time
from pathlib import Path

import torch

LAYER = "model.language_model.layers.0.mlp.down_proj"
SUFFIXES = ("weight", "weight_scale", "weight_scale_2", "input_scale")
MIB = 1024**2


def tensor_hash(tensor):
    return hashlib.sha256(
        tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def unpack_codes(packed):
    """Checkpoint byte i holds input 2i in its low nibble, 2i+1 high."""
    codes = torch.empty((packed.shape[0], packed.shape[1] * 2), dtype=torch.long)
    codes[:, 0::2] = packed & 15
    codes[:, 1::2] = packed >> 4
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
    return levels[codes & 7] * torch.where(codes < 8, 1.0, -1.0)


def references(tensors, inputs):
    packed, scales = tensors["weight"], tensors["weight_scale"].double()
    global_scale = tensors["weight_scale_2"].double()
    exact, rounded_weight = [], []
    for start in range(0, packed.shape[0], 64):
        stop = min(start + 64, packed.shape[0])
        weight = unpack_codes(packed[start:stop])
        weight *= scales[start:stop].repeat_interleave(16, dim=1)
        weight *= global_scale
        exact.append(inputs.double() @ weight.T)
        rounded_weight.append(inputs.double() @ weight.bfloat16().double().T)
    return torch.cat(exact, dim=1), torch.cat(rounded_weight, dim=1)


def gpu_status():
    value = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    free, total, utilization = map(int, value.split(","))
    return dict(free_mib=free, total_mib=total, utilization_percent=utilization)


def errors(actual, reference):
    actual, reference = actual.double(), reference.double()
    difference = actual - reference
    rms = reference.square().mean().sqrt()
    return dict(
        finite=bool(torch.isfinite(actual).all()),
        max_abs=difference.abs().max().item(),
        relative_l2=(difference.norm() / reference.norm().clamp_min(1e-30)).item(),
        max_abs_over_reference_rms=(difference.abs().max() / rms.clamp_min(1e-30)).item(),
        reference_rms=rms.item(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--exclusive-compute-window", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite an earlier numerical report")
    # Checkpoint I/O is optional; importing the CPU numerical helpers needs only torch.
    from safetensors import safe_open

    torch.set_num_threads(2)
    start = time.monotonic()
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    names = {suffix: f"{LAYER}.{suffix}" for suffix in SUFFIXES}
    tensors = {}
    for suffix, name in names.items():
        with safe_open(
            args.checkpoint / index["weight_map"][name], framework="pt", device="cpu"
        ) as f:
            tensors[suffix] = f.get_tensor(name)
    assert tensors["weight"].shape == (5120, 8704)
    assert tensors["weight_scale"].shape == (5120, 1088)
    assert tensors["weight_scale"].dtype == torch.float8_e4m3fn
    assert all(torch.isfinite(t.float()).all() for t in tensors.values())
    assert (tensors["weight_scale"].float() >= 0).all()
    generator = torch.Generator().manual_seed(20261130)
    inputs = torch.zeros(4, 17408, dtype=torch.bfloat16)
    inputs[:2] = torch.randn(2, 17408, generator=generator).bfloat16()
    inputs[0] *= 0.1
    inputs[2, 0] = 1
    inputs[3, 1] = 1
    reference, rounded_weight_reference = references(tensors, inputs)
    report = dict(
        kind="one-checkpoint-nvfp4-layer-numerical-audit-v1",
        checkpoint=str(args.checkpoint.resolve()),
        layer=LAYER,
        tensors={
            s: dict(
                name=names[s],
                shard=index["weight_map"][names[s]],
                shape=list(t.shape),
                dtype=str(t.dtype),
                sha256=tensor_hash(t),
            )
            for s, t in tensors.items()
        },
        input_sha256=tensor_hash(inputs),
        seed=20261130,
        batch_size=4,
        input_description="BF16 random rows at std0.1 and1, then basis vectors e0,e1",
        formula="W[n,k]=E2M1(code[n,k])*E4M3(weight_scale[n,k//16])*FP32(weight_scale_2); Y=X@W.T",
        reference_accumulation="CPU float64, complete layer in64-output-row chunks",
        expected_rounding=(
            "Marlin uses BF16 inputs/output with FP32 reduction; exact equality to float64 "
            "is not expected. BF16 round-to-nearest has unit roundoff2^-8. Near-zero "
            "elementwise relative errors are not diagnostic."
        ),
        input_scale=float(tensors["input_scale"]),
        input_scale_contract=(
            "Saved for provenance; Marlin W4A16 does not quantize input with this "
            "W4A4 calibration scale."
        ),
        global_weight_scale=float(tensors["weight_scale_2"]),
        scale_range=[
            float(tensors["weight_scale"].float().min()),
            float(tensors["weight_scale"].float().max()),
        ],
        reference_sha256=tensor_hash(reference),
        reference_shape=list(reference.shape),
        bf16_output_rounding_baseline=errors(reference.bfloat16(), reference),
        bf16_weight_rounding_baseline=errors(rounded_weight_reference.bfloat16(), reference),
        gpu_requested=args.gpu,
        gpu_executed=False,
        versions={
            name: importlib.metadata.version(name) for name in ("torch", "vllm", "safetensors")
        },
    )
    if args.gpu:
        before = gpu_status()
        report["gpu_precheck"] = before
        allowed = before["free_mib"] >= 768 and before["utilization_percent"] <= 5
        report["gpu_guard"] = "v1:>=768MiB free and <=5percent GPU utilization"
        if args.exclusive_compute_window:
            compute_apps = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--id=0",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip()
            report["gpu_compute_apps_before"] = compute_apps
            report["gpu_guard"] = (
                "v2: explicitly coordinated server-free window; >=2048MiB free and "
                "no compute-app PIDs. Desktop graphics utilization is recorded but permitted."
            )
            allowed = before["free_mib"] >= 2048 and not compute_apps
        if not allowed:
            report["gpu_skip_reason"] = (
                "Precheck failed the recorded GPU guard; no CUDA initialized"
            )
        else:
            torch.cuda.set_per_process_memory_fraction(256 * MIB / (before["total_mib"] * MIB))
            torch.cuda.reset_peak_memory_stats()
            from vllm.model_executor.layers.quantization.utils import marlin_utils_fp4 as marlin

            report["marlin_source_sha256"] = hashlib.sha256(
                Path(marlin.__file__).read_bytes()
            ).hexdigest()
            layer = torch.nn.Module()
            layer.params_dtype = torch.bfloat16
            layer.output_size_per_partition, layer.input_size_per_partition = 5120, 17408
            layer.weight = torch.nn.Parameter(tensors["weight"].cuda(), requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(
                tensors["weight_scale"].cuda(), requires_grad=False
            )
            layer.weight_global_scale = torch.nn.Parameter(
                tensors["weight_scale_2"].cuda(), requires_grad=False
            )
            with torch.inference_mode():
                marlin.prepare_fp4_layer_for_marlin(layer)
                output = marlin.apply_fp4_marlin_linear(
                    input=inputs.cuda(),
                    weight=layer.weight,
                    weight_scale=layer.weight_scale,
                    weight_global_scale=layer.weight_global_scale,
                    workspace=layer.workspace,
                    size_n=5120,
                    size_k=17408,
                ).cpu()
                torch.cuda.synchronize()
            report.update(
                gpu_executed=True,
                max_allocated_bytes=torch.cuda.max_memory_allocated(),
                max_reserved_bytes=torch.cuda.max_memory_reserved(),
                output_sha256=tensor_hash(output),
                error_vs_exact=errors(output, reference),
                error_vs_bf16_weight_reference=errors(output, rounded_weight_reference),
                error_per_input=[errors(output[i], reference[i]) for i in range(4)],
                kernel_global_scale=float(layer.weight_global_scale.cpu()),
                gpu_status_after=gpu_status(),
            )
    report["elapsed_seconds"] = time.monotonic() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
