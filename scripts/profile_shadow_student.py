#!/usr/bin/env python3
"""Measure local frozen-VLM inference and shadow-head updates with replayed delays.

No teacher server, robot commands, cloud calls or policy qualification. Real archived
observations drive inference. Wall-clock teacher delays are replayed at 1x speed.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from simple_opd_train import load_portable_checkpoint
from simple_vlm_experiment import encoder_for, save

from ssr_opd.types import Observation


def quantiles(values):
    return dict(count=len(values), p50_ms=float(np.percentile(values, 50)),
                p95_ms=float(np.percentile(values, 95)), p99_ms=float(np.percentile(values, 99)))


def prepare_batch(data, generator, batch_size=16):
    indices = torch.randint(len(data["features"]), (batch_size,), generator=generator)
    return tuple(data[k][indices].clone() for k in ("features", "targets", "valid"))


def update_step(head, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    loss = head.state_losses(*batch).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite shadow objective")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


def atomic_shadow_save(path, original_payload, shadow, version):
    payload = dict(original_payload, model={k:v.detach().cpu().clone()
                                          for k,v in shadow.state_dict().items()},
                   shadow_profile_only=True, shadow_version=version)
    temporary = path.with_suffix(".pending")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)  # Same filesystem: readers see one complete version.


def profile_model(plan, output, delays):
    encoder = encoder_for(plan)
    if encoder.device.type != "cuda":
        raise ValueError("Both model profiles require CUDA")
    active, payload = load_portable_checkpoint(Path(plan["checkpoint"]))
    if payload["encoder_manifest"] != encoder.manifest:
        raise ValueError("Profile encoder differs from checkpoint")
    data = torch.load(plan["features"], weights_only=True, map_location="cpu")
    indices = payload["training_indices"]
    data = {k:data[k][indices].clone() for k in ("features", "targets", "valid")}
    if payload["objective"] == "mse":
        data["valid"][:, 1:] = False
    observations = [Observation(np.empty(0, dtype=np.float32),
                                json.loads(Path(f).read_text())) for f in plan["observations"]]
    generator = torch.Generator().manual_seed(23)
    inference_ms, preparation_ms, gradient = [], [], {}
    torch.cuda.reset_peak_memory_stats()
    for i in range(105):
        start = time.perf_counter()
        features = torch.from_numpy(encoder.encode(observations[i % len(observations)]))
        with torch.no_grad():
            active.deterministic_action_tensor(features[None])
        torch.cuda.synchronize()
        if i >= 5:
            inference_ms.append((time.perf_counter()-start)*1000)
        start = time.perf_counter()
        prepare_batch(data, generator)
        preparation_ms.append((time.perf_counter()-start)*1000)
    baseline_peak = torch.cuda.max_memory_allocated()
    for device in ("cpu", "cuda"):
        head = copy.deepcopy(active).to(device).train()
        optimizer = torch.optim.AdamW([v for v in head.parameters() if v.requires_grad],
                                      lr=3e-4, weight_decay=.01)
        batch = tuple(t.to(device) for t in prepare_batch(data, generator))
        durations = []
        for i in range(105):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            update_step(head, optimizer, batch)
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= 5:
                durations.append((time.perf_counter()-start)*1000)
        gradient[device] = quantiles(durations)
        del head, optimizer, batch

    shadow = copy.deepcopy(active).to("cuda").train()
    optimizer = torch.optim.AdamW([v for v in shadow.parameters() if v.requires_grad],
                                  lr=3e-4, weight_decay=.01)
    checkpoint = output/"shadow-current.pt"
    version, pending, event_index = 0, None, 0
    start = time.perf_counter()
    arrival = start+delays[0]
    concurrent_ms, trace, swaps = [], [], []

    def shadow_update(batch, new_version):
        begin = time.perf_counter()
        batch = tuple(t.to("cuda") for t in batch)
        for _ in range(50):
            update_step(shadow, optimizer, batch)
        torch.cuda.synchronize()
        atomic_shadow_save(checkpoint, payload, shadow, new_version)
        return dict(version=new_version, updates=50,
                    train_and_publish_ms=(time.perf_counter()-begin)*1000)

    with ThreadPoolExecutor(max_workers=1) as pool:
        turn = 0
        while event_index < len(delays) or pending is not None:
            boundary = time.perf_counter()
            if pending is not None and pending.done():
                publication = pending.result()
                swap_start = time.perf_counter()
                replacement, saved = load_portable_checkpoint(checkpoint)
                if saved["shadow_version"] != version+1:
                    raise ValueError("Unexpected shadow checkpoint version")
                active = replacement  # Immutable reference replacement only at this boundary.
                version += 1
                swaps.append(dict(macro_boundary=turn,
                    swap_ms=(time.perf_counter()-swap_start)*1000, **publication))
                pending = None
            if event_index < len(delays) and boundary >= arrival and pending is None:
                prep = time.perf_counter()
                batch = prepare_batch(data, generator)
                preparation_ms.append((time.perf_counter()-prep)*1000)
                pending = pool.submit(shadow_update, batch, version+1)
                event_index += 1
                if event_index < len(delays):
                    arrival += delays[event_index]
            inference_start = time.perf_counter()
            features = torch.from_numpy(encoder.encode(observations[turn % len(observations)]))
            with torch.no_grad():
                action = active.deterministic_action_tensor(features[None])
            torch.cuda.synchronize()
            if not torch.isfinite(action).all():
                raise FloatingPointError("Nonfinite active action")
            elapsed = (time.perf_counter()-inference_start)*1000
            concurrent_ms.append(elapsed)
            trace.append(dict(macro_boundary=turn, elapsed_seconds=time.perf_counter()-start,
                active_version=version, inference_ms=elapsed,
                shadow_pending=pending is not None, replayed_teacher_returns=event_index))
            turn += 1
            # 10 Hz replay boundaries; physics/control execution is explicitly not benchmarked.
            time.sleep(max(0., .1-(time.perf_counter()-boundary)))
    return dict(model=plan["model"], encoder_parameters=encoder.manifest["parameters"],
        head_parameters=sum(p.numel() for p in active.parameters()),
        inference_device="cuda", action_head_device="cpu", shadow_training_device="cuda",
        baseline_inference=quantiles(inference_ms), concurrent_inference=quantiles(concurrent_ms),
        single_gradient_step=gradient, replay_batch_preparation=quantiles(preparation_ms),
        atomic_checkpoint_swap=quantiles([s["swap_ms"] for s in swaps]), swaps=swaps,
        baseline_peak_allocated_bytes=baseline_peak,
        combined_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        teacher_delay_seconds=delays, replay_scale=1.,
        concurrent_wall_seconds=time.perf_counter()-start, trace=trace,
        teacher_queries=0, limitation=(
            "Archived-camera replay at macro boundaries, no live physics; head-only training, "
            "frozen VLM; PyTorch memory excludes renderer/driver allocations"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    occupied = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    if occupied:
        raise RuntimeError("Stop the PEAR server and other GPU jobs before profiling")
    torch.set_num_threads(4)
    plan = json.loads(Path(args.plan).read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    save(output/"plan.json", plan)
    teacher = json.loads(Path(plan["teacher_latency_trace"]).read_text())
    delays = [s["teacher_latency_ms"]/1000 for s in teacher["steps"] if s["owner"] == "teacher"]
    if not delays or any(not 0 < t < 600 for t in delays):
        raise ValueError("Expected measured remote-teacher delays")
    save(output/"profile.json", profile_model(plan, output, delays))
