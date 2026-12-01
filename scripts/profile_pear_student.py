"""Bounded CPU costs from frozen PEAR student artifacts, without robot/teacher calls.

Encoder timings replay recorded observations. Optimizer timings use one disposable
in-memory clone; no training checkpoint is saved or actor parameter updated.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timing_stats(seconds):
    if not seconds or any(not math.isfinite(x) or x < 0 for x in seconds):
        raise ValueError("Timing samples must be finite and nonnegative")
    values = np.asarray(seconds, dtype=np.float64) * 1000
    return dict(
        n=len(values),
        unit="ms",
        mean=float(values.mean()),
        min=float(values.min()),
        max=float(values.max()),
        **{f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)},
        percentile_method="linear interpolation",
        small_sample=len(values) < 100,
        caveat="Empirical timing sample, not a tail-latency guarantee",
    )


def measured(call):
    started = time.perf_counter_ns()
    result = call()
    return result, (time.perf_counter_ns() - started) / 1e9


def unchanged(model, before):
    return all(torch.equal(before[name], value) for name, value in model.state_dict().items())


def private_update_profile(model, loss_function, learning_rate, updates=30, warmups=3):
    if type(updates) is not int or not 1 <= updates <= 30 or warmups != 3:
        raise ValueError("Use three warmups and at most thirty measured disposable updates")
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    clone = copy.deepcopy(model).cpu().train()
    optimizer = torch.optim.Adam(clone.parameters(), lr=learning_rate)

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(clone)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite disposable-clone loss")
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(clone.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        return dict(loss=float(loss.detach()), gradient_norm=float(gradient))

    warm, timed, diagnostics = [], [], []
    for index in range(warmups + updates):
        result, elapsed = measured(step)
        (warm if index < warmups else timed).append(elapsed)
        diagnostics.append(result)
    if not unchanged(model, before):
        raise RuntimeError("Profiling changed the actor model")
    return dict(
        warmup_seconds=warm,
        timed_seconds=timed,
        stats=timing_stats(timed),
        optimizer="fresh Adam on disposable deepcopy",
        total_clone_steps=warmups + updates,
        actor_updates=0,
        actor_unchanged=True,
        clone_changed=not unchanged(clone, before),
        diagnostics=diagnostics,
        includes="zero_grad, exact state_mean_nll including replay stacking, backward, "
        "gradient clipping at5, Adam.step",
    )


def peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def cpu_details():
    details = dict(
        platform=platform.platform(),
        machine=platform.machine(),
        logical_cpus=os.cpu_count(),
        torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    )
    if sys.platform == "linux":
        rows = Path("/proc/cpuinfo").read_text().splitlines()
        details["model"] = next(
            (row.split(":", 1)[1].strip() for row in rows if row.startswith("model name")), None
        )
        details["current_rss_bytes"] = next(
            (
                int(row.split()[1]) * 1024
                for row in Path("/proc/self/status").read_text().splitlines()
                if row.startswith("VmRSS:")
            ),
            None,
        )
    return details


def response_timings(run_dir, count):
    rows = []
    for index in range(count):
        directory = run_dir / f"label-{index:03d}"
        path = directory / "response-metadata.json"
        metadata = json.loads(path.read_text())
        response = json.loads((directory / "response.txt").read_text())
        if (
            metadata["status_code"] != 200
            or len(response["choices"]) != 2
            or any(choice["finish_reason"] != "stop" for choice in response["choices"])
        ):
            raise ValueError("Expected two completed PEAR samples for every profiled label")
        rows.append(
            dict(
                label=index,
                seconds=metadata["elapsed_seconds"],
                response_metadata_sha256=sha(path),
                samples=2,
            )
        )
    return dict(
        rows=rows,
        stats=timing_stats([row["seconds"] for row in rows]),
        scope="Observed HTTP POST round trip for K2; excludes robot actions/encoding; "
        "includes server queue/generation/transfer; failures reported separately",
    )


def profile(args):
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    code, run = args.code_root.resolve(), args.run.resolve()
    sys.path.insert(0, str(code / "src"))
    spec = importlib.util.spec_from_file_location(
        "_frozen_profile_opd", code / "scripts/bootstrap_pear_opd.py"
    )
    opd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(opd)
    run_binding = opd.verify_binding(run)
    actor, config, state, checkpoint_sha = opd.load_batch(run, args.checkpoint, opd.Deadline(180))
    if state["updates"] != 100 or state["new_labels"] != 7:
        raise ValueError("This profile requires the observed100-update/seven-correction checkpoint")
    batch100, _, _, batch_sha = opd.load_batch(run, "batch-001", opd.Deadline(180))
    if not unchanged(actor, batch100.state_dict()):
        raise ValueError("Interrupted checkpoint does not retain the exact batch100 actor")
    parent, _, _, _, _ = opd.load_parent(
        state["provenance"]["parent"], state["provenance"]["parent_source_root"]
    )
    replay = torch.load(run / args.checkpoint / "data.pt", map_location="cpu", weights_only=True)
    demo, corrections = replay["demonstrations"], replay["corrections"]
    manifest = json.loads((Path(state["provenance"]["parent"]) / "manifest.json").read_text())
    reference = manifest["cache_manifest"]["reference_root"]
    opd.bootstrap.verify_demonstrations(demo, reference)
    dataset = opd.bootstrap.load_demonstrations(reference)
    observations = [copy.deepcopy(row.observation) for row in dataset.records]
    features = [row for row in demo["features"]]
    for row in corrections:
        obs, _, _ = opd.load_labeled_observation(
            run / "archive", row["uid"], require_teacher_evidence=True
        )
        observations.append(obs)
        features.append(row["features"])
    if len(observations) != 15:
        raise ValueError("Exactly eight demonstration and seven correction observations required")
    originals = {
        name: {key: value.clone() for key, value in model.state_dict().items()}
        for name, model in [("parent", parent), ("batch100", actor)]
    }
    encoder, load_seconds = measured(lambda: opd.bootstrap.make_encoder(config))
    if encoder.manifest != state["encoder_manifest"]:
        raise ValueError("Encoder differs from frozen artifacts")
    report = dict(
        kind="recorded-pear-student-cpu-profile-v1",
        generated_utc=datetime.now(timezone.utc).isoformat(),
        profiler_sha256=sha(__file__),
        frozen_sources=opd.source_hashes(),
        checkpoint_sha256=checkpoint_sha,
        batch100_checkpoint_sha256=batch_sha,
        run_binding_sha256=sha(run / "integrity.json"),
        device="cpu",
        dtype="float32",
        versions={
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "transformers", "pillow")
        },
        hardware=cpu_details(),
        encoder_load_seconds=load_seconds,
        memory=dict(
            metric="process high-water RSS; not GPU allocation",
            peak_before_profile_bytes=peak_rss_bytes(),
        ),
        observation_count=15,
        unique_demonstration_states=8,
        unique_correction_states=7,
        timed_optimizer_updates=args.updates,
        models={},
    )
    for name, model in [("parent", parent), ("batch100", actor)]:
        model.eval()
        warm, full, head, verified = [], [], [], []

        def inference(obs):
            fresh = torch.from_numpy(np.asarray(encoder.encode(obs)).copy())
            with torch.inference_mode():
                action = model.deterministic_action_tensor(fresh[None])[0].clone()
            return fresh, action

        for index in range(3):
            _, elapsed = measured(lambda: inference(observations[index]))
            warm.append(elapsed)
        for index, (obs, cached) in enumerate(zip(observations, features, strict=True)):
            (fresh, action), elapsed = measured(lambda: inference(obs))
            if not torch.equal(fresh, cached):
                raise ValueError(f"Re-encoded frozen feature mismatch at observation{index}")
            with torch.inference_mode():
                cached_action, head_seconds = measured(
                    lambda: model.deterministic_action_tensor(cached[None])[0].clone()
                )
            if not torch.equal(action, cached_action):
                raise ValueError("Full encoder/head and cached-feature action mismatch")
            if index >= 8:
                row = corrections[index - 8]
                behavior = parent if row["metadata"]["policy_version"] == 0 else actor
                if row["metadata"]["policy_version"] not in (0, 100):
                    raise ValueError("Unexpected behavior policy version")
                with torch.inference_mode():
                    recorded_action = behavior.deterministic_action_tensor(fresh[None])[0]
                if not torch.equal(
                    recorded_action, torch.tensor(row["metadata"]["executed_action"])
                ):
                    raise ValueError("Archived behavior action does not reproduce exactly")
            full.append(elapsed)
            head.append(head_seconds)
            verified.append(
                dict(
                    index=index,
                    exact_features=True,
                    exact_actions=True,
                    history_valid=bool(cached[-1]),
                )
            )
            print(
                json.dumps(
                    dict(event="profile_observation", model=name, index=index, seconds=elapsed)
                ),
                flush=True,
            )
        report["models"][name] = dict(
            warmup_seconds=warm,
            full_encoder_head_seconds=full,
            full_encoder_head_stats=timing_stats(full),
            head_only_seconds=head,
            head_only_stats=timing_stats(head),
            verified=verified,
        )

    def prepare():
        return (
            torch.stack([row["features"] for row in corrections]),
            torch.stack([row["samples"] for row in corrections]),
        )

    prep_warm = [measured(prepare)[1] for _ in range(3)]
    prep = [measured(prepare)[1] for _ in range(30)]
    report["replay_preparation"] = dict(
        warmup_seconds=prep_warm,
        timed_seconds=prep,
        stats=timing_stats(prep),
        scope="Stack seven cached correction feature/sample tensors; no encoding or disk I/O",
    )
    report["private_adam_update"] = private_update_profile(
        actor,
        lambda model: opd.state_mean_nll(model, demo, corrections),
        config.learning_rate,
        args.updates,
    )
    report["observed_teacher_http"] = response_timings(run, len(corrections))
    report["observed_teacher_http"]["excluded_failure"] = json.loads(
        (run / "summary.json").read_text()
    )["error"]
    report["memory"]["peak_after_profile_bytes"] = peak_rss_bytes()
    report["elapsed_seconds"] = time.monotonic() - started
    report["actor_models_unchanged"] = all(
        unchanged(model, originals[name])
        for name, model in [("parent", parent), ("batch100", actor)]
    )
    report["run_files_unchanged"] = opd.verify_binding(run) == run_binding
    report["sources_unchanged"] = opd.source_hashes() == report["frozen_sources"]
    report["scope"] = (
        "CPU process only; excludes simulator dispatch, capture, IPC and end-to-end control. "
        "Not a 4090 student benchmark."
    )
    report["no_teacher_queries"] = report["no_native_actions"] = report["no_cloud_resources"] = True
    report["durable_model_updates"] = 0
    if not all(
        report[key]
        for key in ["actor_models_unchanged", "run_files_unchanged", "sources_unchanged"]
    ):
        raise RuntimeError("Immutable profiler inputs changed")
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default="interrupted")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, choices=range(1, 31), default=30)
    parser.add_argument("--wall-seconds", type=int, choices=range(60, 601), default=600)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Choose a new report path in an existing directory")
    if args.worker:
        profile(args)
        return
    child = subprocess.Popen(
        [sys.executable, "-B", __file__, *sys.argv[1:], "--worker"], start_new_session=True
    )
    try:
        code = child.wait(timeout=args.wall_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
        raise SystemExit("CPU profiler hard wall deadline reached; no model saved") from None
    raise SystemExit(code)


if __name__ == "__main__":
    main()
