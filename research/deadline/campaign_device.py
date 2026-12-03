"""Collect, fit, gate and report on one L4. Teacher waits are intentional."""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Lock

clock = time.monotonic_ns


def run(seed, scratch):
    sim = Path(os.getenv("TINYML_NATIVE", "/native")) / "envs"
    os.environ.update(
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        LP_NUM_THREADS="2",
        LIBERO_CONFIG_PATH=str(sim / "libero/etc/libero"),
        LIBERO_MESA_DIR=str(sim / "mesa"),
    )
    import torch
    from colocate import load_teacher
    from device_loop import DeviceLoop, qualifies_on_starts
    from layer_schedule import offload_embedding
    from local_teacher import paused_teacher
    from simple_opd_train import load_portable_checkpoint, save_portable_checkpoint, train_head
    from simple_vlm_experiment import encoder_for

    from edge_scheduler.types import GpuOp, ProfileKey
    from ssr_opd.pear import PearLibero

    torch.set_num_threads(2)
    base = Path(os.getenv("TINYML_INPUT", "/data"))
    parent, payload = load_portable_checkpoint(base / "warm.pt")
    manifest = payload["encoder_manifest"]
    demos = torch.load(base / "warm-features.pt", weights_only=True)
    archive = torch.load(base / "corrections.pt", weights_only=True)
    encoder = encoder_for(
        dict(
            model=dict(
                model_id=manifest["model_id"],
                revision=manifest["revision"],
                path=os.getenv("TINYML_STUDENT", "/weights"),
            ),
            device="cuda",
            canonical_gripper_history=True,
            reuse_frozen_frames=True,
        )
    )
    assert manifest == encoder.manifest and len(demos["features"]) == 18
    teacher, processor = load_teacher()
    report = dict(
        seed=seed,
        device=torch.cuda.get_device_name(),
        load_peak=torch.cuda.max_memory_allocated(),
        host_embedding=offload_embedding(teacher),
        runs={},
        fit={},
        gate={},
    )
    torch.cuda.reset_peak_memory_stats()
    mailbox = paused_teacher(teacher, processor)
    resources = ExitStack()

    def start_simulator():
        env = PearLibero(
            os.getenv("TINYML_PEAR", "/pear"),
            str(sim / "libero/bin/python"),
            suite="libero_object",
            task_id=1,
            teacher_context_mode="one_transition",
            action_contract="upstream",
        )

        resources.callback(env.close)
        return env

    def controller(head):
        # Always issue the student proposal outside the single training takeover.
        # Archive tensors are diagnostic probes. train_head never receives them.
        return DeviceLoop(head, demos, archive, experimental=True)

    active = controller(parent)
    stream = []

    owner = Lock()

    def episode(env, loop, trial, box=None):
        obs = env.reset(trial)
        trace = []
        for _ in range(280):
            start = clock()
            with owner:
                x = torch.from_numpy(encoder.encode(obs))
                command, decision = loop.action(obs, x, box)
            dt = (clock() - start) / 1e6
            if box and len(stream) < 24:
                stream.append(obs)
            trace.append(dict(command=command, decision=decision, ms=dt))
            obs, done, success = env.step_macro_with_actor(command, actor=decision["executed"])
            if done:
                return dict(
                    trial=trial,
                    success=success,
                    complete=True,
                    trace=trace,
                    teacher=box.record if box else None,
                )
        raise RuntimeError("Incomplete episode")

    heads = {"parent": parent}
    files = {}
    try:
        env = start_simulator()
        collection = []
        for trial in range(2, 10):
            collection.append(episode(env, active, trial, mailbox()))
            print("collected", trial, len(active.live_labels), flush=True)
            if len(active.live_labels) == 6:
                break
        report["collection"] = collection
        labels = list(active.live_labels)
        if len(labels) != 6:
            raise RuntimeError("Incomplete correction pool")
        target = torch.stack([r.actions for r in labels])
        fresh = dict(
            features=torch.stack([r.features for r in labels]),
            targets=target.repeat(1, 2, 1),
            valid=torch.tensor([[True, False]] * 6),
        )
        path = scratch / "labels.pt"
        torch.save(fresh, path)
        files["labels"] = path.read_bytes()
        for arm in ["refit", "mixed"]:
            pool = {
                k: (torch.cat([demos[k], fresh[k]]) if arm == "mixed" else demos[k]).cuda()
                for k in fresh
            }
            n = len(pool["features"])
            recipe = dict(
                **pool,
                encoder_manifest=manifest,
                objective="forward_kl",
                dropout=0.1,
                input_jitter_std=0.02,
                batch_size=16,
                optimizer_kind="adamw",
                weight_decay=0.01,
                min_lr=1e-5,
                seed=seed,
                state_weights=[2] * 18 + [1] * (n - 18),
            )
            key = ProfileKey("train", arm, "fp32", 16)
            samples = []

            def collect_cost():
                torch.cuda.synchronize()
                samples.append(clock())

            train_head(**recipe, updates=32, before_update=collect_cost)
            for a, b in zip(samples[5:], samples[6:]):
                active.profile.record(key, (b - a) / 1e6)
            torch.cuda.empty_cache()
            reservation = None
            update_start = 0
            release = None
            ticks = []
            costs = []

            def reconcile():
                nonlocal reservation
                if reservation is None:
                    return
                torch.cuda.synchronize()
                end = clock()
                dt = (end - update_start) / 1e6
                active.budget.reconcile(reservation, dt, end)
                active.profile.record(key, dt)
                costs.append(dt)
                reservation = None

            def reserve():
                nonlocal release, update_start, reservation
                reconcile()
                if release is None:
                    release = clock()
                op = GpuOp("train", key, predicted_memory_bytes=64 * 1024**2)
                for _ in range(60):
                    snap = active.snapshot(release)
                    gate = active.resource.admit_atomic_step(op, snap)
                    if gate.admitted:
                        reservation = active.budget.reserve(
                            gate.reserved_runtime_ms, snap.monotonic_ns
                        )
                        if reservation is None:
                            raise RuntimeError("Lost reservation")
                        update_start = clock()
                        return
                    if gate.reason not in {"inference_pending", "insufficient_slack", "budget"}:
                        raise RuntimeError(gate.reason)
                    time.sleep(max(0, (release - clock()) / 1e9))
                    obs = stream[len(ticks) % len(stream)]
                    command, decision = active.action(obs, torch.from_numpy(encoder.encode(obs)))
                    ticks.append(
                        dict(
                            response_ms=(clock() - release) / 1e6,
                            updates=len(costs),
                            command=command,
                        )
                    )
                    release += 220_000_000
                raise RuntimeError("Training starved")

            try:
                fitted, loss = train_head(**recipe, updates=1600, before_update=reserve)
            finally:
                reconcile()
            heads[arm] = fitted.cpu()
            path = scratch / (arm + ".pt")
            save_portable_checkpoint(
                path, heads[arm], manifest, label_count=n, round_name=arm, objective="forward_kl"
            )
            files[arm] = path.read_bytes()
            report["fit"][arm] = dict(ticks=ticks, period_ms=220, costs=costs, loss=loss)
            (scratch / "fit.json").write_text(json.dumps(report, allow_nan=False))
            print("fit", arm, len(ticks), flush=True)

        # Evaluate the parent and fixed candidates, rotating arm order at each start.
        controllers = {k: controller(h) for k, h in heads.items()}
        names = list(heads)
        simulators = [env, start_simulator(), start_simulator()]
        workers = resources.enter_context(ThreadPoolExecutor(max_workers=3))
        for panel, starts in [("validation", range(10, 30)), ("report", range(30, 50))]:
            runs = {k: [] for k in names}
            for i in starts:
                order = names[i % 3 :] + names[: i % 3]
                # Simulator processes run in parallel. The encoder and GPU
                # have one owner. The paired outcomes, not this service time,
                # measure policy quality.
                jobs = {
                    name: workers.submit(episode, sim, controllers[name], i)
                    for name, sim in zip(order, simulators)
                }
                for name, job in jobs.items():
                    runs[name].append(job.result())
                print(panel, i, [sum(d["success"] for d in runs[k]) for k in names], flush=True)
            report["runs"][panel] = runs
            if panel == "validation":
                outcomes = {k: {d["trial"]: d["success"] for d in v} for k, v in runs.items()}
                for name in names[1:]:
                    report["gate"][name] = qualifies_on_starts(
                        outcomes["parent"], outcomes[name], starts
                    )
                # Preserve the report key for the chosen mixed-arm checkpoint.
                # Each head is evaluated independently. No live pointer swap here.
                report["deployed"] = "mixed" if report["gate"]["mixed"] else "parent"
        report.update(
            peak_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            hashes={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        )
        return report, files
    finally:
        resources.close()
