"""Paired experiment on a live simulator, with one local teacher audit per episode."""

import gzip
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path


def run(trial, checkpoint, scratch, panel=None, stream=False, thermal_limit=None):
    sim = Path(os.getenv("TINYML_NATIVE", "/native")) / "envs"
    os.environ.update(
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        LIBERO_CONFIG_PATH=str(sim / "libero/etc/libero"),
        LIBERO_MESA_DIR=str(sim / "mesa"),
        LP_NUM_THREADS="2",
    )
    import torch
    from colocate import load_teacher, prompt
    from device_loop import DeviceLoop
    from layer_schedule import LayerSchedule, clock, offload_embedding
    from simple_opd_train import load_portable_checkpoint
    from simple_vlm_experiment import encoder_for
    from teacher_mailbox import Reply

    from ssr_opd.pear import PearLibero, decode_action, decode_macro_action

    torch.set_num_threads(2)
    base = Path(os.getenv("TINYML_INPUT", "/data"))
    path = base / "head.pt"
    if checkpoint is not None:
        path = scratch / "policy.pt"
        path.write_bytes(checkpoint)
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    head, payload = load_portable_checkpoint(path)
    manifest = payload["encoder_manifest"]
    enc = encoder_for(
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
    assert manifest == enc.manifest
    data = [
        torch.load(base / name, weights_only=True) for name in ("features.pt", "corrections.pt")
    ]
    teacher, processor = load_teacher()
    host = offload_embedding(teacher)
    loop = DeviceLoop(head, *data, experimental=panel is None)
    if thermal_limit is not None:
        import math

        from edge_scheduler.telemetry import NvmlTelemetry

        if not stream or not math.isfinite(thermal_limit) or thermal_limit <= 0:
            raise ValueError("Thermal limit requires stream mode and positive degrees Celsius")
        loop.telemetry = NvmlTelemetry()
        loop.resource.cfg.thermal_cutoff_c = thermal_limit
    if stream and panel is not None:
        raise ValueError("Strict authority cannot be combined with student-only audits")
    with ExitStack() as stack:

        def create_env():
            env = PearLibero(
                os.getenv("TINYML_PEAR", "/pear"),
                str(sim / "libero/bin/python"),
                suite="libero_object",
                task_id=1,
                teacher_context_mode="one_transition",
                action_contract="upstream",
            )
            stack.callback(env.close)
            return env

        env = create_env()
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))

        class Online(LayerSchedule):
            pending = None
            bypass = False

            def segment(self, name):
                if not self.bypass:
                    super().segment(name)

            def next_release(self):
                # A camera can arrive during any segment. Bound the blocking
                # interval to 80 ms, leaving 140 of the soft 220 ms for service.
                if self.pending is None:
                    return clock() + int(1e9)
                return clock() + (0 if self.pending.done() else 80_000_000)

            def advance(self, command, ready):
                dispatch_ms = (clock() - ready) / 1e6
                obs, done, success = env.step_macro_with_actor(command, actor="student")
                return obs, done, success, clock(), dispatch_ms

            @torch.inference_mode(False)
            def issue(self, obs, ready):
                start = clock()
                x = torch.from_numpy(enc.encode(obs))
                cmd, arb = self.loop.action(obs, x)
                self.pending = pool.submit(self.advance, cmd, ready)
                self.ticks.append(
                    dict(
                        command=cmd,
                        reason=arb["reason"],
                        fallback=arb["student_fallback"],
                        lag_ms=(start - ready) / 1e6,
                        ms=(clock() - ready) / 1e6,
                    )
                )
                if stream and loop.telemetry:
                    from dataclasses import asdict

                    self.ticks[-1]["telemetry"] = asdict(loop.telemetry.read(clock()))
                # Let the first two moves launch the audit,
                # then use an arriving camera as the next scheduling boundary.
                eligible = len(self.ticks) > 2
                if stream and eligible and (learner.live_labels or learner.candidate_due):
                    with torch.enable_grad():
                        self.ticks[-1]["maintenance"] = learner.maintenance(
                            self.next_release(), max_ops=1
                        )
                return obs, x

            def tick(self):
                if self.pending is None:
                    return
                obs, done, success, ready, dispatch_ms = self.pending.result(timeout=45)
                self.ticks[-1]["dispatch_ms"] = dispatch_ms
                if done:
                    self.pending = None
                    self.success = success
                else:
                    return self.issue(obs, ready)

        sched = Online(loop, enc, [], 220, 4, True)
        for i, layer in enumerate(teacher.model.language_model.layers):
            h = layer.register_forward_pre_hook(sched.hook(i))
            stack.callback(h.remove)
        for i, layer in enumerate(teacher.model.visual.blocks):
            if i % 4 == 0:
                h = layer.register_forward_pre_hook(sched.vision(i))
                stack.callback(h.remove)

        def generate(ctx, limit):
            sched.reset()
            batch = pool.submit(prompt, processor, ctx, "cpu")
            while not batch.done():
                if sched.live and sched.pending and sched.pending.done():
                    sched.tick()
                else:
                    from concurrent.futures import wait

                    wait([batch], timeout=0.001)
            sched.segment("transfer")
            req = batch.result().to("cuda")
            sched.segment("generate-entry")
            with torch.no_grad():
                out = teacher.generate(**req, do_sample=False, max_new_tokens=limit)
            sched.end_segment()
            return out[0, req["input_ids"].shape[1] :].tolist()

        if panel is not None:
            from authority import ScheduledHandoff
            from teacher_mailbox import TeacherMailbox

            from ssr_opd.handoff import HandoffConfig, ValidationResult

            if set(panel) != set(range(10, 30)) or any(type(x) is not bool for x in panel.values()):
                raise ValueError("Expected complete unassisted validation panel")
            # Conservative teacher upper bound. Only the startup gate is exercised.
            bridge = ScheduledHandoff(loop, HandoffConfig(teacher_timeout_seconds=60), 1.0)
            control = bridge.controller
            control.observe_validation_result(
                ValidationResult(
                    0, fingerprint, tuple(str(i) for i in panel), sum(panel.values()), True, 0, 0
                )
            )
            sched.live = False
            sched.bypass = True

            def query(obs):
                tokens = generate(obs.context, 180)
                return [decode_macro_action(processor.decode(tokens, skip_special_tokens=True))]

            mailbox = TeacherMailbox(query)
            stack.callback(mailbox.close)
            obs = env.reset(trial)
            steps = []
            done = success = False
            while not done:
                ready = clock()
                x = torch.from_numpy(enc.encode(obs))
                cmd, d = bridge.decide(obs, x, mailbox)
                held = d.owner == "hold"
                if d.teacher_request and mailbox.pending:
                    from concurrent.futures import wait

                    wait([mailbox.pending[2]], timeout=61)
                    cmd, d = bridge.decide(obs, x, mailbox)
                steps.append(
                    dict(
                        held=held,
                        reason=d.reason,
                        owner=d.owner,
                        delay_ms=(clock() - ready) / 1e6,
                        command=cmd,
                    )
                )
                if cmd is None:
                    break
                obs, done, success = env.step_macro_with_actor(cmd, actor=d.owner)
            control.observe_episode(
                success, episode_id=obs.context["robot_episode_id"], completed=done
            )
            return dict(
                trial=trial,
                checkpoint=fingerprint,
                validation=sum(panel.values()),
                phase=control.phase.value,
                trace=steps,
                complete=done,
                success=success,
                requests=bridge.requests,
                errors=mailbox.errors,
            )
        # Neither native target nor its teacher answer is used for calibration.
        ctx = json.loads(gzip.decompress((base / "observations.json.gz").read_bytes()))[17][
            "observation"
        ]
        import numpy as np

        from ssr_opd.types import Observation

        enc.encode(Observation(np.empty(0), ctx))
        generate(ctx, 2)
        from edge_scheduler.profiles import RuntimeProfile

        loop.profile = loop.resource.profile = RuntimeProfile(min_samples=20)
        generate(ctx, 180)
        for _ in range(20):
            generate(ctx, 1)
        torch.cuda.empty_cache()
        rows = {}
        modes = ["block", "slice"]
        if trial % 2:
            modes.reverse()
        episodes = [(name, trial) for name in modes]
        if stream:
            # Calibrate a disposable head under the same label/anchor workload.
            # Keep the learner strict even though student control is experimental.
            anchors = torch.load(base / "warm-features.pt", weights_only=True)
            calibration = DeviceLoop(head, anchors, data[1])
            calibration.labels_only = True
            probe_label = Reply(
                ("profile", 0), anchors["features"][0], [], anchors["targets"][0, :1]
            )
            # Cold autograd dispatch is a one-time host cost. Include Adam
            # state allocation in the warm profile by resetting the optimizer.
            for n in range(28):
                if n == 4:
                    calibration.opt = calibration.optimizer()
                calibration.live_labels.append(probe_label)
                for kind, op in [("train", calibration.train), ("probe", calibration.qualify)]:
                    start = clock()
                    op()
                    calibration.sync()
                    if n >= 4:
                        loop.profile.record(calibration.keys[kind], (clock() - start) / 1e6)
                calibration.awaiting_panel = False
            del calibration
            learner = DeviceLoop(head, anchors, data[1], telemetry=loop.telemetry)
            learner.labels_only = True
            learner.probe_every = 8
            profiles = {k: loop.profile.stats(v) for k, v in learner.keys.items()}
            learner.resource, learner.profile, learner.budget = (
                loop.resource,
                loop.profile,
                loop.budget,
            )
            episodes = [("slice", i) for i in range(2, 10)]
        for name, start_id in episodes:
            # The control head is frozen. Both arms get the same one audit.
            # Block without hooks for a fair uninterrupted reference.
            sched.live = name == "slice"
            sched.ticks = []
            sched.costs = []
            sched.origin = clock()
            obs = env.reset(start_id)
            sched.issue(obs, clock())
            obs, features = sched.tick()
            frame = obs.context["robot_episode_id"], obs.context["robot_observation_id"]
            start = clock()
            if name == "slice":
                tokens = generate(obs.context, 180)
            else:
                sched.bypass = True
                try:
                    tokens = generate(obs.context, 180)
                finally:
                    sched.bypass = False
            took = (clock() - start) / 1e9
            during = len(sched.ticks) - 2
            text = processor.decode(tokens, skip_special_tokens=True)
            label = Reply(
                frame,
                features,
                [decode_macro_action(text)],
                torch.from_numpy(decode_action(text))[None],
            )
            if stream:
                learner.live_labels.append(label)
            while sched.pending is not None:
                sched.tick()
            # Apply the delayed target to a shadow between episodes. No online
            # head change is permitted in this paired experiment.
            update = None
            if not stream:
                learner = DeviceLoop(head, *data)
                learner.live_labels.append(label)
                update = learner.train()
                learner.sync()
                del learner
            rows[str(start_id) if stream else name] = dict(
                frame=frame,
                trace=sched.ticks,
                success=sched.success,
                tokens=tokens,
                teacher_seconds=took,
                actions_during_teacher=during,
                update=update,
                costs=sched.costs,
            )
        if stream:
            final_ops = []
            for _ in range(12):
                if learner.awaiting_panel or not (learner.live_labels or learner.candidate_due):
                    break
                final_ops.extend(learner.maintenance(clock() + int(1e9), max_ops=1))
            from stream_panel import finish_panel

            verdict = finish_panel(learner, create_env, env, pool, enc, scratch, payload)
            return dict(
                profiles=profiles,
                panel=verdict,
                checkpoint=fingerprint,
                device=torch.cuda.get_device_name(),
                host_bytes=host,
                peak_bytes=torch.cuda.max_memory_allocated(),
                runs=rows,
                after=final_ops,
                thermal_limit=thermal_limit,
                queued=len(learner.live_labels),
                awaiting_panel=learner.awaiting_panel,
                active_version=learner.versions.active_version,
            )
        return dict(
            trial=trial,
            checkpoint=fingerprint,
            device=torch.cuda.get_device_name(),
            host_bytes=host,
            peak_bytes=torch.cuda.max_memory_allocated(),
            arms=rows,
        )
