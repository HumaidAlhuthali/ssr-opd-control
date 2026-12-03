"""Yield at transformer layer boundaries during real PEAR inference.

One CUDA owner runs one measured decoder segment at a time. The first prefill
is separately timed. The remainder of each student period can service small
non-preemptible groups, even when an entire teacher token would never fit.
"""

import time

import torch

from edge_scheduler.types import GpuOp, ProfileKey

clock = time.monotonic_ns


class LayerSchedule:
    def __init__(self, loop, encoder, observations, period_ms, stride, whole_request):
        self.loop = loop
        self.encoder = encoder
        self.observations = observations
        self.period_ns = int(period_ms * 1e6)
        self.stride = stride
        self.whole_request = whole_request
        self.first_token_ns = None
        self.live = False
        self.ticks = []
        self.costs = []
        self.memory_extra = {}
        self.profile_peak = self.profile_reserved = 0
        self.origin = None
        self.reset()

    def reset(self):
        self.prev = None
        self.token_index = -1
        self.last = None

    @torch.inference_mode(False)
    def tick(self):
        i = len(self.ticks)
        release = self.origin + i * self.period_ns
        wait = release - clock()
        if wait > 0:
            time.sleep(wait / 1e9)
        service_start = clock()
        obs = self.observations[i % len(self.observations)]
        features = torch.from_numpy(self.encoder.encode(obs))
        if i == 0:
            self.first_features = features.clone()
        command, decision = self.loop.action(obs, features)
        issued = clock()
        # Reserve most slack for teacher progress. Offer one learning op every fourth turn.
        ops = self.loop.maintenance(release + self.period_ns, max_ops=1) if i % 4 == 0 else []
        self.ticks.append(
            dict(
                tick=i,
                start_lag_ms=(service_start - release) / 1e6,
                latency_ms=(issued - release) / 1e6,
                action=command,
                decision=decision,
                operations=ops,
            )
        )

    def end_segment(self):
        if self.prev is None:
            return
        torch.cuda.synchronize()
        dt = (clock() - self.last) / 1e6
        self.loop.profile.record(self.prev, dt)
        if not self.live:
            name = self.prev.component
            extra = torch.cuda.max_memory_allocated() - self.memory_start
            self.memory_extra[name] = max(extra, self.memory_extra.get(name, 0))
        if self.live:
            self.costs.append([self.token_index, self.prev.component, len(self.ticks) - 1, dt])

    def next_release(self):
        return self.origin + len(self.ticks) * self.period_ns

    def segment(self, name):
        self.end_segment()
        key = ProfileKey("teacher_layers", name, "nf4", 1)
        if self.live:
            if self.origin is None:
                self.origin = clock()
                self.tick()
            op = GpuOp(
                "teacher_layers",
                key,
                charge_budget=False,
                predicted_memory_bytes=max(64 * 1024**2, self.memory_extra[name]),
            )
            deadline = clock() + int(30e9)
            misses = 0
            while clock() < deadline and misses < 8:
                release = self.next_release()
                snap = self.loop.snapshot(release)
                decision = self.loop.resource.admit_atomic_step(op, snap)
                if decision.admitted:
                    break
                if decision.reason == "circuit_open:runtime_overrun":
                    self.tick()
                    continue
                misses += 1
                if decision.reason not in {"insufficient_slack", "inference_pending"}:
                    raise RuntimeError(
                        f"Teacher segment refused: {decision.reason} {snap} tick {len(self.ticks)}"
                    )
                self.tick()
            else:
                raise RuntimeError(f"Blocked {name}: {decision}")
        else:
            self.profile_peak = max(self.profile_peak, torch.cuda.max_memory_allocated())
            self.profile_reserved = max(self.profile_reserved, torch.cuda.max_memory_reserved())
            self.memory_start = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        self.prev = key
        self.last = clock()

    def vision(self, index):
        def before(module, args):
            self.segment(f"vision-{index}")

        return before

    def hook(self, index):
        def before(module, args):
            if index == 0:
                self.token_index += 1
                if self.token_index == 1:
                    self.first_token_ns = clock()
            if self.token_index == 0:
                if self.whole_request:
                    self.segment(f"prefill-{index}")
            elif index % self.stride == 0:
                self.segment(f"decode-{index}")

        return before


def offload_embedding(teacher):
    embed = teacher.get_input_embeddings()
    output = teacher.get_output_embeddings()
    if embed.weight is output.weight:
        raise ValueError("Offloading tied output embeddings would move the decoder")
    embed.to("cpu")
    embed.register_forward_pre_hook(lambda module, args: (args[0].cpu(),))
    embed.register_forward_hook(lambda module, args, out: out.to("cuda"))
    cpu_embedding_bytes = embed.weight.element_size() * embed.weight.numel()
    torch.cuda.empty_cache()
    return cpu_embedding_bytes
