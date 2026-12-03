#!/usr/bin/env python3
"""Full-loop on-device stress test (P1, the headline TinyML check).

    export PYTHONPATH=src:scripts:.
    python experiments/real/stress_test.py --plan PHASE4_PLAN.json --mode solo        --seconds 300 --output runs/stress/solo
    python experiments/real/stress_test.py --plan PHASE4_PLAN.json --mode scheduled   --seconds 600 --output runs/stress/scheduled
    python experiments/real/stress_test.py --plan PHASE4_PLAN.json --mode unscheduled --seconds 600 --output runs/stress/unscheduled
    python experiments/real/stress_test.py --summarize runs/stress/solo runs/stress/scheduled runs/stress/unscheduled \
        --output runs/stress/summary
    python experiments/real/stress_test.py --fake --mode scheduled --seconds 20 --output /tmp/s   # CPU logic check only

PHASE4_PLAN.json is the plan scripts/profile_shadow_student.py used in Phase 4 (keys: model, device,
canonical_gripper_history, checkpoint, features, observations, teacher_latency_trace). Optional key
gate_observations (default: observations reversed).

Workload. Every non-solo mode does the same work; only who decides WHEN it runs differs.
  live      One student decision per period (--period-ms; default 800 = one macro of ~14 native
            steps at 20 Hz plus inference). Each decision is an encoder forward plus the active head.
            The deadline is --deadline-ms (100) after the release. A decision finishing later is a miss.
  learning  Each replayed PEAR arrival (Phase 4 latency trace) starts a round: --candidates shadow
            heads x --round-updates AdamW minibatch-16 updates on the GPU, in chunks of
            --chunk-updates, then an atomic publish of each candidate.
  gate      After the publishes, each candidate makes --gate-decisions decisions (encoder forward plus
            candidate head) on a second observation stream. This is the GPU load of the closed-loop gate
            episodes. Physics and rendering of gate episodes are NOT included.
  swap      Candidate 0 is then swapped in, right after a live decision.
Modes
  solo             live only: baseline latency and power
  scheduled        one GPU owner. Every non-live op must pass edge_scheduler.ResourceGate
                   (now + upper_bound + guard < next release) and the training token bucket.
  unscheduled      the same ops run back-to-back in a background thread as soon as they exist
                   (encoder calls are first-come-first-served under a lock; training kernels overlap freely)
  unscheduled_cpu  R7 reproduction: learning is a full-batch CPU fit (team train_head, all CPU threads)
                   in a background thread; the gate load runs free on the GPU
Writes stress.json and stress.md.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def mono_ns() -> int:
    return time.monotonic_ns()


def q(values, p):
    return None if not values else float(np.percentile(np.asarray(values, float), p))


def stats_ms(values):
    return dict(count=len(values), p50=q(values, 50), p95=q(values, 95), p99=q(values, 99),
                max=None if not values else float(max(values)))


# --------------------------------------------------------------------------------------- telemetry
class Telemetry:
    """GPU power, memory, utilization from nvidia-smi (100 ms) and whole-machine CPU load from /proc/stat."""

    def __init__(self, enabled: bool):
        self.gpu, self.cpu, self.stop = [], [], threading.Event()
        self.proc = None
        self.threads = []
        if enabled:
            try:
                self.proc = subprocess.Popen(
                    ["nvidia-smi", "--query-gpu=power.draw,memory.used,utilization.gpu,temperature.gpu",
                     "--format=csv,noheader,nounits", "-lms", "100"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                self.threads.append(threading.Thread(target=self._read_gpu, daemon=True))
            except FileNotFoundError:
                self.proc = None
        if Path("/proc/stat").exists():
            self.threads.append(threading.Thread(target=self._read_cpu, daemon=True))
        for t in self.threads:
            t.start()

    def _read_gpu(self):
        for line in self.proc.stdout:
            if self.stop.is_set():
                break
            try:
                p, m, u, t = (float(v) for v in line.strip().split(",")[:4])
                self.gpu.append((time.monotonic(), p, m, u, t))
            except ValueError:
                continue

    def _read_cpu(self):
        def snap():
            parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
            v = [int(x) for x in parts]
            return v[3] + v[4], sum(v)
        idle0, tot0 = snap()
        while not self.stop.wait(0.5):
            idle1, tot1 = snap()
            if tot1 > tot0:
                self.cpu.append((time.monotonic(), 1.0 - (idle1 - idle0) / (tot1 - tot0)))
            idle0, tot0 = idle1, tot1

    def close(self):
        self.stop.set()
        if self.proc is not None:
            self.proc.terminate()

    def summary(self, t0: float, t1: float) -> dict:
        g = [s for s in self.gpu if t0 <= s[0] <= t1]
        c = [s for s in self.cpu if t0 <= s[0] <= t1]
        out = dict(gpu_samples=len(g), cpu_samples=len(c))
        if len(g) >= 2:
            ts = np.array([s[0] for s in g])
            pw = np.array([s[1] for s in g])
            energy = float(np.sum((pw[1:] + pw[:-1]) / 2 * np.diff(ts)))
            out.update(power_w_avg=float(pw.mean()), power_w_max=float(pw.max()), energy_j=energy,
                       energy_window_s=float(ts[-1] - ts[0]),
                       gpu_mem_used_mib_max=float(max(s[2] for s in g)),
                       gpu_util_avg=float(np.mean([s[3] for s in g])),
                       gpu_temp_c_max=float(max(s[4] for s in g)))
        if c:
            out.update(cpu_load_avg=float(np.mean([s[1] for s in c])), cpu_load_max=float(max(s[1] for s in c)))
        return out


# ---------------------------------------------------------------------------------------- backends
class FakeHead(torch.nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.ReLU(), torch.nn.Linear(128, 7))

    def deterministic_action_tensor(self, x):
        return self.net(x)

    def state_losses(self, x, y, v):
        return ((self.net(x)[:, None, :] - y) ** 2).mean(-1).mean(-1)


class Backend:
    """Real: team encoder + StableMacroHead from the Phase 4 plan. Fake: sleeps under a GPU lock (logic test)."""

    def __init__(self, plan: dict | None, fake: bool, fake_encode_ms: float, fake_update_ms: float):
        self.fake = fake
        self.gpu_lock = threading.Lock()          # fake mode only: models GPU serialization
        if fake:
            self.fake_encode_ms, self.fake_update_ms = fake_encode_ms, fake_update_ms
            self.active = FakeHead()
            self.payload = {}
            n = 64
            self.data = dict(features=torch.randn(n, 64), targets=torch.randn(n, 2, 7),
                             valid=torch.ones(n, 2, dtype=torch.bool))
            self.obs = list(range(16))
            self.gate_obs = list(range(16))
            self.device = "cpu"
            return
        from simple_opd_train import load_portable_checkpoint
        from simple_vlm_experiment import encoder_for
        from ssr_opd.types import Observation
        self._load = load_portable_checkpoint
        self.encoder = encoder_for(plan)
        if self.encoder.device.type != "cuda":
            raise SystemExit("stress test needs CUDA (set plan device to cuda)")
        self.active, self.payload = load_portable_checkpoint(Path(plan["checkpoint"]))
        if self.payload["encoder_manifest"] != self.encoder.manifest:
            raise SystemExit("plan encoder differs from the checkpoint's encoder manifest")
        data = torch.load(plan["features"], weights_only=True, map_location="cpu")
        idx = self.payload.get("training_indices") or list(range(len(data["features"])))
        self.data = {k: data[k][idx].clone() for k in ("features", "targets", "valid")}
        if self.payload.get("objective") == "mse":
            self.data["valid"][:, 1:] = False
        mk = lambda f: Observation(np.empty(0, dtype=np.float32), json.loads(Path(f).read_text()))
        self.obs = [mk(f) for f in plan["observations"]]
        self.gate_obs = [mk(f) for f in plan.get("gate_observations", list(reversed(plan["observations"])))]
        self.device = "cuda"

    def sync(self):
        if not self.fake:
            torch.cuda.synchronize()

    def decide(self, head, obs):
        if self.fake:
            with self.gpu_lock:
                time.sleep(self.fake_encode_ms / 1000)
            x = torch.randn(1, 64)
        else:
            with self.gpu_lock:   # first-come-first-served encoder access (thread safety); no lookahead
                x = torch.from_numpy(self.encoder.encode(obs))[None]
        with torch.no_grad():
            a = head.deterministic_action_tensor(x)
        self.sync()
        if not torch.isfinite(a).all():
            raise FloatingPointError("nonfinite action")
        return a

    def new_candidate(self, seed: int):
        h = copy.deepcopy(self.active).to(self.device).train()
        opt = torch.optim.AdamW([p for p in h.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.01)
        return dict(head=h, opt=opt, gen=torch.Generator().manual_seed(seed), updates=0, published=None,
                    gate_done=0)

    def train_chunk(self, cand, n: int):
        for _ in range(n):
            i = torch.randint(len(self.data["features"]), (16,), generator=cand["gen"])
            batch = [self.data[k][i].to(self.device) for k in ("features", "targets", "valid")]
            cand["opt"].zero_grad(set_to_none=True)
            loss = cand["head"].state_losses(*batch).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cand["head"].parameters(), 5.0)
            cand["opt"].step()
            if self.fake:
                with self.gpu_lock:
                    time.sleep(self.fake_update_ms / 1000)
        self.sync()
        cand["updates"] += n

    def publish(self, cand, path: Path, version: int):
        """Atomic file publish (os.replace) plus a CPU copy for gate decisions."""
        state = {k: v.detach().cpu().clone() for k, v in cand["head"].state_dict().items()}
        tmp = path.with_suffix(".pending")
        with tmp.open("wb") as f:
            torch.save(dict(self.payload, model=state, shadow_profile_only=True, shadow_version=version), f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        cpu = copy.deepcopy(cand["head"]).cpu().eval()
        cand["published"] = dict(path=path, cpu=cpu)

    def load_published(self, cand):
        if self.fake:
            return cand["published"]["cpu"]
        head, _ = self._load(cand["published"]["path"])
        return head

    def cpu_fit(self, updates: int):
        """R7 failure mode: a full-batch CPU fit with the team's train_head (all threads)."""
        if self.fake:
            h = copy.deepcopy(self.active)
            opt = torch.optim.Adam(h.parameters(), 3e-4)
            for _ in range(updates):
                opt.zero_grad()
                h.state_losses(self.data["features"], self.data["targets"], self.data["valid"]).mean().backward()
                opt.step()
            return h
        from simple_opd_train import train_head
        h, _ = train_head(features=self.data["features"], targets=self.data["targets"], valid=self.data["valid"],
                          encoder_manifest=self.payload["encoder_manifest"], objective=self.payload["objective"],
                          updates=updates, parent_head=copy.deepcopy(self.active).cpu())
        return h


# ------------------------------------------------------------------------------------------ rounds
class Rounds:
    """The learning-round state machine shared by every mode: train chunks -> publish -> gate -> swap."""

    def __init__(self, be: Backend, args, out: Path):
        self.be, self.a, self.out = be, args, out
        self.queue: deque[float] = deque()       # arrival times (monotonic s)
        self.cur = None
        self.lock = threading.Lock()
        self.version = 0
        self.gate_i = 0
        self.swap_ready = None
        self.completed, self.updates, self.gate_decisions, self.publishes = [], 0, 0, 0
        self.dropped_arrivals = 0

    def arrive(self, t: float):
        with self.lock:
            if len(self.queue) >= 2:
                self.dropped_arrivals += 1        # backlog cap: the teacher outpaces learning
            else:
                self.queue.append(t)

    def next_op(self):
        """Highest-priority pending op as (kind, callable) or None. Does not run it."""
        with self.lock:
            if self.cur is None:
                if not self.queue or self.swap_ready is not None:
                    return None
                arrival = self.queue.popleft()
                self.cur = dict(arrival=arrival, cands=[self.be.new_candidate(1000 * self.version + c)
                                                       for c in range(self.a.candidates)])
            cur = self.cur
            for c in cur["cands"]:
                if c["updates"] < self.a.round_updates:
                    n = min(self.a.chunk_updates, self.a.round_updates - c["updates"])
                    return "train", lambda c=c, n=n: self._train(c, n)
            for i, c in enumerate(cur["cands"]):
                if c["published"] is None:
                    return "publish", lambda c=c, i=i: self._publish(c, i)
            for c in cur["cands"]:
                if c["gate_done"] < self.a.gate_decisions:
                    return "gate", lambda c=c: self._gate(c)
            return None

    def _train(self, c, n):
        self.be.train_chunk(c, n)
        with self.lock:
            self.updates += n

    def _publish(self, c, i):
        self.be.publish(c, self.out / f"shadow-c{i}.pt", self.version + 1)
        c["gate_head"] = self.be.load_published(c)
        with self.lock:
            self.publishes += 1

    def _gate(self, c):
        obs = self.be.gate_obs[self.gate_i % len(self.be.gate_obs)]
        self.gate_i += 1
        self.be.decide(c["gate_head"], obs)
        with self.lock:
            c["gate_done"] += 1
            self.gate_decisions += 1
            if all(x["gate_done"] >= self.a.gate_decisions for x in self.cur["cands"]):
                self.swap_ready = (self.cur["cands"][0], self.cur["arrival"])
                self.cur = None

    def take_swap(self):
        with self.lock:
            s, self.swap_ready = self.swap_ready, None
            return s


# ---------------------------------------------------------------------------------------- the run
def run(args) -> dict:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    plan = None if args.fake else json.loads(Path(args.plan).read_text())
    if not args.fake:
        busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                       text=True).strip()
        if busy:
            raise SystemExit("Other GPU processes are running (stop PEAR / evaluations on this box first):\n" + busy)
    torch.set_num_threads(os.cpu_count() if args.mode == "unscheduled_cpu" else 4)
    be = Backend(plan, args.fake, args.fake_encode_ms, args.fake_update_ms)
    rounds = Rounds(be, args, out)
    period, deadline = args.period_ms / 1000, args.deadline_ms / 1000

    # teacher arrivals: measured PEAR latencies replayed (scaled by --arrival-scale)
    if args.fake:
        delays = [4.0, 6.0, 5.0] * 20
    else:
        trace = json.loads(Path(plan["teacher_latency_trace"]).read_text())
        delays = [s["teacher_latency_ms"] / 1000 for s in trace["steps"] if s["owner"] == "teacher"]
    delays = [d * args.arrival_scale for d in delays]

    # ---- warm-up: measure each op type (also seeds the scheduler's runtime profile)
    from edge_scheduler.budgets import TokenBucket
    from edge_scheduler.config import ResourceGateConfig
    from edge_scheduler.profiles import RuntimeProfile
    from edge_scheduler.resource_gate import CircuitBreaker, ResourceGate
    from edge_scheduler.types import GpuOp, HardwareSnapshot, OpKind, ProfileKey
    keys = dict(train=ProfileKey("train_step", "head", "forward_kl", 16),
                publish=ProfileKey("promotion", "publish"), gate=ProfileKey("probe", "gate_decision", "-", 1),
                swap=ProfileKey("promotion", "swap"))
    kinds = dict(train=OpKind.TRAIN_STEP, publish=OpKind.PROMOTION, gate=OpKind.PROBE, swap=OpKind.PROMOTION)
    profile = RuntimeProfile(quantile_q=0.99, safety_multiplier=args.safety, min_samples=10)
    warm = {k: [] for k in ("live", "train", "publish", "gate", "swap")}
    probe = be.new_candidate(999)
    for i in range(args.warmup):
        t = time.perf_counter(); be.decide(be.active, be.obs[i % len(be.obs)]); warm["live"].append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter(); be.train_chunk(probe, args.chunk_updates); warm["train"].append((time.perf_counter() - t) * 1e3)
    for i in range(12):
        t = time.perf_counter(); be.publish(probe, out / "warm.pt", 0); warm["publish"].append((time.perf_counter() - t) * 1e3)
        gh = be.load_published(probe)
        t = time.perf_counter(); be.decide(gh, be.gate_obs[i % len(be.gate_obs)]); warm["gate"].append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter(); be.load_published(probe); warm["swap"].append((time.perf_counter() - t) * 1e3)
    for k in ("train", "publish", "gate", "swap"):
        for v in warm[k]:
            profile.record(keys[k], v)
    del probe
    (out / "warm.pt").unlink(missing_ok=True)
    if not args.fake:
        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()

    cfg = ResourceGateConfig(train_gpu_ms_per_minute=args.budget_ms_per_min, min_profile_samples=10)
    budget = TokenBucket(args.budget_ms_per_min, capacity_ms=args.budget_burst_ms,
                         max_debt_ms=cfg.max_budget_debt_ms, start_ns=mono_ns())
    gate = ResourceGate(cfg, args.guard_ms, profile, budget, CircuitBreaker())
    denials: dict[str, int] = {}
    bound_violations = 0

    tel = Telemetry(enabled=not args.fake)
    stop = threading.Event()
    errors: list[str] = []

    def background():
        """Unscheduled modes: run every op as soon as it exists, no admission control."""
        try:
            while not stop.is_set():
                if args.mode == "unscheduled_cpu":
                    with rounds.lock:
                        arrival = rounds.queue.popleft() if (rounds.queue and rounds.cur is None
                                                             and rounds.swap_ready is None) else None
                    if arrival is not None:
                        for c in range(args.candidates):
                            h = be.cpu_fit(args.round_updates)
                            cand = dict(head=h, published=None, gate_done=0, updates=args.round_updates)
                            with rounds.lock:
                                rounds.updates += args.round_updates
                            rounds._publish(cand, c)
                            with rounds.lock:
                                rounds.cur = rounds.cur or dict(arrival=arrival, cands=[])
                                rounds.cur["cands"].append(cand)
                        continue
                op = rounds.next_op()
                if op is None:
                    time.sleep(0.002)
                    continue
                op[1]()
        except Exception as exc:  # surface background failures in the report
            errors.append(f"{type(exc).__name__}: {exc}")

    bg = None
    if args.mode in ("unscheduled", "unscheduled_cpu"):
        bg = threading.Thread(target=background, daemon=True)
        bg.start()

    # ---- timed live loop
    t0 = time.monotonic() + 0.5
    arrivals = list(np.cumsum(delays) + t0)
    ai = 0
    resp, infer, late, swaps, misses = [], [], [], [], 0
    learn_lat = []
    k = 0
    end = t0 + args.seconds
    while True:
        release = t0 + k * period
        if release >= end:
            break
        # owner phase until the release: scheduled mode runs admitted ops, others just wait
        while True:
            now = time.monotonic()
            while ai < len(arrivals) and arrivals[ai] <= now:
                if args.mode != "solo":
                    rounds.arrive(arrivals[ai])
                ai += 1
            if now >= release:
                break
            if args.mode != "scheduled":
                time.sleep(min(release - now, 0.002))
                continue
            op = rounds.next_op()
            if op is None:
                time.sleep(min(release - now, 0.002))
                continue
            kind, fn = op
            snap = HardwareSnapshot(monotonic_ns=mono_ns(), next_inference_release_ns=int(release * 1e9),
                                    gpu_busy=False, ready_inference_count=0,
                                    memory_available_bytes=None if args.fake else torch.cuda.mem_get_info()[0],
                                    memory_used_bytes=None, temperature_c=None, power_mw=None, telemetry_valid=True)
            dec = gate.admit_atomic_step(GpuOp(kinds[kind], keys[kind], charge_budget=kind in ("train", "gate")), snap)
            if not dec.admitted:
                denials[dec.reason.split(":")[0]] = denials.get(dec.reason.split(":")[0], 0) + 1
                time.sleep(min(max(release - time.monotonic(), 0), 0.002))
                if dec.reason.startswith("insufficient_slack") or dec.reason.startswith("budget"):
                    time.sleep(max(release - time.monotonic(), 0))   # nothing else fits before the release
                continue
            rsv = budget.reserve(dec.reserved_runtime_ms, mono_ns()) if kind in ("train", "gate") else None
            t = time.perf_counter()
            fn()
            ms = (time.perf_counter() - t) * 1e3
            profile.record(keys[kind], ms)
            if rsv is not None:
                budget.reconcile(rsv, ms, mono_ns())
            if ms > dec.reserved_runtime_ms:
                bound_violations += 1
        # ---- live decision
        start = time.monotonic()
        t = time.perf_counter()
        be.decide(be.active, be.obs[k % len(be.obs)])
        inf_ms = (time.perf_counter() - t) * 1e3
        done = time.monotonic()
        r_ms = (done - release) * 1e3
        resp.append(r_ms); infer.append(inf_ms); late.append((start - release) * 1e3)
        if done - release > deadline:
            misses += 1
            if args.mode == "scheduled":
                gate.breaker.trip("deadline_miss", mono_ns(), int(5e9))
        # ---- swap right after a live decision (scheduled: only if admitted)
        sw = rounds.swap_ready
        if sw is not None:
            ok = True
            if args.mode == "scheduled":
                snap = HardwareSnapshot(monotonic_ns=mono_ns(), next_inference_release_ns=int((t0 + (k + 1) * period) * 1e9),
                                        gpu_busy=False, ready_inference_count=0, memory_available_bytes=None,
                                        memory_used_bytes=None, temperature_c=None, power_mw=None, telemetry_valid=True)
                ok = gate.admit_atomic_step(GpuOp(kinds["swap"], keys["swap"], charge_budget=False), snap).admitted
            if ok:
                cand, arrival = rounds.take_swap()
                t = time.perf_counter()
                be.active = be.load_published(cand)   # reload the published file, as in Phase 4
                swaps.append((time.perf_counter() - t) * 1e3)
                rounds.version += 1
                learn_lat.append(time.monotonic() - arrival)
        k += 1
    stop.set()
    if bg is not None:
        bg.join(timeout=30)
    t_end = time.monotonic()
    tel.close()
    hours = (t_end - t0) / 3600
    res = dict(
        mode=args.mode, seconds=args.seconds, period_ms=args.period_ms, deadline_ms=args.deadline_ms,
        fake=args.fake, decisions=len(resp), deadline_misses=misses, miss_fraction=misses / max(len(resp), 1),
        decision_response_ms=stats_ms(resp), inference_only_ms=stats_ms(infer), start_lateness_ms=stats_ms(late),
        warmup_ms={k: stats_ms(v) for k, v in warm.items()},
        swaps=len(swaps), swap_ms=stats_ms(swaps),
        rounds_completed=len(learn_lat), round_latency_s=dict(p50=q(learn_lat, 50), max=None if not learn_lat else max(learn_lat)),
        updates=rounds.updates, updates_per_hour=rounds.updates / hours if hours else None,
        gate_decisions=rounds.gate_decisions, gate_decisions_per_hour=rounds.gate_decisions / hours if hours else None,
        teacher_arrivals=ai, dropped_arrivals=rounds.dropped_arrivals,
        scheduler=dict(admissions=gate.admissions, denials=denials, bound_violations=bound_violations,
                       budget_ms_per_min=args.budget_ms_per_min, guard_ms=args.guard_ms,
                       breaker_trips=len(gate.breaker.trips)) if args.mode == "scheduled" else None,
        background_errors=errors,
        workload=dict(candidates=args.candidates, round_updates=args.round_updates, chunk_updates=args.chunk_updates,
                      gate_decisions_per_candidate=args.gate_decisions, arrival_scale=args.arrival_scale),
        telemetry=tel.summary(t0, t_end),
        limitations="archived observations (no live physics or rendering); gate load = encoder+head decisions "
                    "without gate-episode physics; PEAR arrivals replayed from a measured latency trace",
    )
    if not args.fake:
        res["torch_peak_allocated_mb_above_inference"] = (torch.cuda.max_memory_allocated() - base_alloc) / 2**20
        res["torch_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    tm = res["telemetry"]
    if "energy_j" in tm and resp:
        res["energy_j_per_decision_total"] = tm["energy_j"] / len(resp)
    (out / "stress.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("mode", "decisions", "deadline_misses", "decision_response_ms",
                                         "updates", "gate_decisions", "swaps")}, indent=1))
    return res


def summarize(dirs, out: Path):
    rows = [json.loads((Path(d) / "stress.json").read_text()) for d in dirs]
    solo = next((r for r in rows if r["mode"] == "solo"), None)
    p_solo = (solo or {}).get("telemetry", {}).get("power_w_avg")
    lines = ["| mode | decisions | misses (>%d ms) | response p50 / p99 / max ms | slowdown p99 vs solo | swaps (p50 ms) | "
             "updates/h | gate decisions/h | rounds done | power W avg | J per decision | J per update above solo | GPU MiB max | CPU load avg |"
             % rows[0]["deadline_ms"], "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    s99 = (solo or {}).get("decision_response_ms", {}).get("p99")
    f = lambda v, n=1: "—" if v is None else f"{v:.{n}f}"
    for r in rows:
        d, t = r["decision_response_ms"], r["telemetry"]
        extra = None
        if p_solo is not None and t.get("power_w_avg") is not None and r["updates"]:
            extra = (t["power_w_avg"] - p_solo) * t.get("energy_window_s", r["seconds"]) / r["updates"]
        lines.append(f"| {r['mode']} | {r['decisions']} | {r['deadline_misses']} ({100 * r['miss_fraction']:.1f}%) | "
                     f"{f(d['p50'])} / {f(d['p99'])} / {f(d['max'])} | {f(d['p99'] / s99 if s99 else None, 2)}× | "
                     f"{r['swaps']} ({f(r['swap_ms']['p50'])}) | {f(r['updates_per_hour'], 0)} | {f(r['gate_decisions_per_hour'], 0)} | "
                     f"{r['rounds_completed']} | {f(t.get('power_w_avg'))} | {f(r.get('energy_j_per_decision_total'), 2)} | "
                     f"{f(extra, 3)} | {f(t.get('gpu_mem_used_mib_max'), 0)} | {f(t.get('cpu_load_avg'), 2)} |")
    out.mkdir(parents=True, exist_ok=True)
    (out / "stress.md").write_text("\n".join(lines) + "\n")
    (out / "stress_summary.json").write_text(json.dumps(rows, indent=2))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan")
    ap.add_argument("--mode", choices=("solo", "scheduled", "unscheduled", "unscheduled_cpu"), default="scheduled")
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--output", required=True)
    ap.add_argument("--period-ms", type=float, default=800.0, help="decision period (one macro); 100 = worst-case 10 Hz")
    ap.add_argument("--deadline-ms", type=float, default=100.0)
    ap.add_argument("--candidates", type=int, default=2)
    ap.add_argument("--round-updates", type=int, default=400)
    ap.add_argument("--chunk-updates", type=int, default=10)
    ap.add_argument("--gate-decisions", type=int, default=280, help="per candidate: 20 episodes x ~14 decisions")
    ap.add_argument("--arrival-scale", type=float, default=1.0, help="<1 compresses replayed PEAR latencies")
    ap.add_argument("--budget-ms-per-min", type=float, default=45_000.0, help="GPU ms per minute for learning+gate")
    ap.add_argument("--budget-burst-ms", type=float, default=2_000.0)
    ap.add_argument("--guard-ms", type=float, default=10.0)
    ap.add_argument("--safety", type=float, default=1.3, help="upper bound = p99 x safety")
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--fake", action="store_true", help="CPU logic test with sleeps; not a measurement")
    ap.add_argument("--fake-encode-ms", type=float, default=75.0)
    ap.add_argument("--fake-update-ms", type=float, default=1.2)
    ap.add_argument("--summarize", nargs="+")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize, Path(a.output))
        return
    if not a.fake and not a.plan:
        ap.error("--plan is required unless --fake")
    run(a)


if __name__ == "__main__":
    main()
