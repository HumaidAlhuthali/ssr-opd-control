#!/usr/bin/env python3
"""Run the real continual-OPD loop for the poster session and stream it to the live dashboard.

    source live_demo/env.sh
    python live_demo/live_loop.py --config live_demo/live_config.json            # the 120-minute session
    python live_demo/live_loop.py --config live_demo/live_config.json --resume   # after a crash: continue
    python live_demo/live_loop.py --dry-run                                      # no GPU/PEAR: fake steps, ~8 min

It runs the 12-02 round (docs/full-system-4090.md section 5.1) with the same scripts and arguments, and adds
what a live session needs. See live_demo/SETUP_LIVE_RUN.md for the full picture.

- Practice: the deployed head keeps practicing on TRAIN starts 2-9. That is the student's regular inference.
- Rounds:
  1. tier the latest practice batch;
  2. ask PEAR for single-step labels (waited for) and teacher demos (asynchronous: a demo joins the pool of
     whichever round finishes after it);
  3. merge the pool, keeping demos >= 75%;
  4. fit the candidates;
  5. gate on 10-29;
  6. on a deploy, swap and run the report test on 30-49.
- Events: everything is reported to the dashboard by watching the files the scripts already write:
  turn-*/action.json, summary.json, started.json/http.json, fit.json, gate.json.

Python standard library only; the steps themselves run as subprocesses with the student environment's Python.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import random
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from live_demo import hooks  # noqa: E402
from live_demo.telemetry import Telemetry  # noqa: E402

DEFAULTS = {
    "python": ".venv/bin/python",                 # the env that ran P0 / Phase 3-5 evaluations on the 4090
    "pythonpath": "src:scripts:.:experiments/real",
    "run_dir": "runs/live_demo_run",
    "eval_template": "runs/live/eval-template.json",
    "demo_template": "runs/live/demo-template.json",
    "corr_template": "runs/live/corr-template.json",
    "ready_json": "runs/live/ready.json",
    "warm_head": "docs/assets/multi-budget-opd/warm/22b-forward_kl.pt",
    "warm_features": "docs/assets/multi-budget-opd/warm/22b-forward_kl-features.pt",
    "warm_demo_states": 18,
    "baseline_gate_dir": "runs/live/eval/gate-r0/warm18",   # warm18 on 10-29 (5/20), from the P0 reproduction check
    "baseline_gate_succ": 5,
    "baseline_report_succ": 5,                    # warm18 on 30-49
    "task_id": 1,
    "task_name": "LIBERO Object1",
    "practice_starts": "2-9",
    "gate_starts": "10-29",
    "report_starts": "30-49",
    "candidates": ["fresh_u400_s7", "fresh_u1600_s7"],
    "margin": 2,
    "max_demos_round1": 3,
    "max_demos": 2,
    "demo_share": 0.75,
    "demos_in_flight": 1,                         # teacher demos running at once (each is ~10-27 PEAR calls)
    "demo_retry_same_start": True,                # as in 12-02: a start whose demo failed can be demoed again
    "labels_in_flight": 2,                        # correction jobs at once; + demos_in_flight <= PEAR max_num_seqs
    "label_timeout_s": 900,
    "max_evals": 2,                               # GPU evaluation processes at once (rehearsal: 3 spiked p99 to 180 ms)
    "practice_continuous": True,
    "practice_batch_size": None,                  # starts per practice batch; None = every start in practice_starts.
                                                  # With a large pool (new layouts, SETUP §5b) set 8: each batch takes
                                                  # the next 8 unseen starts, so every round brings new failures to ask
                                                  # about and new starts for teacher demos
    "fresh_starts": None,                         # layouts file for starts >= 1000 (scripts/make_fresh_starts.py);
                                                  # practice and demos only, gate/report never use it
    "demo_native_steps": 336,                     # teacher demos may run 20% past the 280-step student limit
    "demo_max_macros": 30,                        # teacher turns per demo, at least this (336 steps is ~24 turns)
    "demo_episode_wall_s": 2880,                  # teacher-demo time limits, applied over demo_template (the larger
    "demo_wall_s": 3180,                          # value wins); sized for 336 steps at L40S speed
    "practice_keep_batches": 3,                   # prune older practice/b* folders to avoid ~39 GB/hr disk growth (0 = keep all)
    "min_round_s": 480,
    "stop_after_steady_rounds": 3,                # end the session once the page's steady-state rule has held for MORE
                                                  # than this many rounds in a row (i.e. 4 steady rounds)
    "max_minutes": 120,                           # safety cap in minutes (None = no time limit; --minutes overrides)
    "chart_min": 120,                             # the page's time axis at the start only; it stretches if the run is longer
    "no_new_round_if_left_min": 12,               # only used with max_minutes
    "pear_models_url": "http://127.0.0.1:8000/v1/models",
    "pear_model": "pear-27b-nvfp4-550e58fc-low",
    "steady": hooks.STEADY,
    "student_machine": "RTX 4090",
    "teacher_machine": "L40S",
}


def parse_starts(s: str) -> list[int]:
    out = []
    for part in str(s).split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def jload(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:                                  # noqa: BLE001 - half-written file: try again later
        return default


def jsave(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, p)


# ---------------------------------------------------------------------------------------------- processes
class Steps:
    """Builds and runs the pipeline's commands. In --dry-run the heavy scripts are replaced by fake_steps.py,
    which writes the same files with the same layout (make_plan.py and gate_decide.py stay real)."""

    REAL_IN_DRY_RUN = {"make_plan.py", "gate_decide.py"}

    def __init__(self, cfg: dict, logs: Path, dry: bool):
        self.cfg, self.logs, self.dry = cfg, logs, dry
        self.procs: set[subprocess.Popen] = set()
        self.lock = threading.Lock()
        self.env = dict(os.environ, PYTHONPATH=cfg["pythonpath"])
        self.env.pop("LIVE_DEMO_URL", None)            # children never talk to the dashboard directly

    def argv(self, script: str, *args) -> list[str]:
        name = Path(script).name
        if self.dry and name not in self.REAL_IN_DRY_RUN:
            return [sys.executable, str(ROOT / "live_demo" / "fake_steps.py"), name, *map(str, args)]
        py = sys.executable if (self.dry or name in self.REAL_IN_DRY_RUN) else self.cfg["python"]
        return [py, script, *map(str, args)]

    def start(self, label: str, script: str, *args) -> subprocess.Popen:
        log = open(self.logs / f"{label}.log", "ab")
        p = subprocess.Popen(self.argv(script, *args), cwd=ROOT, env=self.env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        with self.lock:
            self.procs.add(p)
        return p

    def done(self, p: subprocess.Popen) -> None:
        with self.lock:
            self.procs.discard(p)

    def run(self, label: str, script: str, *args, timeout: float | None = None) -> int:
        p = self.start(label, script, *args)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.kill(p)
            return -9
        finally:
            self.done(p)

    @staticmethod
    def kill(p: subprocess.Popen) -> None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except Exception:                              # noqa: BLE001
            pass

    def kill_all(self) -> None:
        with self.lock:
            for p in list(self.procs):
                self.kill(p)


class Slots:
    """GPU evaluation slots. Tests (gate, report, encode) go first; practice only takes a free slot."""

    def __init__(self, n: int):
        self.n, self.used, self.waiting_hi = n, 0, 0
        self.cv = threading.Condition()

    def acquire(self, hi: bool, stop: threading.Event) -> bool:
        with self.cv:
            if hi:
                self.waiting_hi += 1
            try:
                while self.used >= self.n or (not hi and self.waiting_hi > 0):
                    if stop.is_set():
                        return False
                    self.cv.wait(0.5)
                self.used += 1
                return True
            finally:
                if hi:
                    self.waiting_hi -= 1

    def release(self) -> None:
        with self.cv:
            self.used -= 1
            self.cv.notify_all()


# ---------------------------------------------------------------------------------------------- watchers
class EvalWatch:
    """Turns one `simple_vlm_experiment.py evaluate` output folder into episode, inference and video events."""

    def __init__(self, tel, out: Path, kind: str, rnd: int, model: str, video_ids=(), on_end=None):
        self.tel, self.out, self.kind, self.rnd, self.model = tel, Path(out), kind, rnd, model
        self.video_ids, self.on_end = set(video_ids), on_end
        self.cases: dict[Path, dict] = {}
        self.results: list[dict] = []
        self.videos_pending: dict[Path, list] = {}

    def poll(self, final: bool = False) -> None:
        if not self.out.exists():
            return
        for d in sorted(self.out.glob("*/*/")):
            if not d.is_dir() or not d.name.startswith("object"):
                continue
            c = self.cases.get(d)
            if c is None:
                try:
                    sid = int(d.name.rsplit("-s", 1)[1])
                except (IndexError, ValueError):
                    continue
                c = self.cases[d] = {"id": f"{self.kind}:{d.resolve()}", "start": sid,     # unique across rounds
                                     "next": 0, "ended": False}
                self.tel.emit("episode", t=d.stat().st_mtime, phase="start", id=c["id"], kind=self.kind,
                              start_id=sid, round=self.rnd, model=self.model)
            if c["ended"]:
                continue
            while True:                                # every finished forward pass -> one timed inference
                a = d / f"turn-{c['next']:03d}" / "action.json"
                if not a.exists():
                    break
                rec = jload(a)
                if rec is None:
                    break
                self.tel.decision(float(rec.get("inference_seconds", 0)) * 1000.0)
                c["next"] += 1
            s = jload(d / "summary.json") if (d / "summary.json").exists() else None
            if s is not None:
                c["ended"] = True
                ok = bool(s.get("success"))
                res = {"start": c["start"], "success": ok, "steps": len(s.get("trace") or []) or c["next"],
                       "dir": str(d)}
                self.results.append(res)
                self.tel.emit("episode", phase="end", id=c["id"], kind=self.kind, start_id=c["start"],
                              round=self.rnd, model=self.model, success=ok, student_steps=res["steps"],
                              native_steps=s.get("native_steps"))
                if c["start"] in self.video_ids:
                    self.videos_pending[d / f"trial-{c['start']}.mp4"] = [-1, 0.0, res]
                if self.on_end:
                    self.on_end(res)
        for path, st in list(self.videos_pending.items()):   # upload once the file stops growing
            size = path.stat().st_size if path.exists() else -1
            if size > 0 and (size == st[0] and time.time() - st[1] >= 2.0 or final):
                r = st[2]
                self.tel.video(path, round=self.rnd, kind=self.kind, start_id=r["start"], success=r["success"],
                               model=self.model)
                del self.videos_pending[path]
            elif size != st[0]:
                st[0], st[1] = size, time.time()


class TeacherWatch:
    """Turns a correction or demo job folder into teacher-call events (started.json -> start, http.json -> end)."""

    def __init__(self, tel, out: Path, kind: str, rnd: int):
        self.tel, self.out, self.kind, self.rnd = tel, Path(out), kind, rnd
        self.seen_start: set[Path] = set()
        self.seen_end: set[Path] = set()
        self.calls_ok = 0

    def poll(self) -> None:
        if not self.out.exists():
            return
        for f in self.out.rglob("started.json"):
            d = f.parent
            if d not in self.seen_start:
                s = jload(f)
                if s is None:
                    continue
                self.seen_start.add(d)
                self.tel.emit("teacher", t=s.get("started_epoch"), phase="start", id=f"{self.kind}:{d}",
                              kind=self.kind, round=self.rnd)
            if d not in self.seen_end and (d / "http.json").exists():
                h, s = jload(d / "http.json"), jload(f) or {}
                if h is None:
                    continue
                self.seen_end.add(d)
                ok = h.get("status_code") == 200
                self.calls_ok += ok
                t_end = (s.get("started_epoch") or time.time()) + float(h.get("elapsed_seconds") or 0)
                self.tel.emit("teacher", t=t_end, phase="end", id=f"{self.kind}:{d}", kind=self.kind,
                              round=self.rnd, ok=ok, server_s=h.get("elapsed_seconds"))

    @property
    def calls(self) -> int:
        return len(self.seen_start)


# ---------------------------------------------------------------------------------------------- the loop
class LiveLoop:
    def __init__(self, cfg: dict, dry: bool, resume: bool):
        self.cfg, self.dry, self.resume = cfg, dry, resume
        self.rd = ROOT / cfg["run_dir"]
        self.logs = self.rd / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.steps = Steps(cfg, self.logs, dry)
        self.slots = Slots(int(cfg["max_evals"]))
        self.stop = threading.Event()
        self.tel = Telemetry(src="rtx4090", spool=self.rd / "spool-rtx4090.jsonl")
        self.state_path = self.rd / "state.json"
        self.lock = threading.RLock()
        self.batches: list[dict] = []                  # finished practice batches
        self.active_batch_dir: str | None = None       # practice batch currently pinned by tier/label
        self.demo_jobs: list[dict] = []                # async teacher demos
        self.practice_video_round = 0
        self.threads: list[threading.Thread] = []
        self.started = time.time()

    # ------------------------------------------------------------------ state
    def load_state(self) -> dict:
        st = jload(self.state_path)
        if self.resume and st:
            return st
        if self.state_path.exists() and not self.resume:
            raise SystemExit(f"{self.state_path} exists: pass --resume to continue that run, or use a new run_dir")
        c = self.cfg
        return {"round": 0, "t0": time.time(), "deployed": str((ROOT / c["warm_head"]).resolve()),
                "deployed_name": "warm18", "pool": str((ROOT / c["warm_features"]).resolve()),
                "pool_states": c["warm_demo_states"], "pool_demo_states": c["warm_demo_states"],
                "pool_corrections": 0, "gate_dir": str((ROOT / c["baseline_gate_dir"]).resolve()),
                "gate_successes": c["baseline_gate_succ"], "report_successes": c["baseline_report_succ"],
                "tau_fixed": None, "labelled": [], "demos_merged": [], "round_times": [], "reported": "warm18",
                "page_succ": c["baseline_gate_succ"] + c["baseline_report_succ"], "history": [],
                "demoed": []}

    def save_state(self) -> None:
        with self.lock:
            jsave(self.state_path, self.st)

    def note(self, text: str, level: str = "warn") -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {level}: {text}", flush=True)
        self.tel.emit("note", text=text, level=level)

    # ------------------------------------------------------------------ evaluations
    def evaluate(self, label: str, head: str, arm: str, starts: str, out: Path, kind: str, rnd: int, model: str,
                 video_ids=(), hi: bool = True, on_end=None) -> list[dict] | None:
        """make_plan + evaluate in one GPU slot, watched. Returns per-episode results, or None if it failed."""
        plan = self.rd / "plans" / f"{label}.json"
        if self.steps.run(f"{label}-plan", "experiments/real/make_plan.py", "--template", self.cfg["eval_template"],
                          "--arm", f"{arm}={head}", "--task", self.cfg["task_id"], "--starts", starts,
                          "--out", plan) != 0:
            self.note(f"make_plan failed for {label} (see {self.logs}/{label}-plan.log)", "error")
            return None
        p = jload(plan)
        p["video_trial_ids"] = sorted(video_ids)
        p["archive_observations"] = (kind == "practice")
        if kind == "practice" and self.cfg.get("fresh_starts"):
            p["fresh_starts"] = str((ROOT / self.cfg["fresh_starts"]).resolve())
        jsave(plan, p)
        if not self.slots.acquire(hi, self.stop):
            return None
        try:
            w = EvalWatch(self.tel, out, kind, rnd, model, video_ids, on_end)
            proc = self.steps.start(label, "scripts/simple_vlm_experiment.py", "evaluate", "--plan", plan,
                                    "--output", out)
            while proc.poll() is None:
                w.poll()
                if self.stop.is_set():
                    self.steps.kill(proc)
                time.sleep(0.5)
            self.steps.done(proc)
            w.poll()
            t_end = time.time()
            while w.videos_pending and time.time() - t_end < 6:
                time.sleep(1)
                w.poll()
            w.poll(final=True)
            if proc.returncode != 0:
                if not self.stop.is_set():          # jobs stopped at the end of the session are not failures
                    self.note(f"{label}: evaluate exited {proc.returncode} (see {self.logs}/{label}.log)", "error")
                return None
            return w.results
        finally:
            self.slots.release()

    def prune_practice_batches(self) -> None:
        keep = int(self.cfg.get("practice_keep_batches", 0) or 0)
        if keep <= 0:
            return
        to_delete: list[Path] = []
        with self.lock:
            if len(self.batches) <= keep:
                return
            protected = {b["dir"] for b in self.batches[-keep:]}
            if self.active_batch_dir:
                protected.add(self.active_batch_dir)
            kept = []
            for b in self.batches:
                if b["dir"] in protected:
                    kept.append(b)
                else:
                    to_delete.append(Path(b["dir"]).parent)
            self.batches = kept
        for d in to_delete:
            shutil.rmtree(d, ignore_errors=True)

    def practice_loop(self) -> None:
        pdir = self.rd / "practice"
        existing = [int(p.name[1:]) for p in pdir.glob("b*") if p.name[1:].isdigit()] if pdir.exists() else []
        n = max(existing, default=0)
        pool = parse_starts(self.cfg["practice_starts"])
        size = min(int(self.cfg.get("practice_batch_size") or len(pool)), len(pool))
        order = pool if size == len(pool) else random.Random(0).sample(pool, len(pool))   # fixed, reproducible order
        cursor = 0
        while not self.stop.is_set():
            with self.lock:
                head, name, rnd = self.st["deployed"], self.st["deployed_name"], max(1, self.st["round"])
                have = any(b["head"] == head for b in self.batches)
            if have and not self.cfg["practice_continuous"]:
                time.sleep(2)
                continue
            n += 1
            if size == len(pool):
                starts = pool
            else:                                      # the next `size` starts of the pool, wrapping around
                starts = [order[(cursor + i) % len(order)] for i in range(size)]
                cursor = (cursor + size) % len(order)
            video = []
            if self.practice_video_round < rnd:            # one practice clip per round, a different start each time
                video = [starts[rnd % len(starts)]]
                self.practice_video_round = rnd
            t0 = time.time()
            res = self.evaluate(f"practice-b{n:03d}", head, "cur", ",".join(map(str, starts)),
                                self.rd / "practice" / f"b{n:03d}", "practice", rnd, name, video, hi=False)
            if res is None:
                if not self.stop.is_set():
                    time.sleep(10)
                continue
            with self.lock:
                self.batches.append({"n": n, "head": head, "dir": str(self.rd / "practice" / f"b{n:03d}" / "cur"),
                                     "success": sum(r["success"] for r in res), "episodes": len(res),
                                     "size": len(starts),
                                     "steps": sum(r["steps"] for r in res), "t0": t0, "t1": time.time()})
            self.prune_practice_batches()

    def wait_batch(self, head: str) -> dict | None:
        """The latest finished practice batch of the deployed head (waits for one if there is none yet)."""
        while not self.stop.is_set():
            with self.lock:
                bs = [b for b in self.batches if b["head"] == head and b["episodes"] == b.get("size", b["episodes"])]
            if bs:
                return bs[-1]
            time.sleep(1)
        return None

    # ------------------------------------------------------------------ teacher
    def start_demo(self, rnd: int, trial: int) -> None:
        out = self.rd / f"r{rnd}" / "demos" / f"train{trial}"
        if out.exists():
            return
        plan = jload(ROOT / self.cfg["demo_template"])
        for k, ck in (("episode_wall_seconds", "demo_episode_wall_s"), ("wall_seconds", "demo_wall_s"),
                      ("max_macros", "demo_max_macros")):
            if self.cfg.get(ck):
                plan[k] = max(plan.get(k) or 0, type(self.cfg[ck])(self.cfg[ck]))
        if self.cfg.get("demo_native_steps"):
            plan["native_step_limit"] = int(self.cfg["demo_native_steps"])
        if trial >= 1000:
            plan["fresh_starts"] = str((ROOT / self.cfg["fresh_starts"]).resolve())
        plan["cases"] = [{"name": f"r{rnd}-demo-train{trial}", "task_id": self.cfg["task_id"], "trial_id": trial}]
        plan["server_ready"] = self.cfg["ready_json"]
        pp = self.rd / "plans" / f"r{rnd}-demo-train{trial}.json"
        jsave(pp, plan)
        job = {"round": rnd, "trial": trial, "out": out, "watch": TeacherWatch(self.tel, out, "demo_turn", rnd),
               "id": f"demo:r{rnd}-t{trial}", "t0": time.time(), "done": False, "merged": False, "success": False,
               "turns": 0, "proc": None}
        self.tel.emit("episode", phase="start", id=job["id"], kind="demo", start_id=trial, round=rnd, model="PEAR")
        job["proc"] = self.steps.start(f"r{rnd}-demo-train{trial}", "scripts/collect_pear_trajectories.py",
                                       "--plan", pp, "--output", out)
        with self.lock:
            self.demo_jobs.append(job)

    def demo_loop(self) -> None:
        """Polls running demos; launches queued ones when a slot frees up."""
        while not self.stop.is_set():
            with self.lock:
                jobs = [j for j in self.demo_jobs if not j["done"]]
            for j in jobs:
                j["watch"].poll()
                if j["proc"].poll() is not None:
                    self.steps.done(j["proc"])
                    j["watch"].poll()
                    cases = [d for d in j["out"].glob("*/") if (d / "summary.json").exists()]
                    s = jload(cases[0] / "summary.json", {}) if cases else {}
                    j["case_dir"] = str(cases[0]) if cases else None
                    j["turns"] = len(list(cases[0].glob("progress-*.json"))) if cases else 0
                    j["success"] = bool(s.get("success")) and bool(s.get("clean", True))
                    j["done"] = True
                    self.tel.emit("episode", phase="end", id=j["id"], kind="demo", start_id=j["trial"],
                                  round=j["round"], model="PEAR", success=j["success"], teacher_steps=j["turns"])
            time.sleep(1)

    def run_labels(self, rnd: int, corrections: list[dict], head: str) -> tuple[list[Path], list[list]]:
        """One simple_student_corrections.py per requested trajectory, a few at a time.
        Returns (feature_files, succeeded_turns) so failed jobs are retried in the next round."""
        outs, done, queue, running = [], [], list(enumerate(corrections)), []
        deadline = time.time() + float(self.cfg["label_timeout_s"])
        while (queue or running) and not self.stop.is_set():
            while queue and len(running) < int(self.cfg["labels_in_flight"]):
                i, c = queue.pop(0)
                plan = jload(ROOT / self.cfg["corr_template"])
                plan.update(task_id=self.cfg["task_id"], server_ready=self.cfg["ready_json"], wall_seconds=1800,
                            updates=50)
                plan["arms"] = [{"objective": "forward_kl", "checkpoint": head, "trajectory": c["trajectory"],
                                 "turns": c["turns"], "selection_rule": "laplace-tier-c", "target_samples": 2}]
                pp = self.rd / "plans" / f"r{rnd}-corr{i}.json"
                jsave(pp, plan)
                out = self.rd / f"r{rnd}" / f"corr{i}"
                p = self.steps.start(f"r{rnd}-corr{i}", "scripts/simple_student_corrections.py", "--plan", pp,
                                     "--output", out)
                running.append((p, TeacherWatch(self.tel, out, "label", rnd), out, c))
            for item in list(running):
                p, w, out, c = item
                w.poll()
                if p.poll() is not None:
                    self.steps.done(p)
                    w.poll()
                    running.remove(item)
                    f = out / "forward_kl" / "features.pt"
                    if p.returncode == 0 and f.exists():
                        outs.append(f)
                        done.extend([head, c["trial_id"], t] for t in c["turns"])
                    else:
                        self.note(f"round {rnd}: correction job {out.name} exited {p.returncode}")
                elif time.time() > deadline:
                    self.steps.kill(p)
            time.sleep(0.5)
        return outs, done

    # ------------------------------------------------------------------ one round
    def round(self, rnd: int) -> None:
        c, tel = self.cfg, self.tel
        rdir = self.rd / f"r{rnd}"
        rdir.mkdir(parents=True, exist_ok=True)
        with self.lock:
            st = dict(self.st)
        head, name = st["deployed"], st["deployed_name"]
        log = {"round": rnd, "start_unix": time.time()}
        with hooks.Round(tel, rnd) as R:
            batch = self.wait_batch(head)
            if batch is None:
                return
            log["train_student_successes"] = f"{batch['success']}/{batch['episodes']}"

            with self.lock:
                self.active_batch_dir = batch["dir"]
            try:
                # 1. which states to ask about
                episodes = sorted(str(d) for d in Path(batch["dir"]).glob("*/") if (d / "summary.json").exists())
                with tel.stage("tier", round=rnd) as S:
                    base = ["--head", head, "--features", st["pool"], "--episodes", *episodes,
                            "--pool-demo-states", st["pool_demo_states"], "--pool-corrections", st["pool_corrections"],
                            "--max-demos", c["max_demos_round1"] if rnd == 1 else c["max_demos"],
                            "--demo-share", c["demo_share"]]
                    if self.steps.run(f"r{rnd}-tier", "experiments/real/tier_requests.py", *base,
                                      "--out", rdir / "requests.json") != 0:
                        raise RuntimeError("tier_requests failed")
                    req = jload(rdir / "requests.json")
                    if st["tau_fixed"] is None:              # round 1's correction threshold stays fixed all session
                        with self.lock:
                            self.st["tau_fixed"] = st["tau_fixed"] = req["thresholds"]["tau_corr"]
                    self.steps.run(f"r{rnd}-tier-fixed", "experiments/real/tier_requests.py", *base,
                                   "--count-above", st["tau_fixed"], "--out", rdir / "requests-fixed.json")
                    fixed = (jload(rdir / "requests-fixed.json") or {}).get("fixed_threshold") or {}
                    done_turns = {tuple(x) for x in st["labelled"]}
                    corrections = []
                    for e in req.get("corrections", []):      # never ask twice about the same state of the same head
                        turns = [t for t in e["turns"] if (head, e["trial_id"], t) not in done_turns]
                        if turns:
                            corrections.append(dict(e, turns=turns))
                    # Demos run in the background, so only demos that already finished cleanly count toward the
                    # 75% demo share this round. Asking for more labels than that would only get them dropped at merge.
                    with self.lock:
                        busy = {j["trial"] for j in self.demo_jobs if not j["done"]}
                        clean = sum(1 for j in self.demo_jobs if j["done"] and not j["merged"] and j["success"])
                    d_now = st["pool_demo_states"] + 10 * clean
                    cap = max(0, int(d_now * (1 - c["demo_share"]) / c["demo_share"] + 1e-9) - st["pool_corrections"])
                    flat = sorted(((sc, e, t) for e in corrections for sc, t in zip(e.get("scores") or [0] * len(e["turns"]),
                                                                                   e["turns"])), key=lambda x: -x[0])[:cap]
                    keep = {}
                    for sc, e, t in flat:
                        k = keep.setdefault(e["trajectory"], dict(e, turns=[], scores=[]))
                        k["turns"].append(t)
                        k["scores"].append(sc)
                    corrections = list(keep.values())
                    skip = set(busy)
                    if not c.get("demo_retry_same_start", True):
                        skip |= {j["trial"] for j in self.demo_jobs} | set(st.get("demoed", []))
                    free = max(0, int(c["demos_in_flight"]) - len(busy))
                    demos = [d["trial_id"] for d in req.get("demos", []) if d["trial_id"] not in skip][:free]
                    S.result(demos=len(demos), labels=sum(len(e["turns"]) for e in corrections),
                             student_steps=batch["steps"], states=fixed.get("n_states"), flagged=fixed.get("above"),
                             tau=st["tau_fixed"])
                log.update(tier_note=f"{len(req.get('demos', []))} demo(s) requested, {len(demos)} started; "
                                     f"{sum(len(e['turns']) for e in corrections)} label(s)",
                           requests=str(rdir / "requests.json"))

                # 2. teacher: demos run in the background; labels are waited for
                for t in demos:
                    self.start_demo(rnd, t)
                    with self.lock:
                        self.st.setdefault("demoed", []).append(t)
                corr_files, labelled_done = self.run_labels(rnd, corrections, head) if corrections else ([], [])
                if labelled_done:
                    with self.lock:
                        self.st["labelled"] += labelled_done
            finally:
                with self.lock:
                    self.active_batch_dir = None

            # 3. encode demos that finished cleanly since the last merge
            with self.lock:
                ready = [j for j in self.demo_jobs if j["done"] and not j["merged"]]
            demo_feats = []
            good = [j for j in ready if j["success"] and j.get("case_dir")]
            if good:
                tpl = jload(ROOT / c["eval_template"])
                enc = {"model": tpl["model"], "device": tpl.get("device", "cuda"), "canonical_gripper_history": True,
                       "episodes": [{"path": j["case_dir"], "origin": "demonstration",
                                     "name": f"r{j['round']}-demo-train{j['trial']}", "require_clean_success": True}
                                    for j in good]}
                jsave(self.rd / "plans" / f"r{rnd}-encode.json", enc)
                if self.slots.acquire(True, self.stop):
                    try:
                        rc = self.steps.run(f"r{rnd}-encode", "scripts/simple_vlm_experiment.py", "encode", "--plan",
                                            self.rd / "plans" / f"r{rnd}-encode.json", "--output", rdir / "demo_enc")
                    finally:
                        self.slots.release()
                    if rc == 0:
                        demo_feats.append(rdir / "demo_enc" / "features.pt")
                    else:
                        self.note(f"round {rnd}: encoding {len(good)} demo(s) failed", "error")
            with self.lock:
                for j in ready:
                    j["merged"] = True
            teacher_turns = sum(j["turns"] for j in ready)
            log.update(demos_attempted=len(ready), demos_clean_succeeded=len(good),
                       demos=[{"trial_id": j["trial"], "round": j["round"], "success": j["success"],
                               "turns": j["turns"]} for j in ready],
                       corrections_attempted=len(corrections), correction_files=len(corr_files))

            # 4. merge; keep demonstrations >= demo_share by dropping the lowest-scored correction files
            pool = rdir / "pool.pt"
            info = None
            files = list(corr_files)
            order = sorted(range(len(corrections)), key=lambda i: -max(corrections[i].get("scores") or [0]))
            while True:
                if pool.exists():
                    pool.unlink()
                if self.steps.run(f"r{rnd}-merge", "experiments/real/merge_features.py", "--inputs", st["pool"],
                                  *demo_feats, *files, "--output", pool) != 0:
                    raise RuntimeError("merge_features failed")
                info = jload(Path(str(pool) + ".json"))
                if info["demo_share"] >= c["demo_share"] - 1e-9 or not files:
                    break
                drop = next((rdir / f"corr{i}" / "forward_kl" / "features.pt" for i in reversed(order)
                             if rdir / f"corr{i}" / "forward_kl" / "features.pt" in files), files[-1])
                files.remove(drop)
                self.note(f"round {rnd}: dropped {drop.parent.parent.name} to keep demos >= {c['demo_share']:.0%}",
                          "info")
            changed = info["states"] > st["pool_states"]
            log.update(pool_states=info["states"], pool_demo_states=info["demonstration"],
                       pool_corrections=info["correction"], demo_share=info["demo_share"])
            # the merged pool is kept whatever the gate decides (12-02 rule: the data is good even if this round's
            # fit was not). Saved now, so a crash later in the round cannot leave the state on an older pool.
            with self.lock:
                self.st.update(pool=str(pool.resolve()), pool_states=info["states"],
                               pool_demo_states=info["demonstration"], pool_corrections=info["correction"])
            self.save_state()

            deployed = False
            if not changed:
                tel.skip("train", "no new labels", round=rnd,
                         detail="the pool did not grow, so new fits would repeat the last ones")
                tel.skip("gate", "nothing to test", round=rnd)
            else:
                # 5. fit candidates (CPU), loss curve from fit.json
                for cand in c["candidates"]:
                    arm = jload(ROOT / "experiments/real/arms/live" / f"{cand}.json")
                    with tel.stage("train", round=rnd, candidate=cand, steps=arm["max_updates"],
                                   pool_states=info["states"]) as S:
                        rc = self.steps.run(f"r{rnd}-fit-{cand}", "experiments/real/fit_arm.py", "--features", pool,
                                            "--arm", f"experiments/real/arms/live/{cand}.json",
                                            "--output", rdir / "cand" / cand)
                        fit = jload(rdir / "cand" / cand / "fit.json") or {}
                        for u, loss in fit.get("loss_curve") or []:
                            S.progress(step=u, loss=loss)
                        S.result(ok=rc == 0, fit_seconds=fit.get("seconds"))
                cands = [x for x in c["candidates"] if (rdir / "cand" / x / "head.pt").exists()]

                # 6. closed-loop gate on 10-29, one process per candidate
                with tel.stage("gate", round=rnd, candidates=cands) as S:
                    res = {}

                    def gate_one(cand):
                        res[cand] = self.evaluate(f"r{rnd}-gate-{cand}", str((rdir / "cand" / cand / "head.pt").resolve()),
                                                  cand, c["gate_starts"], rdir / "gate" / cand, "gate", rnd,
                                                  f"R{rnd} {cand}")

                    ts = [threading.Thread(target=gate_one, args=(x,), daemon=True) for x in cands]
                    for t in ts:
                        t.start()
                    for t in ts:
                        t.join()
                    ok = [x for x in cands if res.get(x) is not None]
                    if not ok:
                        raise RuntimeError("every gate evaluation failed")
                    self.steps.run(f"r{rnd}-gate-decide", "experiments/real/gate_decide.py", "--current", st["gate_dir"],
                                   "--candidates", *[rdir / "gate" / x / x for x in ok], "--margin", c["margin"],
                                   "--out", rdir / "gate.json")
                    g = jload(rdir / "gate.json")
                    chosen = Path(g["chosen"]).name if g.get("deploy") else None
                    S.result(results=[{"candidate": Path(r["candidate"]).name, "succ": r["successes"],
                                       "n": r.get("starts", 20)} for r in g["candidates"]],
                             current={"succ": st["gate_successes"], "n": 20}, margin=c["margin"], deployed=chosen)
                log["gate"] = g

                # 7. deploy: point the student at the new head, then report on 30-49
                if chosen:
                    deployed = True
                    new = str((rdir / "cand" / chosen / "head.pt").resolve())
                    gs = next(r["successes"] for r in g["candidates"] if Path(r["candidate"]).name == chosen)
                    with tel.stage("swap", round=rnd, candidate=chosen) as S:
                        t0 = time.perf_counter()
                        with self.lock:
                            self.st.update(deployed=new, deployed_name=f"R{rnd} {chosen}",
                                           gate_dir=str((rdir / "gate" / chosen / chosen).resolve()), gate_successes=gs)
                        self.save_state()
                        S.result(ms=round((time.perf_counter() - t0) * 1000, 2))
                    rs = self.report(rnd, chosen, new, gs, rdir / "report")
                    log.update(deployed_head=new, deployed_val_10_29=f"{gs}/20", deployed_30_49=f"{rs}/20")
            R.deployed = deployed
            R.teacher_actions, R.student_actions = teacher_turns, batch["steps"]
        log.update(end_unix=time.time(), deployed=deployed, teacher_macros=teacher_turns,
                   student_macros=batch["steps"],
                   teacher_macro_share=teacher_turns / max(1, teacher_turns + batch["steps"]))
        log["wall_seconds"] = log["end_unix"] - log["start_unix"]
        with open(self.rd / "rounds.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")

    def report(self, rnd: int, chosen: str, head: str, gs: int, out: Path) -> int | None:
        """Report test of a newly deployed head on 30-49, then the page's success point."""
        c, name = self.cfg, f"R{rnd} {chosen}"
        with self.tel.stage("report", round=rnd, model=name) as S:
            rep = self.evaluate(f"r{rnd}-report", head, chosen, c["report_starts"], out, "report", rnd, name,
                                video_ids=[parse_starts(c["report_starts"])[0]])
            rs = sum(r["success"] for r in rep) if rep else None
            S.result(succ=rs, n=20)
        if rs is not None:
            hooks.deployed(self.tel, round=rnd, model=name, gate_succ=gs, report_succ=rs)
            with self.lock:
                self.st.update(report_successes=rs, reported=name, page_succ=gs + rs)
            self.save_state()
        return rs

    def baseline(self) -> int:
        return self.cfg["baseline_gate_succ"] + self.cfg["baseline_report_succ"]

    def round_calls(self, n: int) -> int:
        """Teacher calls the page counts for round n: label calls and the calls of demos started in round n."""
        d = self.rd / f"r{n}"
        return sum(1 for sub in [*d.glob("corr*"), d / "demos"] if sub.is_dir() for _ in sub.rglob("started.json"))

    def steady_streak(self) -> int:
        """Rounds in a row, ending with the latest, at which the page's steady-state rule holds.
        Same rule and the same counts as steady() in static/app.js."""
        cfg, hist = self.cfg["steady"], self.st.get("history", [])
        streak = 0
        for i, h in enumerate(hist):
            quiet = 0
            for j in range(i, -1, -1):
                if hist[j]["deployed"]:
                    break
                quiet += 1
            k = i - cfg["rounds_without_deploy"]
            before = hist[k]["succ"] if k >= 0 else self.baseline()
            ok = (quiet >= cfg["rounds_without_deploy"] and self.round_calls(h["round"]) <= cfg["max_teacher_calls"]
                  and abs(h["succ"] - before) <= cfg["max_change"])
            streak = streak + 1 if ok else 0
        return streak

    def fake_gpus(self) -> None:
        """--dry-run only: stands in for the two gpu_agent.py processes."""
        l40 = Telemetry(src="l40s", spool=self.rd / "spool-l40s.jsonl")
        while not self.stop.is_set():
            self.tel.emit("gpu", util=40 + 30 * (self.slots.used / max(1, self.slots.n)), mem_gb=round(4.6 * self.slots.used + 1, 1),
                          mem_total_gb=24.0)
            l40.emit("gpu", util=60, mem_gb=41.3, mem_total_gb=48.0, teacher_up=True)
            self.stop.wait(5)
        l40.close()

    # ------------------------------------------------------------------ session
    def preflight(self) -> list[str]:
        c, bad = self.cfg, []
        for k in ("eval_template", "demo_template", "corr_template", "warm_head", "warm_features"):
            if not (ROOT / c[k]).exists():
                bad.append(f"{k}: {c[k]} not found")
        if self.state_path.exists() and not self.resume:
            bad.append(f"{self.state_path} exists from an earlier run: use a new run_dir, or --resume to continue it")
        if not (ROOT / c["baseline_gate_dir"]).exists():
            bad.append(f"baseline_gate_dir {c['baseline_gate_dir']} not found: run the P0 reproduction check "
                       "(warm18 on 10-29, expect 5/20) first")
        prac = set(parse_starts(c["practice_starts"]))
        held = set(parse_starts(c["gate_starts"])) | set(parse_starts(c["report_starts"]))
        if prac & held:
            bad.append(f"practice_starts overlap the held-out gate/report starts: {sorted(prac & held)}")
        if any(50 <= t < 1000 for t in prac):
            bad.append("practice_starts 50-999 do not exist: LIBERO has 0-49, new layouts start at 1000")
        fresh = [t for t in prac if t >= 1000]
        if fresh:
            f = ROOT / str(c.get("fresh_starts") or "")
            if not c.get("fresh_starts") or not f.is_file():
                bad.append("practice_starts include 1000+ but fresh_starts is not set to a layouts file "
                           "(scripts/make_fresh_starts.py, SETUP §5b)")
            else:
                meta = jload(f.with_suffix(".json"), {}) or {}
                n = int(meta.get("count", 0))
                if not meta.get("checked"):
                    bad.append(f"{f.with_suffix('.json').name} does not record a passed check: run "
                               "scripts/make_fresh_starts.py --check-only (SETUP §5b)")
                elif max(fresh) >= 1000 + n:
                    bad.append(f"practice_starts go up to {max(fresh)} but {f.name} has layouts 1000-{999 + n}; "
                               "run scripts/make_fresh_starts.py --check")
        if not self.dry:
            if not Path(c["python"]).exists() and not (ROOT / c["python"]).exists():
                bad.append(f"python {c['python']} not found")
            rj = jload(ROOT / c["ready_json"])
            need_min = c.get("max_minutes") or 360         # no fixed end: ask for 6 h of headroom unless capped
            if not rj or rj.get("dispatch_deadline", 0) < time.time() + need_min * 60 + 1800:
                bad.append(f"{c['ready_json']} missing or its dispatch_deadline is less than {need_min / 60:g} h "
                           f"+ 30 min away (the session has no fixed end; set it generously, e.g. 12 h)")
            try:
                import urllib.request
                with urllib.request.urlopen(c["pear_models_url"], timeout=5) as r:
                    ids = [m.get("id") for m in json.loads(r.read()).get("data", [])]
                if c["pear_model"] not in ids:
                    bad.append(f"PEAR answers but serves {ids}, not {c['pear_model']}")
            except Exception as ex:                   # noqa: BLE001
                bad.append(f"PEAR not reachable at {c['pear_models_url']} ({ex}); is live_demo/tunnel.sh running?")
            for cand in c["candidates"]:
                if not (ROOT / "experiments/real/arms/live" / f"{cand}.json").exists():
                    bad.append(f"candidate recipe experiments/real/arms/live/{cand}.json not found")
        try:
            import urllib.request
            urllib.request.urlopen(self.tel.url + "/api/health", timeout=3)
        except Exception:                             # noqa: BLE001
            bad.append(f"dashboard not reachable at {self.tel.url} (bash live_demo/student_side.sh start --fresh)")
        return bad

    def run(self) -> None:
        bad = self.preflight()
        if bad:
            print("preflight failed:\n  " + "\n  ".join(bad))
            sys.exit(2)
        self.st = self.load_state()
        if self.resume and (self.rd / f"r{self.st['round'] + 1}").exists():
            # a round was cut off by the crash: close it on the page and continue with the next number
            r = self.st["round"] + 1
            self.tel.emit("round_end", round=r, deployed=False, ok=False)
            self.note(f"round {r} was interrupted; continuing with round {r + 1}")
            self.st["round"] = r
            self.st.setdefault("history", []).append(
                {"round": r, "deployed": False, "succ": self.st.get("page_succ", self.baseline())})
        self.save_state()
        c = self.cfg
        if self.resume and self.st.get("reported", "warm18") != self.st["deployed_name"]:
            # the crash came after the swap but before the 30-49 report: the page has no score for this model yet
            name = self.st["deployed_name"]
            r, chosen = int(name.split()[0][1:]), name.split()[1]
            self.note(f"finishing the report test of {name} that the crash cut off")
            self.report(r, chosen, self.st["deployed"], self.st["gate_successes"],
                        self.rd / f"r{r}" / f"report-resumed-{int(time.time())}")
        if not (self.resume and self.st["round"] > 0):
            hooks.start_run(self.tel, run_id=self.rd.name, task=c["task_name"],
                            baseline_succ=c["baseline_gate_succ"] + c["baseline_report_succ"],
                            planned_min=c["chart_min"], gate_margin=c["margin"], steady=c["steady"],
                            student_machine=c["student_machine"], teacher_machine=c["teacher_machine"],
                            splits={k: str(c[f"{k}_starts"]) for k in ("practice", "gate", "report")})
        cap = self.st["t0"] + c["max_minutes"] * 60 if c.get("max_minutes") else None
        n_stop = int(c["stop_after_steady_rounds"])
        why = ""
        targets = [self.practice_loop, self.demo_loop] + ([self.fake_gpus] if self.dry else [])
        for target in targets:
            t = threading.Thread(target=target, daemon=True)
            t.start()
            self.threads.append(t)
        finished = False
        try:
            while not self.stop.is_set():
                if cap is not None:                   # optional safety cap only
                    left = cap - time.time()
                    durs = sorted(self.st["round_times"])
                    est = durs[len(durs) // 2] if durs else c["min_round_s"]
                    if left < max(c["no_new_round_if_left_min"] * 60, 0.8 * est):
                        why = f"time cap of {c['max_minutes']:g} min reached"
                        break
                rnd = self.st["round"] + 1
                t0 = time.time()
                dep_before = self.st["deployed_name"]
                try:
                    self.round(rnd)
                except Exception as ex:               # noqa: BLE001 - log it, keep the session going
                    traceback.print_exc()
                    self.note(f"round {rnd} failed: {ex}", "error")
                with self.lock:
                    self.st["round"] = rnd
                    self.st["round_times"].append(time.time() - t0)
                    self.st.setdefault("history", []).append(
                        {"round": rnd, "deployed": self.st["deployed_name"] != dep_before,
                         "succ": self.st.get("page_succ", self.baseline())})
                streak = self.steady_streak()
                self.save_state()
                if streak:
                    self.note(f"steady state for {streak} round(s) in a row; the session ends after {n_stop + 1}",
                              "info")
                if streak > n_stop:
                    why = f"steady state held for {streak} rounds in a row"
                    break
                while time.time() - t0 < c["min_round_s"] and (cap is None or time.time() < cap) \
                        and not self.stop.is_set():
                    time.sleep(1)
            if why.startswith("time cap"):
                while time.time() < cap and not self.stop.is_set():    # practice keeps running up to the cap
                    time.sleep(1)
            finished = bool(why)
        except KeyboardInterrupt:
            print("stopping (Ctrl-C / kill); continue later with --resume")
            finished = False
        finally:
            self.stop.set()
            self.steps.kill_all()                     # no orphaned simulator / PEAR jobs
            if finished:                              # run_end stops the page clock: only at the real end
                self.note(f"session ended: {why}", "info")
                hooks.end_run(self.tel, rounds=self.st["round"], deployed=self.st["deployed_name"], reason=why)
            else:
                self.note("loop stopped before the end; restart it with --resume", "error")
            self.save_state()
            self.tel.close(timeout=30)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="JSON file overriding the defaults at the top of this script")
    ap.add_argument("--resume", action="store_true", help="continue the run in run_dir after a crash")
    ap.add_argument("--dry-run", action="store_true", help="fake steps (no GPU, no PEAR) to test the plumbing")
    ap.add_argument("--minutes", type=float, help="safety cap: end after this many minutes even if not steady "
                                                  "(e.g. a 30-minute rehearsal). Default: no time limit")
    ap.add_argument("--preflight", action="store_true", help="only check the setup, then exit (0 = ready)")
    a = ap.parse_args()
    cfg = dict(DEFAULTS)
    if a.config:
        user = json.loads(Path(a.config).read_text())
        if "planned_min" in user:                     # older configs: it is now only the chart's starting time axis
            user.setdefault("chart_min", user.pop("planned_min"))
            print("note: planned_min is no longer an end time; using it as chart_min. The session ends on steady state.")
        cfg.update(user)
    if a.dry_run:
        from live_demo import fake_steps
        cfg.update(fake_steps.dry_config(ROOT, cfg, fresh=not a.resume))
    if a.minutes:
        cfg["max_minutes"] = a.minutes
        cfg["chart_min"] = a.minutes
    loop = LiveLoop(cfg, a.dry_run, a.resume)
    if a.preflight:
        bad = loop.preflight()
        print("preflight ok" if not bad else "preflight failed:\n  " + "\n  ".join(bad))
        loop.tel.close(timeout=1)
        sys.exit(2 if bad else 0)
    def _term(*_):                                     # plain `kill` cleans up like Ctrl-C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    loop.run()


if __name__ == "__main__":
    main()
