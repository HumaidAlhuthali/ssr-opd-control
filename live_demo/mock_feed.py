#!/usr/bin/env python3
"""Simulated 120-minute run, to preview the live-demo dashboard without a GPU or a teacher.

    python live_demo/mock_feed.py [--url http://127.0.0.1:8765] [--speed 10] [--jump 0] [--minutes 120]

--speed 10 plays the 120 minutes in 12; --jump M sends the first M minutes at once, then continues live.
Everything it sends is flagged `simulated`, and the dashboard says so in its header.

What is taken from the real 2026-12-02 RTX 4090 run (docs/full-system-4090-results.md) and what is not:
- Rounds 1-2 reuse that run's teacher requests (demos on starts 9/8/6 with 20/27/16 turns, all failed; 3 then
  6 single-step labels), its candidates' gate results (10, 2, 11 of 20, then 9 and 14 of 20, deploy margin 2),
  and its deployed successes (10 -> 24 -> 31 of 40). Decision times follow its stress test (p50 85 ms).
- Their timing is not the real one: that run was sequential, while this mock acts the student continuously
  and overlaps teacher calls, training and tests (the design the live demo is meant to run).
- Rounds 3+ are made up so the screen shows a gate rejection, a skipped training and a steady state.
- Videos are older LIBERO clips from docs/assets standing in for new recordings.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from live_demo.telemetry import Telemetry  # noqa: E402

CLIPS = {   # (file, success shown in the clip)
    "fail_warm": ("docs/assets/handoff-rescue-opd/demos/22b-warm18-start37.mp4", False),
    "fail_val": ("docs/assets/multi-budget-opd/demos/22b-nll-warm-val30.mp4", False),
    "ok_val": ("docs/assets/multi-budget-opd/demos/22b-nll-demos32-val30.mp4", True),
    "ok_37": ("docs/assets/handoff-rescue-opd/demos/22b-rescue29-start37.mp4", True),
    "ok_obj": ("docs/assets/simple-opd-2.2b/nll-object1-train0.mp4", True),
    "ok_obj2": ("docs/assets/simple-opd-2.2b/student-object1-train0.mp4", True),
}
# demos: (start, turns, success); labels: (start, attempts, accepted); cands: (name, updates, gate successes /20)
ROUNDS = [
    dict(demos=[(9, 20, False), (8, 27, False), (6, 16, False)], labels=[(5, 2, 2), (7, 1, 1)],
         cands=[("u400_s7", 400, 10), ("u400_s11", 400, 2), ("u1600_s7", 1600, 11)], report=13, video="ok_37",
         student_steps=127),
    dict(demos=[(6, 20, False), (8, 20, False)], labels=[(7, 3, 3), (4, 3, 3)],
         cands=[("u400_s7", 400, 9), ("u1600_s7", 1600, 14)], report=17, video="ok_val", student_steps=259),
    dict(demos=[(8, 18, True)], labels=[(3, 2, 2), (6, 2, 1)],
         cands=[("u400_s7", 400, 13), ("u1600_s7", 1600, 16)], report=17, video="fail_val"),
    dict(demos=[(6, 10, True)], labels=[(2, 2, 2), (9, 2, 2)],
         cands=[("u400_s7", 400, 14), ("u1600_s7", 1600, 15)], video="ok_obj"),
    dict(demos=[], labels=[(5, 1, 0), (8, 1, 0)], cands=[], video="ok_obj2"),
    dict(demos=[], labels=[(3, 2, 2), (7, 2, 1)], cands=[("u400_s7", 400, 15), ("u1600_s7", 1600, 16)],
         video="fail_warm"),
]
STEADY = [dict(demos=[], labels=[(4, 1, 1)], cands=[("u400_s7", 400, 15), ("u1600_s7", 1600, 16)], video="ok_obj"),
          dict(demos=[], labels=[(6, 2, 0)], cands=[], video="ok_37")]
PRACTICE_P = [0.375, 0.5, 0.6, 0.68]          # practice success by deployed model (warm start, R1, R2, R3)
UNSURE = [0.12, 0.07, 0.05, 0.04]             # share of decisions the uncertainty check flags
ROUND_MIN_S = 8 * 60


class Sim:
    def __init__(self, minutes: float, seed: int):
        self.end = minutes * 60
        self.rng = random.Random(seed)
        self.ev: list[tuple[float, int, dict]] = []
        self.n = 0
        self.ids = 0
        self.train_iv: list[tuple[float, float]] = []
        self.test_iv: list[tuple[float, float]] = []
        self.deploys: list[tuple[float, int]] = [(0.0, 0)]     # (time, model index)

    def add(self, t: float, type: str, **f) -> None:
        if t <= self.end:
            self.n += 1
            self.ev.append((t, self.n, {"type": type, **f}))

    def nid(self, p: str) -> str:
        self.ids += 1
        return f"{p}{self.ids}"

    def model_at(self, t: float) -> int:
        return max(m for tt, m in self.deploys if tt <= t)

    def call_s(self) -> float:
        return max(6.0, self.rng.lognormvariate(math.log(14.0), 0.22))

    # ------------------------------------------------------------------ teacher work for one round
    def teacher_phase(self, r: int, t: float, spec: dict) -> tuple[float, int]:
        ends, accepted = [t], 0
        for start, turns, ok in spec["demos"]:
            eid, tt = self.nid("demo"), t
            self.add(tt, "episode", phase="start", id=eid, kind="demo", start_id=start, round=r, model="PEAR")
            for _ in range(turns):
                cid, d = self.nid("tc"), self.call_s()
                self.add(tt, "teacher", phase="start", id=cid, kind="demo_turn", round=r, start_id=start)
                self.add(tt + d, "teacher", phase="end", id=cid, kind="demo_turn", round=r, start_id=start, ok=True,
                         server_s=round(d - 0.4, 2))
                tt += d + 0.7
            self.add(tt, "episode", phase="end", id=eid, kind="demo", start_id=start, round=r, model="PEAR",
                     success=ok, teacher_steps=turns, student_steps=0, used=ok)
            accepted += turns if ok else 0
            ends.append(tt)
        for start, attempts, acc in spec["labels"]:
            tt = t + self.rng.uniform(0, 4)
            for k in range(attempts):
                cid, d = self.nid("tc"), self.call_s()
                self.add(tt, "teacher", phase="start", id=cid, kind="label", round=r, start_id=start)
                self.add(tt + d, "teacher", phase="end", id=cid, kind="label", round=r, start_id=start, ok=True,
                         used=k < acc, server_s=round(d - 0.4, 2))
                tt += d + 0.3
            accepted += acc
            ends.append(tt)
        return max(ends), accepted

    def test_episodes(self, r: int, t: float, kind: str, model: str, starts: list[int], succ: int) -> float:
        wins = set(self.rng.sample(starts, succ))
        t0 = t
        for s in starts:
            ok = s in wins
            d = self.rng.uniform(6, 10) if ok else 14.5
            eid = self.nid("ep")
            self.add(t, "episode", phase="start", id=eid, kind=kind, start_id=s, round=r, model=model)
            self.add(t + d, "episode", phase="end", id=eid, kind=kind, start_id=s, round=r, model=model, success=ok,
                     student_steps=int(d / 0.8), teacher_steps=0)
            t += d + 1.0
        self.test_iv.append((t0, t))
        return t

    def loss_curve(self, r: int, cand: str, steps: int, t: float, secs: float) -> None:
        floor = 0.34 - 0.02 * min(r, 5)
        every = 25
        for s in range(every, steps + 1, every):
            loss = floor + 1.05 * math.exp(-s / 170) + self.rng.gauss(0, 0.018)
            self.add(t + secs * s / steps, "loss", round=r, candidate=cand, step=s, loss=round(loss, 4))
            if s % 200 == 0 or s == steps:
                self.add(t + secs * s / steps, "stage", name="train", phase="progress", round=r, candidate=cand,
                         step=s, steps=steps, loss=round(loss, 4))

    # ------------------------------------------------------------------ the whole run
    def build(self) -> None:
        rng = self.rng
        pool = 21 - 3                    # warm-start demo states before round 1's labels
        cur_name, cur_gate, cur_total, models = "warm18", 5, 10, 0
        t = 150.0                        # the first round tiers after ~10 practice episodes
        test_free = 0.0
        r = 0
        history = []                     # (deployed?, calls) per finished round
        plan = list(ROUNDS)
        while t < self.end:
            r += 1
            spec = plan[r - 1] if r <= len(plan) else STEADY[(r - len(plan) - 1) % len(STEADY)]
            t_start = t
            self.add(t, "round_start", round=r)
            n_demo = len(spec["demos"])
            n_lab = sum(a for _, a, _ in spec["labels"])
            self.add(t, "stage", name="tier", phase="start", round=r)
            t += 1.2
            tier_steps = spec.get("student_steps") or rng.randint(150, 200)  # moves in the 8 rollouts tiered on
            self.add(t, "stage", name="tier", phase="end", round=r, seconds=1.2, demos=n_demo, student_steps=tier_steps,
                     labels=len(spec["labels"]), demo_starts=[d[0] for d in spec["demos"]],
                     label_starts=[s for s, _, _ in spec["labels"]])
            t_teach, accepted = self.teacher_phase(r, t, spec)
            calls = sum(d[1] for d in spec["demos"]) + n_lab
            t = t_teach + 2.0
            deployed = False
            if not spec["cands"] or accepted == 0:
                rejected = n_lab - accepted
                self.add(t, "stage", name="train", phase="skip", round=r, reason="no new labels",
                         detail=f"no new labelled states this round ({rejected} teacher answers rejected by the filter)")
                self.add(t, "stage", name="gate", phase="skip", round=r, reason="nothing to test")
            else:
                pool += accepted
                for name, steps, _ in spec["cands"]:
                    secs = steps / 1600 * 11.0 * rng.uniform(1.0, 1.25)     # paced by the scheduler
                    self.add(t, "stage", name="train", phase="start", round=r, candidate=name, steps=steps,
                             pool_states=pool)
                    self.loss_curve(r, name, steps, t, secs)
                    self.train_iv.append((t, t + secs))
                    t += secs
                    self.add(t, "stage", name="train", phase="end", round=r, candidate=name, steps=steps,
                             seconds=round(secs, 2), pool_states=pool, ok=True)
                t = max(t, test_free) + 0.5
                self.add(t, "stage", name="gate", phase="start", round=r, candidates=[c[0] for c in spec["cands"]],
                         current=cur_name)
                t_g = t
                for name, _, g in spec["cands"]:
                    t = self.test_episodes(r, t, "gate", name, list(range(10, 30)), g)
                best = max(spec["cands"], key=lambda c: (c[2], c[1]))
                deployed = best[2] >= cur_gate + 2
                results = [{"candidate": n, "updates": s, "succ": g, "n": 20} for n, s, g in spec["cands"]]
                self.add(t, "stage", name="gate", phase="end", round=r, seconds=round(t - t_g, 1), results=results,
                         current={"model": cur_name, "succ": cur_gate, "n": 20}, margin=2,
                         deployed=best[0] if deployed else None)
                if deployed:
                    models = min(models + 1, len(PRACTICE_P) - 1)
                    self.add(t + 0.1, "stage", name="swap", phase="start", round=r, candidate=best[0])
                    self.add(t + 0.1066, "stage", name="swap", phase="end", round=r, candidate=best[0],
                             seconds=0.0066, ms=6.6)
                    self.deploys.append((t + 0.11, models))
                    rep_t0 = t + 0.5
                    self.add(rep_t0, "stage", name="report", phase="start", round=r, model=f"R{r} {best[0]}")
                    t_rep = self.test_episodes(r, rep_t0, "report", f"R{r} {best[0]}", list(range(30, 50)),
                                               spec["report"])
                    self.add(t_rep, "stage", name="report", phase="end", round=r, seconds=round(t_rep - rep_t0, 1),
                             succ=spec["report"], n=20, model=f"R{r} {best[0]}")
                    cur_name, cur_gate = f"R{r} {best[0]}", best[2]
                    cur_total = best[2] + spec["report"]
                    self.add(t_rep + 0.2, "deployed", round=r, model=cur_name, succ=cur_total, n=40,
                             val=[best[2], 20], report=[spec["report"], 20])
                    clip, ok = CLIPS[spec["video"]]
                    self.add(t_rep + 1, "video", path=clip, round=r, kind="report", start_id=30 + r,
                             success=ok, model=cur_name)
                    test_free = t_rep
            if not deployed and spec.get("video"):
                clip, ok = CLIPS[spec["video"]]
                self.add(t + 30, "video", path=clip, round=r, kind="practice", start_id=2 + r % 8, success=ok,
                         model=cur_name)
            t = max(t, t_start + ROUND_MIN_S)
            history.append((deployed, calls))
            self.add(t, "round_end", round=r, teacher_calls=calls, deployed=deployed, pool_states=pool,
                     teacher_actions=sum(d[1] for d in spec["demos"]), student_actions=tier_steps,
                     model=cur_name, success=[cur_total, 40])
        self.practice()
        self.decisions()
        self.gpus()

    def practice(self) -> None:
        rng, t, k = self.rng, 0.0, 0
        clip, _ = CLIPS["fail_warm"]
        self.add(30.0, "video", path=clip, round=0, kind="practice", start_id=4, success=False, model="warm18")
        while t < self.end:
            m = self.model_at(t)
            start = 2 + k % 8
            ok = rng.random() < PRACTICE_P[m]
            d = rng.uniform(7, 11) if ok else 14.5
            eid = self.nid("ep")
            mname = ["warm18", "R1 u1600_s7", "R2 u1600_s7", "R3 u1600_s7"][m]
            self.add(t, "episode", phase="start", id=eid, kind="practice", start_id=start, model=mname)
            self.add(t + d, "episode", phase="end", id=eid, kind="practice", start_id=start, model=mname,
                     success=ok, student_steps=int(d / 0.8), teacher_steps=0,
                     unsure=sum(rng.random() < UNSURE[m] for _ in range(int(d / 0.8))))
            t += d + 1.5
            k += 1

    def decisions(self) -> None:
        rng, w = self.rng, 0.0
        while w < self.end:
            busy_test = any(a <= w < b for a, b in self.test_iv)
            training = any(a < w + 5 and w < b for a, b in self.train_iv)
            n = 6 + (6 if busy_test else 0)
            lat = sorted(max(40.0, rng.gauss(84.6 + (3.2 if training else 0), 5.6)) for _ in range(n))
            m = self.model_at(w)
            self.add(w + 5, "decisions", window_s=5, n=n, p50_ms=round(lat[n // 2], 2),
                     p99_ms=round(lat[-1], 2), max_ms=round(lat[-1], 2), late=sum(x > 100 for x in lat),
                     handoffs=sum(rng.random() < UNSURE[m] for _ in range(n)), deadline_ms=100, training=training)
            w += 5

    def gpus(self) -> None:
        rng, w = self.rng, 0.0
        calls = [(t, e) for t, _, e in self.ev if e["type"] == "teacher"]
        while w < self.end:
            training = any(a <= w < b for a, b in self.train_iv)
            testing = any(a <= w < b for a, b in self.test_iv)
            util = 96 if training else (78 if testing else 52) + rng.uniform(-6, 6)
            self.add(w, "gpu", src="rtx4090", util=round(util), mem_gb=round(15.2 + (2.1 if training else 0), 1),
                     mem_total_gb=24.0, power_w=round(140 + util * 1.5))
            open_calls = sum(1 for t, e in calls if t <= w and e["phase"] == "start") - \
                sum(1 for t, e in calls if t <= w and e["phase"] == "end")
            lu = min(99, 6 + open_calls * 22) + rng.uniform(-3, 3)
            self.add(w, "gpu", src="l40s", util=round(max(0, lu)), mem_gb=41.3, mem_total_gb=48.0,
                     power_w=round(90 + lu * 2.2), teacher_up=True)
            w += 10


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--jump", type=float, default=0.0, help="minutes to send at once before playing live")
    ap.add_argument("--minutes", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    sim = Sim(a.minutes, a.seed)
    sim.build()
    sim.ev.sort()
    w0 = time.time()
    T0 = w0 - a.jump * 60                                    # event time = wall time at the jump point
    sim_now = lambda: T0 + a.jump * 60 + (time.time() - w0) * a.speed
    tel = Telemetry(url=a.url, src="rtx4090", spool=ROOT / "runs/live_demo/spool-mock.jsonl", clock=sim_now)
    tel.emit("run_start", t=T0, run_id=time.strftime("mock-%Y%m%d-%H%M"), planned_min=a.minutes, speed=a.speed,
             simulated=True,
             sim_note="Simulated preview, not a result. Rounds 1–2 reuse the 12-02 run's teacher requests, gate "
                      "results and deployed successes; rounds 3+ are made up; videos are older clips.",
             task="LIBERO-Object task 1", student="2.2B student", teacher="PEAR 27B (NVFP4)",
             machines={"student": "RTX 4090", "teacher": "L40S"},
             baseline={"succ": 10, "n": 40, "model": "warm18", "label": "warm start, measured before the run"},
             splits={"practice": "2–9", "gate": "10–29", "report": "30–49"}, gate_margin=2, deadline_ms=100,
             steady={"rounds_without_deploy": 2, "max_teacher_calls": 10, "max_change": 2})
    print(f"mock: {len(sim.ev)} events over {a.minutes:g} simulated min at {a.speed:g}x, jumping {a.jump:g} min",
          flush=True)
    for off, _, e in sim.ev:
        wait = (off - a.jump * 60) / a.speed - (time.time() - w0)
        if wait > 0:
            time.sleep(wait)
        e = dict(e)
        if e["type"] == "video":
            path = ROOT / e.pop("path")
            e.pop("type")
            tel.video(path, t=T0 + off, note="stand-in clip: " + path.name, **e)
        else:
            tel.emit(e.pop("type"), t=T0 + off, **e)
    tel.emit("run_end", t=T0 + a.minutes * 60)
    tel.close(timeout=30)
    print("mock: done", flush=True)


if __name__ == "__main__":
    main()
