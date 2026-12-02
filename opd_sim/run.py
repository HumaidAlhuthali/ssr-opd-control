"""One continual-OPD deployment run in the parametric simulator.

Robot time advances one waypoint decision at a time (period P). The 4090 is modelled by its slack
window per decision: P - student inference - guard when the student acts; teacher latency + P - ...
when the robot waits for the teacher. Every training step is atomic and must fit in the window
(the ResourceGate rule); the decision rule decides whether to spend it.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

from edge_scheduler.budgets import HorizonBudget
from edge_scheduler.gain_model import GainCalibrator, should_train
from edge_scheduler.lepig import FisherPosterior, greedy_select
from edge_scheduler.opd_cost import estimate_student_costs
from opd_control.handoff.controller import HandoffConfig, HandoffController, HandoffPhase

from .learner import Buffer, Student, log_softmax, onehot, recipe_grads
from .world import A, B, N_FAM, N_TASKS, World, task_name

PREFIXES = {"dagger_mse": 1, "dagger_ce": 1, "fkl": 1, "fkl_marginal": 1, "skd": 1, "bestofk": 1,
            "bestofk_nofallback": 1, "rkl": None, "pg": None, "ramp": "1+K", "ramp_jsd": "1+K", "rlvr": 1}
USES_CANDIDATES = {"rkl", "pg", "ramp", "ramp_jsd", "bestofk", "bestofk_nofallback", "skd"}


@dataclass
class RunConfig:
    seed: int = 0
    loss: str = "ramp"
    K: int = 4
    beta_max: float = 0.7
    selection: str = "uniform"       # uniform | recent | balanced | ce | kl | lepig | kl_lepig
    decision: str = "always"         # always | fixed | gap | ema_probe | calibrated | oracle
    utd_cap: float = 8.0             # max optimizer steps per received label (all rules)
    fixed_utd: float = 2.0
    batch: int = 16
    budget: str = "none"             # none | bucket | horizon
    budget_frac: float = 0.25        # bucket: share of robot time; horizon: total = share x est. run time
    handoff: str = "adaptive"        # adaptive | scheduled (proposal)
    query: str = "hybrid"            # audit | entropy | epistemic | epistemic_async | hybrid | none
    query_rate: float = 0.15
    buffer: str = "reservoir"        # window | fifo | reservoir | balanced | lepig | unbounded
    capacity: int = 600
    regime: str = "4090"             # 4090 (top-quarter adapters, cached context) | scarce (full depth, no cache)
    student_size: str = "2b"
    period_ms: float = 1000.0
    guard_ms: float = 50.0
    teacher_median_ms: float = 6000.0
    eps_per_task: int = 9            # episodes per task in each single-scene segment
    warm_episodes: int = 3           # offline PEAR demos per kitchen task before deployment
    eval_every: int = 12
    n_eval_starts: int = 16
    lr: float = 0.02
    track_decisions: bool = False
    z: float = 0.5                   # calibrated rule: train iff mean - z*sd > price*cost


class Sim:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.world = World(cfg.seed)
        D = self.world.D
        self.student = Student(D, lr=cfg.lr)
        self.post = FisherPosterior(D, prior_precision=1.0, forget=0.999)
        self.buf = Buffer(D, max(cfg.K, 1), cfg.buffer, cfg.capacity, rng=np.random.default_rng(cfg.seed + 7))
        self.buf.info_score = lambda slots: np.einsum("nd,dk,nk->n", self.buf.d["phi"][slots], self.post.S,
                                                      self.buf.d["phi"][slots])
        hc = HandoffConfig(mode=cfg.handoff, query=cfg.query, query_rate=cfg.query_rate)
        if cfg.loss == "rlvr":
            hc.query = "none"
        self.handoff = HandoffController(hc, N_TASKS)
        adapters = "top_quarter_cached" if cfg.regime == "4090" else "full_depth_nocache"
        self.cost = estimate_student_costs(cfg.student_size, "rtx4090", adapters)
        npre = PREFIXES[cfg.loss]
        self.n_prefix = cfg.K if npre is None else (1 + cfg.K if npre == "1+K" else npre)
        self.k_inf = cfg.K if cfg.loss in USES_CANDIDATES else 0
        self.inf_ms = self.cost["inference_ms"] * (1 + 0.08 * self.k_inf)
        self.step_ms = (self.cost["step_fixed_ms"] + cfg.batch * (self.cost["train_sample_context_ms"]
                        + self.n_prefix * self.cost["train_prefix_ms"]))
        # state
        self.t_ms = 0.0
        self.n_labels = 0                       # labels received (incl. held-out ones)
        self.steps = 0
        self.pending: list[tuple[float, dict]] = []
        self.target = deque(maxlen=128)         # recent visited states (LEPIG target set)
        self.gap = np.full(N_TASKS, np.nan)     # prequential KL gap per task (EMA)
        self.seen = np.zeros(N_TASKS, bool)
        self.V: deque = deque(maxlen=32)        # calibrated rule: fresh held-out labels (1 in 4)
        self.probe: dict[int, list] = {t: [] for t in range(N_TASKS)}   # ema_probe: fixed probe set
        self.cal = GainCalibrator(3, ridge=10.0, forget=0.995)
        self.ema_gain = None
        self.n_jobs = 0
        self.rlvr_base = np.zeros(N_TASKS)
        self.bucket = 0.0
        self.horizon = None
        self._elapsed_since_window = 0.0
        self.acct = {"train_ms": 0.0, "overhead_ms": 0.0, "teacher_s": 0.0, "teacher_queries": 0,
                     "teacher_acted_steps": 0, "student_steps": 0, "skips": 0, "lepig_cpu_ms": 0.0,
                     "deadline_misses": 0}
        self.track: list[tuple] = []
        self.curve: list[dict] = []
        self.checkpoints: dict[str, dict] = {}
        self.seg_assist: dict[str, list] = {}
        self.ood_takeover = [0, 0]
        self._build_eval()

    # ================================================================ evaluation (analysis only)
    def _build_eval(self) -> None:
        rng = np.random.default_rng(50_000 + self.cfg.seed)
        n = self.cfg.n_eval_starts
        self.eval_tasks = np.repeat(np.arange(N_TASKS), n)
        self.eval_seed = 60_000 + self.cfg.seed
        rows = {"phi": [], "pref": [], "qm": [], "task": []}
        ep = self.world.episodes(np.repeat(np.arange(N_TASKS), 6), rng)
        while not ep.done.all():
            live = ~ep.done
            q, aT, _ = ep.teacher_query(rng)
            if live.any():
                rows["phi"].append(ep.features()[live])
                rows["pref"].append(aT[live])
                rows["qm"].append(ep.marginal_conditionals(aT)[live])
                rows["task"].append(ep.task[live])
            ep.step(aT, rng)
        self.ev = {k: np.concatenate(v) for k, v in rows.items()}
        sub = np.random.default_rng(1).permutation(len(self.ev["task"]))[:480]
        self.ev_small = {k: v[sub] for k, v in self.ev.items()}

    def eval_kl(self, st: Student, small: bool = False) -> float:
        ev = self.ev_small if small else self.ev
        mask = self.seen[ev["task"]]
        if not mask.any():
            return float("nan")
        lp = st.logp_tf(ev["phi"][mask], ev["pref"][mask])
        qm = ev["qm"][mask]
        kl = (qm * (np.log(np.maximum(qm, 1e-12)) - lp)).sum(-1).sum(-1)
        tasks = ev["task"][mask]
        return float(np.mean([kl[tasks == t].mean() for t in np.unique(tasks)]))

    def eval_success(self, ood: bool = False) -> np.ndarray:
        tasks = np.repeat(np.arange(2 * N_FAM), self.cfg.n_eval_starts) if ood else self.eval_tasks
        rng = np.random.default_rng(self.eval_seed + (1 if ood else 0))
        ep = self.world.episodes(tasks, rng, ood=ood)
        while not ep.done.all():
            phi = ep.features()
            a = self.student.act_mse(phi) if self.cfg.loss == "dagger_mse" else self.student.decode(phi)[0]
            ep.step(a, rng)
        return np.array([ep.success[tasks == t].mean() for t in np.unique(tasks)])

    def record(self, ep_idx: int, tag: str | None = None) -> None:
        succ = self.eval_success()
        row = {"episode": ep_idx, "labels": self.n_labels, "robot_time_s": self.t_ms / 1e3,
               "gpu_train_s": (self.acct["train_ms"] + self.acct["overhead_ms"]) / 1e3, "steps": self.steps,
               "success_all": float(succ.mean()),
               "success_seen": float(succ[self.seen].mean()) if self.seen.any() else float("nan"),
               "success_kitchen": float(succ[:N_FAM].mean()),
               "eval_kl_seen": self.eval_kl(self.student)}
        if tag:
            row["success_ood"] = float(self.eval_success(ood=True).mean())
            row["per_task"] = succ.round(3).tolist()
            self.checkpoints[tag] = row
        self.curve.append(row)

    # ================================================================ student helpers
    def beta(self, tasks: np.ndarray) -> np.ndarray:
        c = self.cfg
        if c.loss == "rkl" or c.loss == "pg":
            return np.ones(len(tasks))
        acc = np.array([self.handoff.tasks[t].acc for t in tasks])
        return c.beta_max * np.clip((acc - 0.3) / 0.5, 0.0, 1.0)

    def kappa_at(self, phi: np.ndarray, prefix: np.ndarray | None = None) -> np.ndarray:
        if prefix is None:
            _, lps = self.student.decode(phi)
        else:
            lps = self.student.logp_tf(phi, prefix)
        p = np.exp(lps)
        return (1.0 - (p * p).sum(-1)).mean(-1)

    def batch_kl(self, idx: np.ndarray) -> np.ndarray:
        d = self.buf.d
        lp = self.student.logp_tf(d["phi"][idx], d["aT"][idx])
        q = d["q"][idx]
        return (q * (np.log(np.maximum(q, 1e-12)) - lp)).sum(-1).mean(-1)

    # ================================================================ labels
    def make_label(self, ep, rng) -> dict:
        n_cot = 4 if self.cfg.loss == "fkl_marginal" else 1
        q, aT, mu = ep.teacher_query(rng)
        phi = ep.features()
        rec = {"phi": phi[0], "aT": aT[0], "q": q[0], "task": int(ep.task[0]), "mu": mu[0], "n_cot": n_cot}
        rec["qm"] = ep.marginal_conditionals(aT)[0] if self.cfg.loss == "fkl_marginal" else q[0]
        K = max(self.cfg.K, 1)
        if self.cfg.loss in USES_CANDIDATES:
            cand, _ = self.student.decode(np.repeat(phi, K, 0), rng=self.rng, greedy=False)
            rec["cand"] = cand
            rec["cand_lp"] = self.student.seq_logp(np.repeat(phi, K, 0), cand)
        else:
            rec["cand"] = np.zeros((K, A), int)
            rec["cand_lp"] = np.zeros(K)
        return rec

    def deliver(self, rec: dict, reason: str) -> None:
        """A teacher label arrives: score the student on it (prequential), update handoff, store it."""
        t = rec["task"]
        self.n_labels += 1
        phi = rec["phi"][None]
        if self.cfg.loss == "dagger_mse":
            a_s = self.student.act_mse(phi)[0]
            d_pre = float(np.mean((phi @ self.student.U.T - (rec["aT"] - 5)) ** 2))
        else:
            a_s = self.student.decode(phi)[0][0]
            lp = self.student.logp_tf(phi, rec["aT"][None])[0]
            d_pre = float((rec["q"] * (np.log(np.maximum(rec["q"], 1e-12)) - lp)).sum(-1).mean())
        accepted = bool(np.all(np.abs((a_s - 5) - rec["mu"]) <= 1.0))
        self.handoff.on_label(t, accepted, reason)
        self.gap[t] = d_pre if np.isnan(self.gap[t]) else 0.9 * self.gap[t] + 0.1 * d_pre
        rec["t_label"] = self.t_ms
        c = self.cfg
        if c.decision == "ema_probe" and len(self.probe[t]) < 8:
            self.probe[t].append(rec)
            return
        if c.decision == "calibrated" and self.n_labels % 4 == 0:
            if len(self.V) == self.V.maxlen:
                self.buf.add(self.V[0])
            self.V.append(rec)
            return
        self.buf.add(rec)

    def flush_pending(self) -> None:
        keep = []
        for arr, rec, reason in self.pending:
            if arr <= self.t_ms:
                self.deliver(rec, reason)
            else:
                keep.append((arr, rec, reason))
        self.pending = keep

    def teacher_latency(self) -> float:
        return self.cfg.teacher_median_ms * math.exp(0.35 * self.rng.standard_normal())

    # ================================================================ sample selection
    def select(self, n_pick: int):
        """-> (slot indices, GPU overhead ms, features for the gain model)."""
        c, d = self.cfg, self.buf.d
        slots = self.buf.slots()
        if len(slots) <= n_pick:
            return slots, 0.0, None
        sel = c.selection
        fwd = self.cost["fwd_prefix_ms"] + self.cost["train_sample_context_ms"] / 3
        if sel == "uniform":
            return self.rng.choice(slots, n_pick, replace=False), 0.0, None
        if sel == "recent":
            rec = np.array(self.buf.recent_order[-n_pick // 2:])
            rest = np.setdiff1d(slots, rec)
            k = n_pick - len(rec)
            return np.concatenate([rec, self.rng.choice(rest, min(k, len(rest)), replace=False)]), 0.0, None
        if sel == "balanced":
            tasks = d["task"][slots]
            per = []
            ut = np.unique(tasks)
            for i in range(n_pick):
                t = ut[i % len(ut)]
                per.append(self.rng.choice(slots[tasks == t]))
            return np.unique(np.array(per)) if len(set(per)) < n_pick else np.array(per), 0.0, None
        pool = self.rng.choice(slots, min(len(slots), 4 * n_pick), replace=False)
        over = len(pool) * fwd
        if sel == "ce":
            lp = self.student.logp_tf(d["phi"][pool], d["aT"][pool])
            sc = -np.take_along_axis(lp, d["aT"][pool][..., None], -1)[..., 0].mean(-1)
            p = (sc + 1e-3) / (sc + 1e-3).sum()
            return self.rng.choice(pool, n_pick, replace=False, p=p), over, None
        kl = self.batch_kl(pool)
        if sel == "kl":
            p = (kl + 1e-3) / (kl + 1e-3).sum()
            idx = self.rng.choice(pool, n_pick, replace=False, p=p)
            return idx, over, self._feats(idx, pool, kl, None)
        t0 = time.perf_counter()
        phi_t = np.array(self.target)
        k_t = self.kappa_at(phi_t)
        phi_c = d["phi"][pool]
        k_c = self.kappa_at(phi_c, d["aT"][pool])
        w = None if sel == "lepig" else kl
        pick = greedy_select(self.post.S, phi_c, k_c, phi_t, k_t, n_pick, weight=w)
        self.acct["lepig_cpu_ms"] += (time.perf_counter() - t0) * 1e3
        idx = pool[pick]
        lep = None
        if self.cfg.decision == "calibrated":
            from edge_scheduler.lepig import lepig_scores
            lep = lepig_scores(self.post.S, phi_c, k_c, phi_t, k_t)
        return idx, over, self._feats(idx, pool, kl, (lep, pick))

    def _feats(self, idx, pool, kl_pool, lep_pick):
        """Gain-model features of a job: [mean KL of batch, KL x LEPIG mass (relative), 1]."""
        pos = {s: i for i, s in enumerate(pool)}
        k = np.array([kl_pool[pos[s]] for s in idx])
        if lep_pick is None or lep_pick[0] is None:
            return np.array([k.mean(), 0.0, 1.0])
        lep, pick = lep_pick
        rel = lep[pick] / (np.median(lep) + 1e-12)
        return np.array([k.mean(), float((k * rel).mean()) / 10.0, 1.0])

    # ================================================================ training
    def apply_step(self, st: Student, idx: np.ndarray, absorb: bool = True) -> None:
        b = self.buf.batch(idx)
        g = recipe_grads(self.cfg.loss, st, b, self.beta(b["task"]), self.cfg.K)
        st.adam(g)
        if absorb:
            self.buf.d["uses"][idx] += 1
            new = idx[~self.buf.d["absorbed"][idx]]
            if len(new):
                ph = self.buf.d["phi"][new]
                kap = self.kappa_at(ph, self.buf.d["aT"][new]) if self.cfg.loss != "dagger_mse" else np.full(len(new), 0.5)
                self.post.absorb(ph, kap)
                self.buf.d["absorbed"][new] = True

    def probe_loss(self, st: Student, recs: list) -> float:
        if not recs:
            return float("nan")
        phi = np.stack([r["phi"] for r in recs])
        aT = np.stack([r["aT"] for r in recs])
        q = np.stack([r["q"] for r in recs])
        if self.cfg.loss == "dagger_mse":
            return float(np.mean((phi @ st.U.T - (aT - 5)) ** 2))
        lp = st.logp_tf(phi, aT)
        return float((q * (np.log(np.maximum(q, 1e-12)) - lp)).sum(-1).mean())

    def true_gain(self, idx: np.ndarray) -> float:
        clone = self.student.copy()
        before = self.eval_kl(clone, small=True)
        self.apply_step(clone, idx, absorb=False)
        return before - self.eval_kl(clone, small=True)

    def train_window(self, window_ms: float) -> None:
        c = self.cfg
        if c.loss == "rlvr":
            return
        if window_ms < 0:
            self.acct["deadline_misses"] += 1
            return
        if c.budget == "bucket":
            self.bucket = min(self.bucket + c.budget_frac * self._elapsed_since_window, 3000.0)
        if self.horizon is not None:
            self.horizon.update_price(self.t_ms)
        spent = 0.0
        fwd = self.cost["fwd_prefix_ms"] + self.cost["train_sample_context_ms"] / 3
        while True:
            n_tr = len(self.buf)
            if n_tr == 0 or self.steps >= c.utd_cap * max(self.n_labels, 1):
                break
            if c.decision == "fixed" and self.steps >= c.fixed_utd * self.n_labels:
                break
            idx, over, feats = self.select(min(c.batch, n_tr))
            measure = False
            meas_ms = 0.0
            if c.decision == "calibrated" and len(self.V) >= 8:
                measure = self.n_jobs < 40 or self.n_jobs % 3 == 0
            if c.decision == "gap":
                over += len(idx) * fwd
            if c.decision == "calibrated" and feats is None:
                over += len(idx) * fwd
                feats = np.array([self.batch_kl(idx).mean(), 0.0, 1.0])
            if measure:
                meas_ms = 2 * len(self.V) * fwd
            if c.decision == "ema_probe":
                meas_ms = 2 * sum(len(v) for v in self.probe.values()) * fwd
            cost = self.step_ms + over + meas_ms
            if spent + cost > window_ms:
                break
            if c.budget == "bucket" and self.bucket < cost:
                break
            if self.horizon is not None and not self.horizon.can_spend(cost, self.t_ms):
                break
            price = self.horizon.price if self.horizon is not None else 0.0
            # ---------------- decide
            pred = float("nan")
            if c.decision in ("always", "fixed"):
                go = True
            elif c.decision == "gap":
                kl = self.batch_kl(idx).mean()
                fresh = np.nanmean(self.gap[self.seen]) if self.seen.any() else kl
                pred = kl - 0.5 * fresh
                go = pred > 0
            elif c.decision == "ema_probe":
                pred = self.ema_gain if self.ema_gain is not None else float("inf")
                go = pred > price * cost or self.rng.random() < 0.1
            elif c.decision == "calibrated":
                mean, sd = self.cal.predict(feats)
                pred = mean
                if self.horizon is not None:
                    self.horizon.observe_ratio(mean, cost)
                go = self.cal.n_updates < 20 or should_train(mean, sd, cost, price, c.z)
            elif c.decision == "oracle":
                pred = self.true_gain(idx)
                go = pred > price * cost
            else:
                raise ValueError(c.decision)
            if c.track_decisions and (self.n_jobs % 3 == 0):
                tg = pred if c.decision == "oracle" else self.true_gain(idx)
                self.track.append((pred, tg, cost, bool(go), price))
            self.n_jobs += 1
            self.acct["overhead_ms"] += over
            spent += over
            if not go:
                self.acct["skips"] += 1
                break
            # ---------------- run the step (+ paired measurement)
            if measure:
                b0 = self.probe_loss(self.student, list(self.V))
            if c.decision == "ema_probe":
                pr = [r for t in range(N_TASKS) if self.seen[t] for r in self.probe[t]]
                p0 = self.probe_loss(self.student, pr)
            self.apply_step(self.student, idx)
            self.steps += 1
            if measure:
                self.cal.update(feats, b0 - self.probe_loss(self.student, list(self.V)))
            if c.decision == "ema_probe":
                y = p0 - self.probe_loss(self.student, pr)
                if np.isfinite(y):
                    self.ema_gain = y if self.ema_gain is None else 0.8 * self.ema_gain + 0.2 * y
            self.acct["train_ms"] += self.step_ms
            self.acct["overhead_ms"] += meas_ms
            spent += self.step_ms + meas_ms
            if c.budget == "bucket":
                self.bucket -= cost
            if self.horizon is not None:
                self.horizon.charge(cost)

    def rlvr_update(self, traj: list, task: int, success: bool) -> None:
        if not traj:
            return
        phi = np.stack([x[0] for x in traj])
        a = np.stack([x[1] for x in traj])
        R = float(success)
        adv = R - self.rlvr_base[task]
        self.rlvr_base[task] = 0.9 * self.rlvr_base[task] + 0.1 * R
        p = np.exp(self.student.logp_tf(phi, a))
        gz = -adv * (onehot(a) - p)
        for _ in range(2):
            self.student.adam(self.student.grad_W([(phi, a, gz, np.ones(len(phi)))], len(phi)) + [None])
        self.steps += 2
        self.acct["train_ms"] += 2 * (self.cost["step_fixed_ms"] + len(phi) * self.cost["train_prefix_ms"])

    # ================================================================ stream
    def stream(self):
        rng = np.random.default_rng(70_000 + self.cfg.seed)
        segs = []
        for e, name in enumerate(("kitchen", "living_room", "study")):
            tasks = np.repeat(np.arange(e * N_FAM, (e + 1) * N_FAM), self.cfg.eps_per_task)
            segs.append((name, rng.permutation(tasks), False))
        segs.append(("mixed", rng.permutation(np.repeat(np.arange(N_TASKS), 3)), False))
        segs.append(("ood_style", rng.permutation(np.repeat(np.arange(2 * N_FAM), 3)), True))
        return segs

    def warm_start(self) -> None:
        rng = np.random.default_rng(80_000 + self.cfg.seed)
        tasks = np.repeat(np.arange(N_FAM), self.cfg.warm_episodes)
        for t in tasks:
            self.seen[t] = True
            ep = self.world.episodes([t], rng)
            while not ep.done[0]:
                rec = self.make_label(ep, rng)
                self.acct["teacher_queries"] += 1
                self.deliver(rec, "warm")
                self.target.append(rec["phi"])
                ep.step(rec["aT"][None], rng)
        n_warm = 4 * self.n_labels
        for _ in range(n_warm):
            idx = self.rng.choice(self.buf.slots(), min(self.cfg.batch, len(self.buf)), replace=False)
            self.apply_step(self.student, idx)
        self.steps = 0     # offline pretraining is not charged to the edge GPU

    def run(self) -> dict:
        c = self.cfg
        wall0 = time.perf_counter()
        self.warm_start()
        if c.loss == "rlvr":
            for st in self.handoff.tasks:
                st.phase = HandoffPhase.STUDENT_PRIMARY
        segs = self.stream()
        if c.budget == "horizon":
            n_eps = sum(len(s[1]) for s in segs)
            est = n_eps * 6.5 * (c.period_ms + 0.35 * c.teacher_median_ms)
            self.horizon = HorizonBudget(c.budget_frac * est, est, reserve_frac=0.2)
        ep_idx = 0
        self.record(0)
        for name, tasks, ood in segs:
            res = []
            for t in tasks:
                self.seen[t] = True
                res.append(self.episode(int(t), ood, name))
                ep_idx += 1
                if ep_idx % c.eval_every == 0:
                    self.record(ep_idx)
            self.seg_assist[name] = res
            self.record(ep_idx, tag=name)
        s = self.summary()
        s["wall_s"] = time.perf_counter() - wall0
        return s

    def episode(self, task: int, ood: bool, seg: str) -> bool:
        c = self.cfg
        erng = np.random.default_rng((90_000 + c.seed) * 1000 + int(self.t_ms) % 997 + task)
        ep = self.world.episodes([task], erng, ood=ood)
        student_acted = 0
        recent_student = deque(maxlen=self.handoff.cfg.hindsight_steps)
        traj = []
        while not ep.done[0]:
            self.flush_pending()
            phi = ep.features()
            self.target.append(phi[0])
            if c.loss == "dagger_mse":
                a_s = self.student.act_mse(phi)[0]
                ent = 0.0
            elif c.loss == "rlvr":
                a_s = self.student.decode(phi, rng=self.rng, greedy=False)[0][0]
                ent = 0.0
            else:
                a_idx, lps = self.student.decode(phi)
                a_s = a_idx[0]
                p = np.exp(lps[0])
                ent = float(-(p * lps[0]).sum(-1).mean())
            scores = {"entropy": ent}
            if self.handoff.phase(task) == HandoffPhase.STUDENT_PRIMARY:
                kap = self.kappa_at(phi) if c.loss not in ("dagger_mse", "rlvr") else np.array([0.5])
                scores["epistemic"] = float(self.post.variance(phi, kap)[0])
            dec = self.handoff.decide(task, scores)
            if ood and self.handoff.phase(task) == HandoffPhase.STUDENT_PRIMARY:
                self.ood_takeover[0] += dec.actor == "teacher"
                self.ood_takeover[1] += 1
            if dec.label is not None:
                rec = self.make_label(ep, erng)
                L = self.teacher_latency()
                self.acct["teacher_queries"] += 1
                self.acct["teacher_s"] += L / 1e3 * rec["n_cot"]
            if dec.actor == "teacher":
                a_exec = rec["aT"]
                step_time = L + c.period_ms
                self.acct["teacher_acted_steps"] += 1
                self.deliver(rec, dec.reason)
            else:
                a_exec = a_s
                step_time = c.period_ms
                student_acted += 1
                self.acct["student_steps"] += 1
                if dec.label == "async":
                    self.pending.append((self.t_ms + L, rec, dec.reason))
                elif self.handoff.cfg.query == "hybrid" and self.handoff.cfg.mode == "adaptive":
                    recent_student.append(self.make_label(ep, erng))   # hindsight candidate (sent only on failure)
                if c.loss == "rlvr":
                    traj.append((phi[0], a_s))
            window = step_time - self.inf_ms - c.guard_ms
            self._elapsed_since_window = step_time
            ep.step(np.asarray(a_exec)[None], erng)
            self.t_ms += step_time
            self.train_window(window)
        success = bool(ep.success[0])
        if c.loss == "rlvr":
            self.rlvr_update(traj, task, success)
        n_h = self.handoff.hindsight_budget(task, not success, student_acted)
        for rec in list(recent_student)[-n_h:] if n_h else []:
            L = self.teacher_latency()
            self.acct["teacher_queries"] += 1
            self.acct["teacher_s"] += L / 1e3
            self.pending.append((self.t_ms + L, rec, "hindsight"))
        self.handoff.end_episode(task, success, student_acted > 0)
        return success

    # ================================================================ summary
    def summary(self) -> dict:
        cp = self.checkpoints
        mixed, ood = cp.get("mixed", {}), cp.get("ood_style", {})
        kitchen_peak = cp.get("kitchen", {}).get("success_kitchen", float("nan"))
        out = {
            "config": asdict(self.cfg),
            "final_success": mixed.get("success_all"),
            "final_success_after_ood": ood.get("success_all"),
            "ood_success": ood.get("success_ood"),
            "ood_success_before": mixed.get("success_ood"),
            "auc_success": float(np.mean([r["success_all"] for r in self.curve])),
            "final_eval_kl": mixed.get("eval_kl_seen"),
            "forgetting_kitchen": kitchen_peak - mixed.get("success_kitchen", float("nan")),
            "labels": self.n_labels,
            "assisted_success": {k: float(np.mean(v)) for k, v in self.seg_assist.items()},
            "ood_teacher_takeover_frac": self.ood_takeover[0] / max(self.ood_takeover[1], 1),
            "robot_time_s": self.t_ms / 1e3,
            "gpu_s": (self.acct["train_ms"] + self.acct["overhead_ms"]) / 1e3,
            "steps": self.steps,
            "handoff": dict(self.handoff.counts),
            "phases_end": [self.handoff.tasks[t].phase.value for t in range(N_TASKS)],
            "costs": {"inference_ms": self.inf_ms, "step_ms": self.step_ms},
            "acct": self.acct,
            "curve": self.curve,
            "checkpoints": cp,
        }
        if self.track:
            out["decisions"] = decision_stats(self.track)
        return out


def decision_stats(track) -> dict:
    pred = np.array([t[0] for t in track], float)
    true = np.array([t[1] for t in track], float)
    cost = np.array([t[2] for t in track], float)
    go = np.array([t[3] for t in track], bool)
    price = np.array([t[4] for t in track], float)
    good = true > price * cost
    out = {"n": len(track), "trained_frac": float(go.mean()),
           "harmful_when_trained": float((true[go] <= 0).mean()) if go.any() else float("nan"),
           "precision": float(good[go].mean()) if go.any() else float("nan"),
           "recall": float(go[good].mean()) if good.any() else float("nan"),
           "good_frac": float(good.mean()),
           "mean_true_gain_trained": float(true[go].mean()) if go.any() else float("nan"),
           "mean_true_gain_skipped": float(true[~go].mean()) if (~go).any() else float("nan")}
    ok = np.isfinite(pred) & np.isfinite(true)
    if ok.sum() > 5 and np.std(pred[ok]) > 0:
        from edge_scheduler.metrics import spearman
        out["spearman"] = spearman(pred[ok], true[ok])
    return out


def run(cfg: RunConfig) -> dict:
    return Sim(cfg).run()
