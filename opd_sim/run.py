"""One continual-OPD deployment run in the parametric simulator, calibrated to the team's 4090 setup.

Per macro decision: the frozen encoder + head runs on the 4090 (2.2B: ~85 ms, 500M: ~51 ms, measured),
physics is paused during proposals, the macro executes (~0.7 s of robot time). A PEAR round costs
~55 s (1 draw) / ~120 s (2 draws) of wall time and, co-located on the same 4090, blocks the GPU, so
every query costs robot time. Head updates run on CPU (~2 ms each, measured), so local compute is
never the binding constraint; teacher time and update *safety* are.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from edge_scheduler.gain_model import GainCalibrator, should_train
from edge_scheduler.lepig import FisherPosterior, greedy_select, lepig_scores
from edge_scheduler.metrics import spearman
from opd_control.handoff.controller import Decision, HandoffConfig, HandoffController, HandoffPhase

from .learner import NEEDS_SCORING, Buffer, Student, recipe_grads
from .world import A, N_FAM, N_TASKS, World

INFER_MS = {"2.2b": 85.0, "500m": 51.4}          # measured encoder+head on the RTX 4090
TEACHER_MS = {1: 55_000.0, 2: 120_000.0}         # PEAR round, 1 or 2 draws (measured K2 p50 ~134 s)


@dataclass
class RunConfig:
    seed: int = 0
    loss: str = "nll"                # see learner.LOSSES
    draws: int = 2                   # PEAR draws per labeled state (team uses 2)
    cands: int = 4                   # student candidates scored by PEAR (bestofk / rkl / ramp)
    beta_max: float = 0.7
    selection: str = "uniform"       # uniform | recent | balanced | error | nll | lepig | nll_lepig
    decision: str = "fixed"          # always | fixed | gap | ema_probe | calibrated | oracle
    utd_cap: float = 16.0            # max head updates per received label (every rule)
    fixed_utd: float = 4.0
    batch: int = 16
    promotion: str = "none"          # none (train the acting head) | gated (shadow head, prequential gate)
    gate_mode: str = "noninferior"   # noninferior (block only reliable regressions) | superior (require proof)
    handoff: str = "adaptive"        # adaptive | scheduled (the proposal's deterministic plan)
    query: str = "hybrid"            # audit | entropy | epistemic | ensemble | epistemic_async | hybrid | none
    query_rate: float = 0.15
    gate_signal: str = "laplace"     # laplace | ensemble: score behind the epistemic takeover gate
    buffer: str = "reservoir"        # window | fifo | reservoir | balanced | lepig | unbounded
    capacity: int = 200
    student_size: str = "2.2b"
    co_located: bool = False         # PEAR runs on a separate machine (never on the 4090)
    teacher: str = "remote_live"     # remote_live (networked, can take over) | offline_batch (labels per batch, no live link)
    batch_every: int = 8             # offline_batch: episodes between label hand-offs
    period_ms: float = 700.0
    eps_per_task: int = 6
    warm_demos: int = 2
    eval_every: int = 16
    n_eval_starts: int = 12
    lr: float = 0.05
    track_decisions: bool = False
    z: float = 0.5


class Sim:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = c = cfg
        self.rng = np.random.default_rng(c.seed)
        self.world = World(c.seed)
        D = self.world.D
        self.sigma_T = self.world.sigma
        self.shadow = Student(D, lr=c.lr, seed=c.seed)
        self.pg_lr = c.lr / 5                                        # policy-gradient objectives use a smaller step
        self.active = self.shadow if c.promotion == "none" else self.shadow.copy()
        self.post = FisherPosterior(D, prior_precision=1.0, forget=0.999)
        self.scoring = c.loss in NEEDS_SCORING
        self.buf = Buffer(D, c.draws, c.cands, c.buffer, c.capacity, rng=np.random.default_rng(c.seed + 7))
        self.buf.info_score = lambda slots: np.einsum("nd,dk,nk->n", self.buf.d["phi"][slots], self.post.S,
                                                      self.buf.d["phi"][slots])
        hc = HandoffConfig(mode=c.handoff, query=("none" if c.loss == "rlvr" else c.query), query_rate=c.query_rate)
        if hc.query == "ensemble":
            hc.query = "entropy"       # reuse the gate; the score passed in is the ensemble disagreement
            self.ensemble = [Student(D, lr=c.lr, seed=c.seed + 100 + i) for i in range(4)]
        elif c.gate_signal == "ensemble":
            self.ensemble = [Student(D, lr=c.lr, seed=c.seed + 100 + i) for i in range(4)]
        else:
            self.ensemble = None
        self.handoff = HandoffController(hc, N_TASKS)
        self.step_ms = 2.1 + 0.02 * c.batch          # measured CPU Adam update on the real head
        self.t_ms = 0.0
        self.n_labels = 0
        self.steps = 0
        self.pending: list = []
        self.target = deque(maxlen=128)
        self.gap = np.full(N_TASKS, np.nan)
        self.seen = np.zeros(N_TASKS, bool)
        self.V: deque = deque(maxlen=16)
        self.probe: dict[int, list] = {t: [] for t in range(N_TASKS)}
        self.cal = GainCalibrator(3, ridge=10.0, forget=0.995)
        self.ema_gain = None
        self.n_jobs = 0
        self.pdiff: deque = deque(maxlen=24)
        self.rlvr_base = np.zeros(N_TASKS)
        self.acct = {"cpu_train_ms": 0.0, "teacher_s": 0.0, "teacher_queries": 0, "teacher_acted": 0,
                     "student_acted": 0, "skips": 0, "promotions": 0, "promotion_rejects": 0, "lepig_cpu_ms": 0.0}
        self.track: list = []
        self.curve: list = []
        self.checkpoints: dict = {}
        self.seg_assist: dict = {}
        self.ood = [0, 0]
        self._build_eval()

    # ================================================================ evaluation (analysis only)
    def _build_eval(self) -> None:
        rng = np.random.default_rng(50_000 + self.cfg.seed)
        rows = {"phi": [], "a": [], "task": []}
        ep = self.world.episodes(np.repeat(np.arange(N_TASKS), 5), rng)
        while not ep.done.all():
            live = ~ep.done
            d, _ = ep.teacher_query(rng)
            rows["phi"].append(ep.features()[live])
            rows["a"].append(ep.marginal_samples(rng, 4)[live])
            rows["task"].append(ep.task[live])
            ep.step(d[:, 0], rng)
        self.ev = {k: np.concatenate(v) for k, v in rows.items()}
        sub = np.random.default_rng(1).permutation(len(self.ev["task"]))[:400]
        self.ev_small = {k: v[sub] for k, v in self.ev.items()}

    def eval_nll(self, st: Student, small: bool = False) -> float:
        """Mean NLL of clean teacher-marginal draws on teacher-visited held-out states of seen tasks
        (forward KL to the teacher's marginal, up to a constant). Analysis only, never shown to the agent."""
        ev = self.ev_small if small else self.ev
        m = self.seen[ev["task"]]
        if not m.any():
            return float("nan")
        phi, a, t = ev["phi"][m], ev["a"][m], ev["task"][m]
        nll = -np.mean([st.logp(phi, a[:, k]) for k in range(a.shape[1])], axis=0)
        return float(np.mean([nll[t == x].mean() for x in np.unique(t)]))

    def eval_success(self, st: Student, ood: bool = False) -> np.ndarray:
        n = self.cfg.n_eval_starts
        tasks = np.repeat(np.arange(2 * N_FAM if ood else N_TASKS), n)
        rng = np.random.default_rng(60_000 + self.cfg.seed + (1 if ood else 0))
        ep = self.world.episodes(tasks, rng, ood=ood)
        act = st.act_mse if self.cfg.loss == "mse" else st.act
        while not ep.done.all():
            ep.step(act(ep.features()), rng)
        return np.array([ep.success[tasks == t].mean() for t in np.unique(tasks)])

    def record(self, ep_idx: int, tag: str | None = None) -> None:
        succ = self.eval_success(self.active)
        row = {"episode": ep_idx, "labels": self.n_labels, "teacher_s": self.acct["teacher_s"],
               "robot_time_s": self.t_ms / 1e3, "steps": self.steps, "success_all": float(succ.mean()),
               "success_kitchen": float(succ[:N_FAM].mean()), "eval_nll": self.eval_nll(self.active)}
        if tag:
            row["success_ood"] = float(self.eval_success(self.active, ood=True).mean())
            row["per_task"] = succ.round(3).tolist()
            self.checkpoints[tag] = row
        self.curve.append(row)

    # ================================================================ helpers
    def beta(self, tasks) -> np.ndarray:
        if self.cfg.loss == "rkl":
            return np.ones(len(tasks))
        acc = np.array([self.handoff.tasks[t].acc for t in tasks])
        return self.cfg.beta_max * np.clip((acc - 0.3) / 0.5, 0.0, 1.0)

    def nll_of(self, st: Student, phi, draws, dvalid=None) -> np.ndarray:
        ll = np.stack([st.logp(phi, draws[:, k]) for k in range(draws.shape[1])], 1)
        if dvalid is None:
            return -ll.mean(1)
        return -(ll * dvalid).sum(1) / dvalid.sum(1).clip(1, None)

    def rec_loss(self, st: Student, recs: list) -> float:
        if not recs:
            return float("nan")
        phi = np.stack([r["phi"] for r in recs])
        draws = np.stack([r["draws"] for r in recs])
        if self.cfg.loss == "mse":
            return float(np.mean((phi @ st.U.T - draws[:, 0]) ** 2))
        return float(self.nll_of(st, phi, draws).mean())

    # ================================================================ labels
    def make_label(self, ep, rng) -> dict:
        draws, mus = ep.teacher_query(rng, self.cfg.draws)
        phi = ep.features()
        rec = {"phi": phi[0], "draws": draws[0], "dvalid": np.ones(self.cfg.draws, bool), "mu": mus[0, 0],
               "task": int(ep.task[0])}
        C = self.cfg.cands
        if self.scoring:
            cand = self.shadow.sample(np.repeat(phi, C, 0), self.rng)
            rec["cand"] = cand
            rec["cand_lp"] = self.shadow.logp(np.repeat(phi, C, 0), cand)
        return rec

    def teacher_latency(self) -> float:
        return TEACHER_MS[self.cfg.draws] * (1.05 if self.scoring else 1.0) * math.exp(0.4 * self.rng.standard_normal())

    def deliver(self, rec: dict, reason: str) -> None:
        """Label arrives: test-then-train (prequential) scoring, handoff update, promotion evidence, store."""
        c, t = self.cfg, rec["task"]
        self.n_labels += 1
        phi = rec["phi"][None]
        a_act = (self.active.act_mse if c.loss == "mse" else self.active.act)(phi)[0]
        accepted = bool(np.abs(a_act - rec["draws"][0]).max() <= 2.0)
        self.handoff.on_label(t, accepted, reason)
        d_pre = self.rec_loss(self.active, [rec])
        self.gap[t] = d_pre if np.isnan(self.gap[t]) else 0.9 * self.gap[t] + 0.1 * d_pre
        if c.promotion == "gated":
            self.pdiff.append(d_pre - self.rec_loss(self.shadow, [rec]))
            self.maybe_promote()
        rec["t_label"] = self.t_ms
        if c.decision == "ema_probe" and len(self.probe[t]) < 4:
            self.probe[t].append(rec)
            return
        if c.decision in ("calibrated", "chunked", "chunked_rollback") and self.n_labels % 4 == 0:
            if len(self.V) == self.V.maxlen:
                self.buf.add(self.V[0])
            self.V.append(rec)
            return
        self.buf.add(rec)

    def maybe_promote(self) -> None:
        """Deploy the shadow head only when fresh, never-trained-on labels say it is better."""
        if len(self.pdiff) < 8 or self.n_labels % 4:
            return
        d = np.array(self.pdiff)
        se = d.std(ddof=1) / math.sqrt(len(d)) + 1e-9
        t = d.mean() / se
        ok = t > 1.0 if self.cfg.gate_mode == "superior" else t >= -1.0
        if ok:
            self.active = self.shadow.copy()
            self.acct["promotions"] += 1
            self.pdiff.clear()
        else:
            self.acct["promotion_rejects"] += 1

    def flush_pending(self) -> None:
        keep = []
        for arr, rec, reason in self.pending:
            if arr <= self.t_ms:
                self.deliver(rec, reason)
            else:
                keep.append((arr, rec, reason))
        self.pending = keep

    # ================================================================ selection
    def select(self, n_pick: int):
        c, d = self.cfg, self.buf.d
        slots = self.buf.slots()
        if len(slots) <= n_pick:
            return slots, None
        sel = c.selection
        if sel == "uniform":
            return self.rng.choice(slots, n_pick, replace=False), None
        if sel == "recent":
            rec = np.array(self.buf.recent_order[-(n_pick // 2):])
            rest = np.setdiff1d(slots, rec)
            return np.concatenate([rec, self.rng.choice(rest, min(n_pick - len(rec), len(rest)), replace=False)]), None
        if sel == "balanced":
            tasks = d["task"][slots]
            ut = self.rng.permutation(np.unique(tasks))
            out = [self.rng.choice(slots[tasks == ut[i % len(ut)]]) for i in range(n_pick)]
            return np.array(out), None
        pool = self.rng.choice(slots, min(len(slots), 4 * n_pick), replace=False)
        phi = d["phi"][pool]
        if sel == "error":
            sc = ((self.shadow.act(phi) - d["draws"][pool, 0]) ** 2).sum(-1)
            return self.rng.choice(pool, n_pick, replace=False, p=(sc + 1e-3) / (sc + 1e-3).sum()), None
        nll = self.nll_of(self.shadow, phi, d["draws"][pool], d["dvalid"][pool])
        gap = np.maximum(nll - nll.min(), 0.0) + 1e-3
        if sel == "nll":
            idx = self.rng.choice(pool, n_pick, replace=False, p=gap / gap.sum())
            pos = {s: i for i, s in enumerate(pool)}
            return idx, np.array([gap[[pos[s] for s in idx]].mean(), 0.0, 1.0])
        t0 = time.perf_counter()
        phi_t = np.array(self.target)
        k_t, k_c = self.shadow.kappa(phi_t), self.shadow.kappa(phi)
        pick = greedy_select(self.post.S, phi, k_c, phi_t, k_t, n_pick, weight=None if sel == "lepig" else gap)
        feats = None
        if c.decision == "calibrated":
            lep = lepig_scores(self.post.S, phi, k_c, phi_t, k_t)
            rel = lep[pick] / (np.median(lep) + 1e-12)
            feats = np.array([gap[pick].mean(), float((gap[pick] * rel).mean()) / 10.0, 1.0])
        self.acct["lepig_cpu_ms"] += (time.perf_counter() - t0) * 1e3
        return pool[pick], feats

    # ================================================================ training
    def apply_step(self, st: Student, idx: np.ndarray, absorb: bool = True, loss: str | None = None) -> None:
        b = self.buf.batch(idx)
        loss = loss or self.cfg.loss
        st.lr = self.pg_lr if loss == "rkl" else self.cfg.lr
        st.adam(recipe_grads(loss, st, b, self.beta(b["task"]), self.sigma_T))
        if absorb:
            self.buf.d["uses"][idx] += 1
            new = idx[~self.buf.d["absorbed"][idx]]
            if len(new):
                ph = self.buf.d["phi"][new]
                self.post.absorb(ph, self.shadow.kappa(ph))
                self.buf.d["absorbed"][new] = True
            if self.ensemble is not None:                         # online bootstrap (Poisson(1) weights)
                for h in self.ensemble:
                    w = self.rng.poisson(1.0, len(idx))
                    if w.sum():
                        h.adam(recipe_grads("nll", h, self.buf.batch(np.repeat(idx, w)), np.zeros(int(w.sum())),
                                            self.sigma_T))

    def true_gain(self, idx) -> float:
        clone = self.shadow.copy()
        before = self.eval_nll(clone, small=True)
        self.apply_step(clone, idx, absorb=False)
        return before - self.eval_nll(clone, small=True)

    def train_round(self) -> None:
        """Run head updates now (CPU, between macro decisions) until the decision rule says stop."""
        c = self.cfg
        if c.loss == "rlvr":
            return
        if c.decision in ("chunked", "chunked_rollback"):
            return self.train_chunks(rollback=c.decision == "chunked_rollback")
        while len(self.buf) and self.steps < c.utd_cap * max(self.n_labels, 1):
            if c.decision == "fixed" and self.steps >= c.fixed_utd * self.n_labels:
                break
            idx, feats = self.select(min(c.batch, len(self.buf)))
            measure = c.decision == "calibrated" and len(self.V) >= 8 and (self.n_jobs < 40 or self.n_jobs % 3 == 0)
            pred = float("nan")
            if c.decision in ("always", "fixed"):
                go = True
            elif c.decision == "gap":
                b = self.buf.batch(idx)
                cur = self.rec_loss(self.shadow, [{"phi": b["phi"][i], "draws": b["draws"][i]} for i in range(len(idx))])
                fresh = float(np.nanmean(self.gap[self.seen]))
                pred = cur - (fresh - 1.0)            # stop once the batch is fit well below fresh-label loss
                go = pred > 0
            elif c.decision == "ema_probe":
                pred = self.ema_gain if self.ema_gain is not None else float("inf")
                go = pred > 0 or self.rng.random() < 0.1
            elif c.decision == "calibrated":
                if feats is None:
                    b = self.buf.batch(idx)
                    feats = np.array([float(self.nll_of(self.shadow, b["phi"], b["draws"], b["dvalid"]).mean()), 0.0, 1.0])
                mean, sd = self.cal.predict(feats)
                pred = mean
                go = self.cal.n_updates < 20 or should_train(mean, sd, self.step_ms, 0.0, c.z)
            elif c.decision == "oracle":
                pred = self.true_gain(idx)
                go = pred > 0
            else:
                raise ValueError(c.decision)
            if c.track_decisions and self.n_jobs % 3 == 0:
                self.track.append((pred, pred if c.decision == "oracle" else self.true_gain(idx), bool(go)))
            self.n_jobs += 1
            if not go:
                self.acct["skips"] += 1
                break
            if measure:
                b0 = self.rec_loss(self.shadow, list(self.V))
            if c.decision == "ema_probe":
                pr = [r for t in range(N_TASKS) if self.seen[t] for r in self.probe[t]]
                p0 = self.rec_loss(self.shadow, pr)
            self.apply_step(self.shadow, idx)
            self.steps += 1
            self.acct["cpu_train_ms"] += self.step_ms
            if measure:
                self.cal.update(feats, b0 - self.rec_loss(self.shadow, list(self.V)))
            if c.decision == "ema_probe" and pr:
                y = p0 - self.rec_loss(self.shadow, pr)
                self.ema_gain = y if self.ema_gain is None else 0.8 * self.ema_gain + 0.2 * y

    def train_chunks(self, rollback: bool, chunk: int = 25, min_new: int = 4) -> None:
        """Round-level decision (what experiments/real/fit_arm.py does): after >= min_new new labels,
        train in chunks; keep going while fresh held-out labels (V) improve, up to utd_cap per label.
        With rollback, a chunk that made V worse is undone."""
        c = self.cfg
        if self.n_labels - getattr(self, "_last_round", 0) < min_new or len(self.V) < 8 or not len(self.buf):
            if len(self.V) < 8 and self.steps < c.fixed_utd * self.n_labels and len(self.buf):   # cold start: fixed
                for _ in range(int(c.fixed_utd * self.n_labels - self.steps)):
                    self.apply_step(self.shadow, self.select(min(c.batch, len(self.buf)))[0])
                    self.steps += 1
                    self.acct["cpu_train_ms"] += self.step_ms
            return
        self._last_round = self.n_labels
        while self.steps < c.utd_cap * self.n_labels:
            before = self.rec_loss(self.shadow, list(self.V))
            saved = self.shadow.copy() if rollback else None
            for _ in range(chunk):
                self.apply_step(self.shadow, self.select(min(c.batch, len(self.buf)))[0])
                self.steps += 1
                self.acct["cpu_train_ms"] += self.step_ms
            if self.rec_loss(self.shadow, list(self.V)) >= before:
                if rollback:
                    saved.t = self.shadow.t
                    self.shadow = saved
                    if c.promotion == "none":
                        self.active = self.shadow
                self.acct["skips"] += 1
                break

    def rlvr_update(self, traj, task, success) -> None:
        if not traj:
            return
        phi = np.stack([x[0] for x in traj])
        a = np.stack([x[1] for x in traj])
        adv = float(success) - self.rlvr_base[task]
        self.rlvr_base[task] = 0.9 * self.rlvr_base[task] + 0.1 * float(success)
        adv = float(np.clip(adv, -1.0, 1.0)) * 0.2                  # small, clipped policy-gradient steps
        self.shadow.lr = self.pg_lr
        for _ in range(2):
            gW, gV, gl = self.shadow.grad_logp(phi, a, np.full(len(a), adv))
            self.shadow.adam([-gW / len(a), -gV / len(a), -gl / len(a), None])
        self.steps += 2

    # ================================================================ stream
    def stream(self):
        rng = np.random.default_rng(70_000 + self.cfg.seed)
        segs = []
        for e, name in enumerate(("kitchen", "living_room", "study")):
            segs.append((name, rng.permutation(np.repeat(np.arange(e * N_FAM, (e + 1) * N_FAM), self.cfg.eps_per_task)), False))
        segs.append(("mixed", rng.permutation(np.repeat(np.arange(N_TASKS), 2)), False))
        segs.append(("ood_style", rng.permutation(np.repeat(np.arange(2 * N_FAM), 2)), True))
        return segs

    def warm_start(self) -> None:
        """Offline PEAR demonstrations on the first scene (the team's 2-demo initialization)."""
        rng = np.random.default_rng(80_000 + self.cfg.seed)
        for t in np.repeat(np.arange(N_FAM), self.cfg.warm_demos):
            self.seen[t] = True
            ep = self.world.episodes([t], rng)
            while not ep.done[0]:
                rec = self.make_label(ep, rng)
                self.acct["teacher_queries"] += 1
                self.deliver(rec, "warm")
                self.target.append(rec["phi"])
                ep.step(rec["draws"][0][None], rng)
        warm_loss = "mse" if self.cfg.loss == "mse" else "nll"     # every arm starts from demo fitting
        for _ in range(8 * self.n_labels):
            idx = self.rng.choice(self.buf.slots(), min(self.cfg.batch, len(self.buf)), replace=False)
            self.apply_step(self.shadow, idx, loss=warm_loss)
        if self.cfg.promotion == "gated":
            self.active = self.shadow.copy()
        self.n_warm = self.n_labels

    def run(self) -> dict:
        w0 = time.perf_counter()
        self.warm_start()
        if self.cfg.loss == "rlvr":
            for st in self.handoff.tasks:
                st.phase = HandoffPhase.STUDENT_PRIMARY
        ep_idx = 0
        self.record(0)
        for name, tasks, ood in self.stream():
            res = []
            for t in tasks:
                self.seen[t] = True
                res.append(self.episode(int(t), ood))
                ep_idx += 1
                if self.cfg.teacher == "offline_batch" and ep_idx % self.cfg.batch_every == 0:
                    self.pending = [(0.0, r, why) for _, r, why in self.pending]   # labeled batch comes back
                    self.flush_pending()
                    self.train_round()
                if ep_idx % self.cfg.eval_every == 0:
                    self.record(ep_idx)
            self.seg_assist[name] = res
            self.record(ep_idx, tag=name)
        s = self.summary()
        s["wall_s"] = time.perf_counter() - w0
        return s

    def episode(self, task: int, ood: bool) -> bool:
        c = self.cfg
        erng = np.random.default_rng([90_000 + c.seed, int(self.t_ms) % 100_003, task])
        ep = self.world.episodes([task], erng, ood=ood)
        student_steps, traj = 0, []
        hind = deque(maxlen=self.handoff.cfg.hindsight_steps)
        while not ep.done[0]:
            self.flush_pending()
            phi = ep.features()
            self.target.append(phi[0])
            if c.loss == "rlvr":
                a_s = self.active.sample(phi, self.rng)[0]
            else:
                a_s = (self.active.act_mse if c.loss == "mse" else self.active.act)(phi)[0]
            scores = {}
            if self.handoff.phase(task) == HandoffPhase.STUDENT_PRIMARY:
                mu, logw, lsig = self.active.dist(phi)
                w = np.exp(logw[0])
                mbar = (w[:, None] * mu[0]).sum(0)
                scores["entropy"] = float((w * (((mu[0] - mbar) ** 2).sum(-1) + A * np.exp(2 * lsig))).sum())
                scores["epistemic"] = float(self.post.variance(phi, np.ones(1))[0])
                if self.ensemble is not None:
                    preds = np.stack([h.act(phi)[0] for h in self.ensemble])
                    key = "epistemic" if c.gate_signal == "ensemble" and c.query != "ensemble" else "entropy"
                    scores[key] = float(preds.var(0).sum())
            dec = self.handoff.decide(task, scores)
            if ood and self.handoff.phase(task) == HandoffPhase.STUDENT_PRIMARY:
                self.ood[0] += dec.actor == "teacher"
                self.ood[1] += 1
            halt = False
            if c.teacher == "offline_batch" and dec.actor == "teacher":
                # no live teacher: a takeover becomes "halt safely and queue this state"; teacher-led
                # phases become "student acts, every state queued for the next labeling batch"
                halt = dec.reason == "gate_takeover"
                dec = Decision("student", "async", dec.reason)
            step_ms = c.period_ms + INFER_MS[c.student_size]
            if dec.label is not None:
                rec = self.make_label(ep, erng)
                L = self.teacher_latency()
                self.acct["teacher_queries"] += 1
                self.acct["teacher_s"] += L / 1e3
                if dec.actor == "teacher" or c.co_located:
                    step_ms += L                       # robot waits: teacher acts, or GPU is busy with PEAR
            if dec.actor == "teacher":
                a_exec = rec["draws"][0]
                self.acct["teacher_acted"] += 1
                self.deliver(rec, dec.reason)
            else:
                a_exec = a_s
                student_steps += 1
                self.acct["student_acted"] += 1
                if dec.label == "async":
                    self.pending.append((math.inf if c.teacher == "offline_batch" else self.t_ms + L, rec, dec.reason))
                elif self.handoff.cfg.query == "hybrid" and self.handoff.cfg.mode == "adaptive":
                    hind.append(self.make_label(ep, erng))   # sent only if the episode fails
                if c.loss == "rlvr":
                    traj.append((phi[0], a_s))
            if halt:
                self.acct["halts"] = self.acct.get("halts", 0) + 1
                ep.done[0] = True                      # safe stop: counted as a failed deployment episode
                self.t_ms += step_ms
                break
            ep.step(np.asarray(a_exec)[None], erng)
            self.t_ms += step_ms
            self.train_round()
        success = bool(ep.success[0])
        if c.loss == "rlvr":
            self.rlvr_update(traj, task, success)
        n_h = self.handoff.hindsight_budget(task, not success, student_steps)
        for rec in (list(hind)[-n_h:] if n_h else []):
            L = self.teacher_latency()
            self.acct["teacher_queries"] += 1
            self.acct["teacher_s"] += L / 1e3
            if c.co_located:
                self.t_ms += L
            arr = math.inf if c.teacher == "offline_batch" else self.t_ms + (0 if c.co_located else L)
            self.pending.append((arr, rec, "hindsight"))
        self.handoff.end_episode(task, success, student_steps > 0)
        return success

    # ================================================================ summary
    def summary(self) -> dict:
        cp = self.checkpoints
        mixed, ood = cp.get("mixed", {}), cp.get("ood_style", {})
        out = {
            "config": asdict(self.cfg),
            "final_success": mixed.get("success_all"),
            "auc_success": float(np.mean([r["success_all"] for r in self.curve])),
            "ood_success_before": mixed.get("success_ood"),
            "ood_success_after": ood.get("success_ood"),
            "final_eval_nll": mixed.get("eval_nll"),
            "forgetting_kitchen": cp.get("kitchen", {}).get("success_kitchen", np.nan) - mixed.get("success_kitchen", np.nan),
            "labels": self.n_labels,
            "teacher_hours": self.acct["teacher_s"] / 3600,
            "robot_hours": self.t_ms / 3.6e6,
            "assisted_success": {k: float(np.mean(v)) for k, v in self.seg_assist.items()},
            "ood_takeover_frac": self.ood[0] / max(self.ood[1], 1),
            "steps": self.steps,
            "handoff": dict(self.handoff.counts),
            "phases_end": [self.handoff.tasks[t].phase.value for t in range(N_TASKS)],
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
    go = np.array([t[2] for t in track], bool)
    good = true > 0
    out = {"n": len(track), "trained_frac": float(go.mean()), "good_frac": float(good.mean()),
           "harmful_when_trained": float((~good[go]).mean()) if go.any() else float("nan"),
           "recall_of_good": float(go[good].mean()) if good.any() else float("nan"),
           "mean_gain_trained": float(true[go].mean()) if go.any() else float("nan"),
           "mean_gain_skipped": float(true[~go].mean()) if (~go).any() else float("nan")}
    ok = np.isfinite(pred) & np.isfinite(true)
    if ok.sum() > 5 and np.std(pred[ok]) > 0:
        out["spearman"] = spearman(list(pred[ok]), list(true[ok]))
    return out


def run(cfg: RunConfig) -> dict:
    return Sim(cfg).run()
