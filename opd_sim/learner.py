"""Student policy (Gaussian-mixture macro-action head over frozen features), every candidate
training objective, and the replay buffer variants.

The head mirrors the real `ConditionalMacroHead` in spirit: frozen VLM features -> a mixture of
Gaussians over the macro action, decoded with the highest-weight component's mean (as the team
does), plus an optional deterministic MSE trunk. Simplification: linear in the frozen (random
Fourier) features instead of a 2-layer MLP. Gradients are exact (tests/test_opd_sim.py).

Objectives (all operate on labels PEAR can actually produce):
  mse          DAgger: regress the teacher's executed draw (MSE trunk)
  nll          sampled forward KL: maximize log-likelihood of the teacher's K draws (team's "NLL")
  accept_self  "speculative self-distillation": if the student's own action is within tolerance of a
               teacher draw, train on the student's action (on-support, low variance); else on the draw
  bestofk      selection-based (SSR-like): PEAR scores K student candidates given its trace; train on
               the best one, falling back to the teacher draw when none is close (needs a scoring endpoint)
  rkl          trace-conditioned reverse-KL policy gradient on K student candidates (needs scoring)
  ramp         (1-beta)*nll + beta*rkl, beta rising with measured competence
  rlvr         REINFORCE on episode success, no teacher after warm start
"""
from __future__ import annotations

import numpy as np

from .world import A

LOSSES = ("mse", "nll", "accept_self", "bestofk", "rkl", "ramp", "rlvr")
NEEDS_SCORING = {"bestofk", "rkl", "ramp"}
M = 3                          # mixture components
LOG2PI = np.log(2 * np.pi)


def logsumexp(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


class Student:
    def __init__(self, D: int, lr: float = 0.02, wd: float = 1e-4, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.D, self.lr, self.wd = D, lr, wd
        self.Wmu = 0.01 * rng.standard_normal((M * A, D))
        self.V = np.zeros((M, D))
        self.V[:, 0] = np.linspace(0.3, -0.3, M)        # break component symmetry (bias feature)
        self.lsig = np.zeros(M)                         # log std per component (cm)
        self.U = np.zeros((A, D))                       # deterministic MSE trunk
        self._m = [np.zeros_like(p) for p in self.params]
        self._v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    @property
    def params(self):
        return [self.Wmu, self.V, self.lsig, self.U]

    def copy(self) -> "Student":
        s = Student.__new__(Student)
        s.D, s.lr, s.wd, s.t = self.D, self.lr, self.wd, self.t
        s.Wmu, s.V, s.lsig, s.U = self.Wmu.copy(), self.V.copy(), self.lsig.copy(), self.U.copy()
        s._m = [m.copy() for m in self._m]
        s._v = [v.copy() for v in self._v]
        return s

    # ------------------------------------------------------------------ distribution
    def dist(self, phi):
        n = len(phi)
        mu = (phi @ self.Wmu.T).reshape(n, M, A)
        z = phi @ self.V.T
        logw = z - logsumexp(z)[:, None]
        lsig = np.clip(self.lsig, np.log(0.15), np.log(4.0))
        return mu, logw, lsig

    def _comp(self, phi, a):
        mu, logw, lsig = self.dist(phi)
        sig = np.exp(lsig)
        r = (a[:, None, :] - mu) / sig[None, :, None]
        comp = logw - 0.5 * (r ** 2).sum(-1) - A * lsig[None, :] - 0.5 * A * LOG2PI
        return comp, mu, logw, lsig, r

    def logp(self, phi, a) -> np.ndarray:
        return logsumexp(self._comp(phi, a)[0])

    def grad_logp(self, phi, a, w):
        """Gradients of sum_n w_n * log pi(a_n | phi_n) for (Wmu, V, lsig)."""
        comp, mu, logw, lsig, r = self._comp(phi, a)
        gam = np.exp(comp - logsumexp(comp)[:, None])                  # responsibilities
        sig = np.exp(lsig)
        dmu = gam[:, :, None] * r / sig[None, :, None]                 # d logp / d mu
        dz = gam - np.exp(logw)
        free = (self.lsig > np.log(0.15)) & (self.lsig < np.log(4.0))
        dls = (gam * ((r ** 2).sum(-1) - A)) * free[None, :]
        n = len(phi)
        gW = (w[:, None] * dmu.reshape(n, M * A)).T @ phi
        gV = (w[:, None] * dz).T @ phi
        gl = (w[:, None] * dls).sum(0)
        return gW, gV, gl

    def act(self, phi) -> np.ndarray:
        """Highest-weight component's mean (the team's decoding rule)."""
        mu, logw, _ = self.dist(phi)
        return np.clip(mu[np.arange(len(phi)), logw.argmax(1)], -5, 5)

    def act_mse(self, phi) -> np.ndarray:
        return np.clip(phi @ self.U.T, -5, 5)

    def sample(self, phi, rng) -> np.ndarray:
        mu, logw, lsig = self.dist(phi)
        n = len(phi)
        m = (rng.random((n, 1)) > np.exp(logw).cumsum(1)).sum(1).clip(0, M - 1)
        return np.clip(mu[np.arange(n), m] + np.exp(lsig[m])[:, None] * rng.standard_normal((n, A)), -5, 5)

    def kappa(self, phi) -> np.ndarray:
        """Fisher weight of the mean head: effective precision sum_m w_m / sigma_m^2."""
        _, logw, lsig = self.dist(phi)
        return (np.exp(logw) / np.exp(2 * lsig)[None, :]).sum(1)

    # ------------------------------------------------------------------ update
    def adam(self, grads) -> None:
        """grads: descent gradients per param (None = untouched)."""
        self.t += 1
        b1, b2 = 0.9, 0.999
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if g is None:
                continue
            g = g + self.wd * p
            self._m[i] = b1 * self._m[i] + (1 - b1) * g
            self._v[i] = b2 * self._v[i] + (1 - b2) * g * g
            mh = self._m[i] / (1 - b1 ** self.t)
            vh = self._v[i] / (1 - b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def teacher_logp(a, mu, sigma):
    return -0.5 * (((a - mu) ** 2).sum(-1) / sigma ** 2 + A * np.log(2 * np.pi * sigma ** 2))


def recipe_grads(loss: str, st: Student, b: dict, beta: np.ndarray, sigma_T: float, accept_tol: float = 1.5):
    """Descent gradients for one minibatch. b: phi (n,D), draws (n,K,A), dvalid (n,K), mu (n,A) of the
    first draw's trace, cand (n,C,A), cand_lp (n,C) old student log-probs of the candidates."""
    phi, draws, dv = b["phi"], b["draws"], b["dvalid"]
    n = len(phi)
    gW, gV, gl = np.zeros_like(st.Wmu), np.zeros_like(st.V), np.zeros_like(st.lsig)

    def add(a, w):
        nonlocal gW, gV, gl
        x, y, z = st.grad_logp(phi, a, w)
        gW -= x / n
        gV -= y / n
        gl -= z / n

    if loss == "mse":
        err = phi @ st.U.T - draws[:, 0]
        return [None, None, None, 2.0 * err.T @ phi / n]
    if loss in ("nll", "ramp"):
        k_valid = dv.sum(1).clip(1, None)
        for k in range(draws.shape[1]):
            w = dv[:, k] / k_valid
            if loss == "ramp":
                w = w * (1.0 - beta)
            add(draws[:, k], w)
    if loss == "accept_self":
        a_s = st.act(phi)
        close = (np.abs(a_s[:, None, :] - draws).max(-1) <= accept_tol) & dv
        target = np.where(close.any(1)[:, None], a_s, draws[:, 0])
        add(target, np.ones(n))
    if loss in ("rkl", "ramp"):
        cand, lp_old = b["cand"], b["cand_lp"]
        C = cand.shape[1]
        lq = np.stack([teacher_logp(cand[:, c], b["mu"], sigma_T) for c in range(C)], 1)
        lp = np.stack([st.logp(phi, cand[:, c]) for c in range(C)], 1)
        reward = lq - lp                                            # per-candidate reverse-KL reward
        adv = reward - reward.mean(1, keepdims=True)                # leave-mean-out baseline
        adv = adv / (adv.std() + 1e-6)                              # normalized advantages (standard PG safeguard)
        iw = np.clip(np.exp(np.minimum(lp - lp_old, 5.0)), 0.0, 2.0)
        scale = beta if loss == "ramp" else np.ones(n)
        for c in range(C):
            add(cand[:, c], scale * iw[:, c] * adv[:, c] / C)       # ascend adv * log pi
    if loss == "bestofk":
        cand = b["cand"]
        lq = np.stack([teacher_logp(cand[:, c], b["mu"], sigma_T) for c in range(cand.shape[1])], 1)
        best = cand[np.arange(n), lq.argmax(1)]
        lT = teacher_logp(draws[:, 0], b["mu"], sigma_T)
        target = np.where((lq.max(1) < lT - 2.0)[:, None], draws[:, 0], best)
        add(target, np.ones(n))
    return [gW, gV, gl, None]


# ---------------------------------------------------------------- replay buffer
class Buffer:
    """Recent window (always kept) + long-term store with an eviction policy.

    policy: window (no long-term store) | fifo | reservoir | balanced (per-task quota) |
            lepig (evict the most redundant sample: lowest posterior leverage) | unbounded
    """

    def __init__(self, D: int, K: int, C: int, policy: str = "reservoir", capacity: int = 200,
                 recent: int = 32, rng=None, max_total: int = 4000) -> None:
        self.policy, self.recent = policy, recent
        self.cap = 0 if policy == "window" else (max_total if policy == "unbounded" else capacity)
        size = self.cap + recent
        self.d = {"phi": np.zeros((size, D)), "draws": np.zeros((size, K, A)), "dvalid": np.zeros((size, K), bool),
                  "mu": np.zeros((size, A)), "cand": np.zeros((size, C, A)), "cand_lp": np.zeros((size, C)),
                  "task": np.zeros(size, int), "t_label": np.zeros(size), "uses": np.zeros(size, int),
                  "absorbed": np.zeros(size, bool)}
        self.valid = np.zeros(size, bool)
        self.recent_slots = list(range(self.cap, self.cap + recent))
        self.recent_order: list[int] = []
        self.n_seen_store = 0
        self.rng = rng or np.random.default_rng(0)
        self.info_score = None

    def __len__(self) -> int:
        return int(self.valid.sum())

    def slots(self) -> np.ndarray:
        return np.flatnonzero(self.valid)

    def _write(self, slot: int, rec: dict) -> None:
        for k in self.d:
            if k in rec:
                self.d[k][slot] = rec[k]
        self.d["uses"][slot] = 0
        self.d["absorbed"][slot] = rec.get("absorbed", False)
        self.valid[slot] = True

    def _read(self, slot: int) -> dict:
        return {k: self.d[k][slot].copy() for k in self.d}

    def add(self, rec: dict) -> None:
        free = [s for s in self.recent_slots if not self.valid[s]]
        if free:
            slot = free[0]
        else:
            slot = self.recent_order.pop(0)
            self._offer_store(self._read(slot))
        self._write(slot, rec)
        self.recent_order.append(slot)

    def _offer_store(self, rec: dict) -> None:
        if self.cap == 0:
            return
        self.n_seen_store += 1
        store = np.flatnonzero(self.valid[:self.cap])
        if len(store) < self.cap:
            slot = int(np.flatnonzero(~self.valid[:self.cap])[0])
        elif self.policy in ("fifo", "unbounded"):
            slot = int(store[np.argmin(self.d["t_label"][store])])
        elif self.policy == "reservoir":
            j = self.rng.integers(0, self.n_seen_store)
            if j >= self.cap:
                return
            slot = int(store[j])
        elif self.policy == "balanced":
            tasks, counts = np.unique(self.d["task"][store], return_counts=True)
            biggest = tasks[counts.argmax()]
            own = counts[tasks == rec["task"]]
            pick = rec["task"] if own.size and own[0] >= counts.max() else biggest
            slot = int(self.rng.choice(store[self.d["task"][store] == pick]))
        elif self.policy == "lepig":
            slot = int(store[np.argmin(self.info_score(store))])
        else:
            raise ValueError(self.policy)
        self._write(slot, rec)

    def batch(self, idx: np.ndarray) -> dict:
        return {k: self.d[k][idx] for k in self.d}
