"""Student policy (autoregressive softmax head over frozen features), every candidate OPD loss,
and the replay buffer variants.

The student mirrors the planned real one: a frozen "VLM" (here: World.features) feeding small
trainable heads that emit the 3 action tokens autoregressively (token j sees tokens < j). Loss
gradients are taken w.r.t. the logits and are exact (checked in tests/test_opd_sim.py).
"""
from __future__ import annotations

import numpy as np

from .world import A, B, VALS

LOSSES = ("dagger_mse", "dagger_ce", "fkl", "fkl_marginal", "rkl", "pg", "ramp", "ramp_jsd",
          "bestofk", "bestofk_nofallback", "skd", "rlvr")


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def onehot(idx: np.ndarray) -> np.ndarray:
    out = np.zeros(idx.shape + (B,))
    np.put_along_axis(out, idx[..., None], 1.0, axis=-1)
    return out


# ---------------------------------------------------------------- per-token gradients w.r.t. logits
def g_ce(p, t):                      # cross-entropy to a sampled token
    return p - onehot(t)


def g_fkl(p, q):                     # KL(q || p)
    return p - q


def g_rkl(p, q):                     # KL(p || q), exact over the 11 bins
    lr = np.log(np.maximum(p, 1e-12)) - np.log(np.maximum(q, 1e-6))
    return p * (lr - (p * lr).sum(-1, keepdims=True))


def g_jsd(p, q):                     # JSD(p, q) with equal weights
    m = 0.5 * (p + q)
    h = 0.5 * (np.log(np.maximum(p, 1e-12)) - np.log(np.maximum(m, 1e-12)))
    return p * (h - (p * h).sum(-1, keepdims=True))


def g_pg(p, q, a):                   # sampled-token reverse-KL policy gradient (needs only q[a])
    lp = np.log(np.maximum(np.take_along_axis(p, a[..., None], -1)[..., 0], 1e-12))
    lq = np.log(np.maximum(np.take_along_axis(q, a[..., None], -1)[..., 0], 1e-6))
    return (lp - lq)[..., None] * (onehot(a) - p)


class Student:
    def __init__(self, D: int, lr: float = 0.02, wd: float = 1e-4) -> None:
        self.D, self.lr, self.wd = D, lr, wd
        self.W = [np.zeros((B, D + B * j)) for j in range(A)]
        self.U = np.zeros((A, D))                         # regression head, only for DAgger-MSE
        self._m = [np.zeros_like(x) for x in self.params]
        self._v = [np.zeros_like(x) for x in self.params]
        self.t = 0

    @property
    def params(self):
        return self.W + [self.U]

    def copy(self) -> "Student":
        s = Student.__new__(Student)
        s.D, s.lr, s.wd, s.t = self.D, self.lr, self.wd, self.t
        s.W = [w.copy() for w in self.W]
        s.U = self.U.copy()
        s._m = [m.copy() for m in self._m]
        s._v = [v.copy() for v in self._v]
        return s

    @staticmethod
    def _psi(phi, prefix, j):
        if j == 0:
            return phi
        oh = onehot(prefix[:, :j]).reshape(len(phi), j * B)
        return np.concatenate([phi, oh], 1)

    def logp_tf(self, phi, prefix) -> np.ndarray:
        """Teacher-forced token log-probs at a given prefix -> (n, A, B)."""
        return np.stack([log_softmax(self._psi(phi, prefix, j) @ self.W[j].T) for j in range(A)], 1)

    def decode(self, phi, rng=None, greedy: bool = True, temp: float = 1.0):
        """Autoregressive decode -> (actions (n, A) bin indices, log-probs along the path (n, A, B))."""
        n = len(phi)
        idx = np.zeros((n, A), dtype=int)
        lps = np.empty((n, A, B))
        for j in range(A):
            lp = log_softmax(self._psi(phi, idx, j) @ self.W[j].T)
            lps[:, j] = lp
            if greedy:
                idx[:, j] = lp.argmax(-1)
            else:
                gum = -np.log(-np.log(rng.random((n, B)) + 1e-300) + 1e-300)
                idx[:, j] = (lp / temp + gum).argmax(-1)
        return idx, lps

    def act_mse(self, phi) -> np.ndarray:
        return (np.clip(np.rint(phi @ self.U.T), -5, 5) + 5).astype(int)

    def seq_logp(self, phi, prefix) -> np.ndarray:
        lp = self.logp_tf(phi, prefix)
        return np.take_along_axis(lp, prefix[..., None], -1)[..., 0].sum(-1)

    # ------------------------------------------------------------------ updates
    def grad_W(self, items, n: int):
        """items: (phi, prefix, gz (n, A, B), weight (n,)) -> gradient for each W[j], averaged over n."""
        G = [np.zeros_like(w) for w in self.W]
        for phi, prefix, gz, w in items:
            for j in range(A):
                G[j] += (gz[:, j, :] * w[:, None]).T @ self._psi(phi, prefix, j)
        return [g / n for g in G]

    def adam(self, grads) -> None:
        """grads: one array per param (None = no gradient for that param)."""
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


def recipe_grads(loss: str, st: Student, b: dict, beta: np.ndarray, K: int):
    """Gradients of one minibatch for the chosen recipe. b holds buffer fields for the batch."""
    phi, aT, q = b["phi"], b["aT"], b["q"]
    n = len(phi)
    ones = np.ones(n)
    items = []
    if loss == "dagger_mse":
        err = phi @ st.U.T - VALS[aT]
        return [None] * A + [2.0 * err.T @ phi / n]
    if loss in ("dagger_ce", "fkl", "fkl_marginal", "ramp", "ramp_jsd"):
        p = np.exp(st.logp_tf(phi, aT))
        if loss == "dagger_ce":
            gz = g_ce(p, aT)
        elif loss == "fkl_marginal":
            gz = g_fkl(p, b["qm"])
        else:
            gz = g_fkl(p, q)
        w = (1.0 - beta) if loss.startswith("ramp") else ones
        items.append((phi, aT, gz, w))
    if loss in ("rkl", "pg", "ramp", "ramp_jsd"):
        cand, lp_old = b["cand"][:, :K], b["cand_lp"][:, :K]
        for k in range(K):
            pref = cand[:, k]
            lp = st.logp_tf(phi, pref)
            p = np.exp(lp)
            # clipped sequence-level importance weight: candidates were sampled by an older student
            lnow = np.take_along_axis(lp, pref[..., None], -1)[..., 0].sum(-1)
            iw = np.clip(np.exp(lnow - lp_old[:, k]), 0.0, 2.0) / K
            if loss == "pg":
                gz = g_pg(p, q, pref)
            elif loss == "ramp_jsd":
                gz = g_jsd(p, q)
            else:
                gz = g_rkl(p, q)
            w = iw * (beta if loss.startswith("ramp") else 1.0)
            items.append((phi, pref, gz, w))
    if loss in ("bestofk", "bestofk_nofallback"):
        cand = b["cand"][:, :K]
        lq = np.log(np.maximum(q, 1e-6))
        sc = np.take_along_axis(lq[:, None], cand[..., None], -1)[..., 0].sum(-1)   # (n, K)
        best = cand[np.arange(n), sc.argmax(1)]
        if loss == "bestofk":   # fall back to the teacher's action if no candidate is close
            lT = np.take_along_axis(lq, aT[..., None], -1)[..., 0].sum(-1)
            bad = sc.max(1) < lT - 2.0
            best = np.where(bad[:, None], aT, best)
        p = np.exp(st.logp_tf(phi, best))
        items.append((phi, best, g_ce(p, best), ones))
    if loss == "skd":
        pref = b["cand"][:, 0].copy()
        reject = np.take_along_axis(q, pref[..., None], -1)[..., 0] < 0.05   # token outside teacher's top mass
        pref = np.where(reject, aT, pref)
        p = np.exp(st.logp_tf(phi, pref))
        items.append((phi, pref, g_fkl(p, q), ones))
    return st.grad_W(items, n) + [None]


# ---------------------------------------------------------------- replay buffer
class Buffer:
    """Recent window (always kept) + long-term store with an eviction policy.

    policy: window (no long-term store) | fifo | reservoir | balanced (per-task quota) |
            lepig (evict the sample whose information is most redundant) | unbounded
    """

    FIELDS = ("phi", "aT", "q", "qm", "cand", "cand_lp", "task", "t_label", "uses", "absorbed")

    def __init__(self, D: int, K: int, policy: str = "reservoir", capacity: int = 600, recent: int = 64,
                 rng=None, max_total: int = 6000) -> None:
        self.policy, self.recent = policy, recent
        self.cap = 0 if policy == "window" else (max_total if policy == "unbounded" else capacity)
        size = self.cap + recent
        self.d = {
            "phi": np.zeros((size, D)), "aT": np.zeros((size, A), int), "q": np.zeros((size, A, B)),
            "qm": np.zeros((size, A, B)), "cand": np.zeros((size, K, A), int), "cand_lp": np.zeros((size, K)),
            "task": np.zeros(size, int), "t_label": np.zeros(size), "uses": np.zeros(size, int),
            "absorbed": np.zeros(size, bool)}
        self.valid = np.zeros(size, bool)
        self.recent_slots = list(range(self.cap, self.cap + recent))   # ring for newest labels
        self.recent_order: list[int] = []
        self.n_seen_store = 0
        self.rng = rng or np.random.default_rng(0)
        self.info_score = None          # callable(slots) -> redundancy-aware info, for policy="lepig"

    def __len__(self) -> int:
        return int(self.valid.sum())

    def slots(self) -> np.ndarray:
        return np.flatnonzero(self.valid)

    def _write(self, slot: int, rec: dict) -> None:
        for k in self.FIELDS:
            if k in rec:
                self.d[k][slot] = rec[k]
        self.d["uses"][slot] = 0
        self.d["absorbed"][slot] = False
        self.valid[slot] = True

    def _read(self, slot: int) -> dict:
        return {k: self.d[k][slot].copy() for k in self.FIELDS}

    def add(self, rec: dict) -> None:
        free = [s for s in self.recent_slots if not self.valid[s]]
        if free:
            slot = free[0]
        else:   # the oldest recent sample graduates to the long-term store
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
        elif self.policy == "fifo" or self.policy == "unbounded":
            slot = int(store[np.argmin(self.d["t_label"][store])])
        elif self.policy == "reservoir":
            j = self.rng.integers(0, self.n_seen_store)
            if j >= self.cap:
                return
            slot = int(store[j])
        elif self.policy == "balanced":
            tasks, counts = np.unique(self.d["task"][store], return_counts=True)
            if counts.size and rec["task"] in tasks and counts[tasks == rec["task"]][0] >= counts.max():
                cand = store[self.d["task"][store] == rec["task"]]
            else:
                cand = store[self.d["task"][store] == tasks[counts.argmax()]]
            slot = int(self.rng.choice(cand))
        elif self.policy == "lepig":
            sc = self.info_score(store)
            slot = int(store[np.argmin(sc)])
        else:
            raise ValueError(self.policy)
        self._write(slot, rec)

    def batch(self, idx: np.ndarray) -> dict:
        return {k: self.d[k][idx] for k in self.FIELDS}
