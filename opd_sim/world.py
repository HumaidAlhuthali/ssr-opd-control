"""LIBERO-like continual task stream with a PEAR-like teacher (fast parametric CPU stand-in).

This is NOT LIBERO and NOT PEAR. It keeps the properties that decide the training recipe:

* Macro actions like PEAR's: one continuous end-effector delta per decision (dx, dy, dz in cm,
  clipped to [-5, 5]); the student head is a Gaussian mixture like the real ConditionalMacroHead.
* 3 visually different scenes x 4 related task families = 12 tasks (pick-place, pick-place over or
  around a wall, push, stack). Families share skills; scenes shift the workspace and the "visual
  style" features (domain shift); task conventions conflict (push approaches from the side, stack
  from above), so training on one task can hurt another.
* A stochastic reasoning teacher: its reasoning r picks one valid mode (around the wall left /
  right / over the top), and its action tokens are sharp *given* r. So the teacher's marginal is
  multimodal while every label is unimodal. Scoring an action under PEAR is only possible given
  one sampled trace (log N(a; mu_r, sigma^2)), which is not the marginal probability.
  The teacher also blunders sometimes (success ~75-90%).
* Compounding error: the student's own mistakes move it to states the teacher never visits;
  crossing the wall where it is not cleared is a collision (failure).
* An OOD shift: a never-seen visual style, to test whether the student falls back to the teacher.
"""
from __future__ import annotations

import numpy as np

A, B = 3, 11
VALS = np.arange(B, dtype=float) - 5.0
FAMILIES = ("pick_place", "wall_transfer", "push", "stack")
ENVS = ("kitchen", "living_room", "study")
N_FAM, N_ENV = len(FAMILIES), len(ENVS)
N_TASKS = N_FAM * N_ENV
N_PHASES = np.array([2, 2, 2, 4])
FAM_EMB = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 1]], float)
MAX_STEPS = 16
GRASP_SPEED = 3.0   # approaching a grasp subgoal faster than this knocks the object over
TOL = 1.0
N_MODES = 4          # 0: direct, 1: around left, 2: around right, 3: over the top
D_IN = 21


def task_name(t: int) -> str:
    return f"{ENVS[t // N_FAM]}/{FAMILIES[t % N_FAM]}"


def disc_gauss(mu: np.ndarray, sigma: float) -> np.ndarray:
    """Discretized Gaussian over the 11 bins, broadcast over mu's shape -> (..., B)."""
    z = -0.5 * ((VALS - mu[..., None]) / sigma) ** 2
    z -= z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


class World:
    def __init__(self, seed: int, rff_dim: int = 320, lengthscale: float = 0.9, teacher_sigma: float = 0.55,
                 blunder=(0.06, 0.08, 0.05, 0.05), exec_noise: float = 0.25) -> None:
        rng = np.random.default_rng(10_000 + seed)
        self.env_center = np.array([[0.0, 0.0, 0.0], [6.0, -5.0, 0.0], [-5.0, 6.0, 1.0]])
        st = rng.standard_normal((N_ENV, 3))
        self.env_style = 1.2 * st / np.linalg.norm(st, axis=1, keepdims=True)
        o = rng.standard_normal(3)
        self.ood_style = 1.6 * o / np.linalg.norm(o)
        self.Omega = rng.standard_normal((D_IN, rff_dim)) / lengthscale
        self.phase_off = rng.uniform(0, 2 * np.pi, rff_dim)
        self.rff_dim = rff_dim
        self.D = 1 + D_IN + 96 + rff_dim
        self.sigma = teacher_sigma
        self.blunder = np.asarray(blunder)
        self.exec_noise = exec_noise

    def episodes(self, tasks, rng, ood: bool = False) -> "Episodes":
        return Episodes(self, np.asarray(tasks, dtype=int), rng, ood)


class Episodes:
    """A vectorized batch of episodes (n robots / starts stepping in lockstep)."""

    def __init__(self, w: World, tasks: np.ndarray, rng, ood: bool) -> None:
        n = len(tasks)
        self.w, self.task = w, tasks
        self.env, self.fam = tasks // N_FAM, tasks % N_FAM
        c = w.env_center[self.env]
        u = lambda lo, hi: rng.uniform(lo, hi, n)  # noqa: E731
        self.g = c + np.stack([u(-7, -3), u(-4, 4), u(6, 10)], 1)
        self.obj = c + np.stack([u(-10, -5), u(-5, 5), np.zeros(n)], 1)
        self.tgt = c + np.stack([u(5, 10), u(-5, 5), np.zeros(n)], 1)
        self.wall = np.stack([c[:, 0] + u(-1, 1), (self.obj[:, 1] + self.tgt[:, 1]) / 2 + u(-1, 1),
                              np.full(n, 2.5), c[:, 2] + 4.0], 1)          # xw, yc, half-width, height
        self.has_wall = self.fam == 1
        style = w.ood_style[None, :] if ood else w.env_style[self.env]
        self.style = style + 0.1 * rng.standard_normal((n, 3))
        self.phase = np.zeros(n, dtype=int)
        self.t = np.zeros(n, dtype=int)
        self.done = np.zeros(n, dtype=bool)
        self.success = np.zeros(n, dtype=bool)
        self.collided = np.zeros(n, dtype=bool)

    def __len__(self) -> int:
        return len(self.task)

    # ------------------------------------------------------------------ task logic
    def subgoal(self) -> np.ndarray:
        f, p, sg = self.fam, self.phase, self.tgt.copy()
        m = (f <= 1) & (p == 0)
        sg[m] = self.obj[m]
        m = f == 2
        sg[m & (p == 0)] = self.obj[m & (p == 0)] + [-3.0, 0, 0]
        sg[m & (p >= 1)] = self.obj[m & (p >= 1)] + [5.0, 0, 0]
        m = f == 3
        sg[m & (p == 0)] = self.obj[m & (p == 0)] + [0, 0, 4.0]
        sg[m & (p == 1)] = self.obj[m & (p == 1)]
        sg[m & (p == 2)] = self.tgt[m & (p == 2)] + [0, 0, 4.0]
        return sg

    def grasp_phase(self) -> np.ndarray:
        f, p = self.fam, self.phase
        return ((f <= 1) & (p == 0)) | ((f == 3) & (p == 1))

    def teacher_modes(self) -> tuple[np.ndarray, np.ndarray]:
        """Mode means (n, N_MODES, A) and mode weights (n, N_MODES) of the teacher's reasoning."""
        n, g, sg = len(self), self.g, self.subgoal()
        base = np.clip(sg - g, -5, 5)
        near = self.grasp_phase() & (np.abs(sg - g).max(1) <= 4.0)
        base[near] = np.clip(base[near], -2.0, 2.0)   # slow down before grasping (limit: GRASP_SPEED)
        MU = np.repeat(base[:, None, :], N_MODES, axis=1)
        W = np.zeros((n, N_MODES))
        W[:, 0] = 1.0
        xw, yc, hw, h = self.wall.T
        act = self.has_wall & (self.phase == 1) & (g[:, 0] <= xw + 1.0)
        side = np.abs(g[:, 1] - yc) > hw + 0.5
        over = g[:, 2] > h + 0.5
        pas = act & (side | over)
        i = pas & side & ~over
        MU[i, 0, 1] = 0.0                                    # hold the cleared side until past the wall
        i = pas & over
        MU[i, 0, 2] = np.maximum(MU[i, 0, 2], 0.0)           # don't descend until past the wall
        blk = act & ~pas
        if blk.any():
            ax = np.clip(xw - 1.0 - g[:, 0], -5, 5)
            yl, yr, zo = yc - hw - 1.5, yc + hw + 1.5, h + 1.5
            MU[blk, 1] = np.stack([ax, np.clip(yl - g[:, 1], -5, 5), np.zeros(n)], 1)[blk]
            MU[blk, 2] = np.stack([ax, np.clip(yr - g[:, 1], -5, 5), np.zeros(n)], 1)[blk]
            MU[blk, 3] = np.stack([ax, np.zeros(n), np.clip(zo - g[:, 2], -5, 5)], 1)[blk]
            d = np.stack([np.abs(g[:, 1] - yl), np.abs(g[:, 1] - yr), np.maximum(0.0, zo - g[:, 2])], 1)
            logit = -0.8 * d + np.log([1.0, 1.0, 0.6])
            ww = np.exp(logit - logit.max(1, keepdims=True))
            ww /= ww.sum(1, keepdims=True)
            W[blk] = 0.0
            W[blk, 1:] = ww[blk]
        return MU, W

    def teacher_query(self, rng, K: int = 1):
        """K independent PEAR-like rounds at each state (each = its own reasoning trace).
        -> draws (n, K, A) continuous actions, mu (n, K, A) the mode each trace chose (incl. blunders)."""
        MU, W = self.teacher_modes()
        n = len(self)
        draws, mus = np.empty((n, K, A)), np.empty((n, K, A))
        for k in range(K):
            r = (rng.random((n, 1)) > W.cumsum(1)).sum(1).clip(0, N_MODES - 1)
            mu = MU[np.arange(n), r].copy()
            bl = rng.random(n) < self.w.blunder[self.fam]
            if bl.any():
                dim = rng.integers(0, A, n)
                off = rng.choice([-4.0, -3.0, -2.0, 2.0, 3.0, 4.0], n)
                mu[bl, dim[bl]] = np.clip(mu[bl, dim[bl]] + off[bl], -5, 5)
            mus[:, k] = mu
            draws[:, k] = np.clip(mu + self.w.sigma * rng.standard_normal((n, A)), -5, 5)
        return draws, mus

    def teacher_logp(self, a: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """PEAR's score of action(s) a given ONE sampled reasoning trace (its chosen mode mu):
        log N(a; mu, sigma^2). This is not the marginal probability over reasoning traces."""
        s2 = self.w.sigma ** 2
        return -0.5 * (((a - mu) ** 2).sum(-1) / s2 + A * np.log(2 * np.pi * s2))

    def marginal_samples(self, rng, K: int = 4) -> np.ndarray:
        """Clean draws from the teacher's marginal over reasoning (no blunders), for evaluation."""
        MU, W = self.teacher_modes()
        n = len(self)
        out = np.empty((n, K, A))
        for k in range(K):
            r = (rng.random((n, 1)) > W.cumsum(1)).sum(1).clip(0, N_MODES - 1)
            out[:, k] = np.clip(MU[np.arange(n), r] + self.w.sigma * rng.standard_normal((n, A)), -5, 5)
        return out

    # ------------------------------------------------------------------ dynamics
    def step(self, a: np.ndarray, rng) -> None:
        act = ~self.done
        a = np.clip(a, -5, 5)
        new = self.g + a + self.w.exec_noise * rng.standard_normal(self.g.shape)
        xw, yc, hw, h = self.wall.T
        cross = self.has_wall & (self.g[:, 0] < xw) & (new[:, 0] >= xw)
        frac = np.where(cross, (xw - self.g[:, 0]) / np.maximum(new[:, 0] - self.g[:, 0], 1e-9), 0.0)
        at = self.g + frac[:, None] * (new - self.g)
        coll = act & cross & (np.abs(at[:, 1] - yc) <= hw) & (at[:, 2] <= h)
        self.g[act] = new[act]
        self.t[act] += 1
        reached = act & ~coll & (np.abs(self.g - self.subgoal()).max(1) <= TOL)
        knocked = reached & self.grasp_phase() & (np.abs(a).max(1) > GRASP_SPEED)
        coll = coll | knocked
        reached &= ~knocked
        self.phase[reached] += 1
        succ = act & (self.phase >= N_PHASES[self.fam])
        self.success |= succ
        self.collided |= coll
        self.done |= succ | coll | (self.t >= MAX_STEPS)

    # ------------------------------------------------------------------ perception (frozen "VLM")
    def features(self) -> np.ndarray:
        n, w = len(self), self.w
        d_obj = (self.g - self.obj) / 10.0
        d_tgt = (self.g - self.tgt) / 10.0
        wr = np.where(self.has_wall[:, None], (self.g - self.wall[:, [0, 1, 3]]) / 10.0, 0.0)
        ph = np.eye(4)[np.minimum(self.phase, 3)]
        x = np.concatenate([d_obj, d_tgt, wr, self.has_wall[:, None].astype(float), FAM_EMB[self.fam],
                            self.style, ph], 1)
        fp = (np.eye(N_FAM)[self.fam][:, :, None] * ph[:, None, :]).reshape(n, 16)   # family x phase
        gated = (fp[:, :, None] * np.concatenate([d_obj, d_tgt], 1)[:, None, :]).reshape(n, 96)
        rff = np.sqrt(2.0 / w.rff_dim) * np.cos(x @ w.Omega + w.phase_off)
        return np.concatenate([np.ones((n, 1)), x, gated, rff], 1)
