"""Last-layer Laplace (Fisher) posterior over the trainable head, and LEPIG scores.

Model-agnostic: it only needs, per sample, the trainable head's input features `phi` (for the real
student: the hidden state feeding the action-token adapters) and a curvature weight
`kappa = 1 - sum_b p_b^2` (the softmax Fisher diag(p) - pp^T, isotropic approximation).

    P = lambda0 * I + sum_i kappa_i phi_i phi_i^T          posterior precision (forget < 1 decays old data)
    S = P^-1
    var(x)   = kappa_x * phi_x^T S phi_x                    predictive epistemic variance (OOD / novelty)
    LEPIG(x) = mean_m kappa_m kappa_x (phi_m^T S phi_x)^2 / (1 + kappa_x phi_x^T S phi_x)

LEPIG(x) is the first-order drop in the predictive epistemic variance of a *target set* (states
the robot is actually visiting now) from absorbing x. It needs no label, so it can rank states
before the teacher is asked. Fisher information counts labels, not gradient steps: absorb each
sample once, when it is first trained on.
"""
from __future__ import annotations

import numpy as np


def softmax_kappa(probs: np.ndarray) -> np.ndarray:
    """kappa = 1 - sum p^2, averaged over every axis after the first except the last (bins)."""
    k = 1.0 - np.sum(probs * probs, axis=-1)
    return k.reshape(len(k), -1).mean(axis=1) if k.ndim > 1 else k


class FisherPosterior:
    def __init__(self, dim: int, prior_precision: float = 1.0, forget: float = 1.0,
                 refresh_every: int = 64) -> None:
        self.dim = dim
        self.prior = prior_precision
        self.forget = forget
        self.P = prior_precision * np.eye(dim)
        self.S = np.eye(dim) / prior_precision
        self.refresh_every = refresh_every
        self._since_refresh = 0
        self.n_absorbed = 0

    def absorb(self, phi: np.ndarray, kappa: np.ndarray) -> None:
        phi = np.atleast_2d(phi)
        kappa = np.clip(np.atleast_1d(kappa).astype(float), 1e-6, None)
        n = len(phi)
        if self.forget < 1.0:
            g = self.forget ** n
            # decay data precision toward the prior: P = prior*I + g*(P - prior*I)
            self.P = self.prior * np.eye(self.dim) + g * (self.P - self.prior * np.eye(self.dim))
            self._since_refresh = self.refresh_every  # decay changes S non-locally: refresh below
        self.P += (phi * kappa[:, None]).T @ phi
        self.n_absorbed += n
        self._since_refresh += n
        if self._since_refresh >= self.refresh_every:
            self.refresh()
        else:  # Woodbury: (P + Phi^T K Phi)^-1
            SP = self.S @ phi.T
            M = np.diag(1.0 / kappa) + phi @ SP
            self.S -= SP @ np.linalg.solve(M, SP.T)

    def refresh(self) -> None:
        self.S = np.linalg.inv(self.P)
        self.S = 0.5 * (self.S + self.S.T)
        self._since_refresh = 0

    def variance(self, phi: np.ndarray, kappa: np.ndarray) -> np.ndarray:
        phi = np.atleast_2d(phi)
        return np.atleast_1d(kappa) * np.einsum("nd,dk,nk->n", phi, self.S, phi)

    def lepig(self, phi_c: np.ndarray, kappa_c: np.ndarray, phi_t: np.ndarray, kappa_t: np.ndarray) -> np.ndarray:
        return lepig_scores(self.S, phi_c, kappa_c, phi_t, kappa_t)


def lepig_scores(S, phi_c, kappa_c, phi_t, kappa_t) -> np.ndarray:
    SPc = S @ phi_c.T                                    # (D, N)
    cross = phi_t @ SPc                                  # (M, N)
    quad = np.einsum("nd,dn->n", phi_c, SPc)             # (N,)
    num = (kappa_t[:, None] * (cross ** 2)).mean(axis=0) * kappa_c
    return num / (1.0 + kappa_c * quad)


def greedy_select(S, phi_c, kappa_c, phi_t, kappa_t, n_pick: int, weight: np.ndarray | None = None) -> np.ndarray:
    """Pick n_pick candidates maximizing weight * LEPIG, re-scoring after each pick with a rank-1
    posterior update, so near-duplicates of an already-picked sample lose value (batch diversity)."""
    N = len(phi_c)
    n_pick = min(n_pick, N)
    w = np.ones(N) if weight is None else np.asarray(weight, float)
    SPc = S @ phi_c.T
    T = phi_t @ SPc                                      # (M, N): phi_t^T S phi_c
    Q = phi_c @ SPc                                      # (N, N): phi_c^T S phi_c'
    picked = np.empty(n_pick, dtype=int)
    alive = np.ones(N, dtype=bool)
    for i in range(n_pick):
        quad = np.diag(Q)
        score = w * kappa_c * (kappa_t[:, None] * T ** 2).mean(axis=0) / (1.0 + kappa_c * quad)
        score[~alive] = -np.inf
        c = int(np.argmax(score))
        picked[i] = c
        alive[c] = False
        k = kappa_c[c] / (1.0 + kappa_c[c] * Q[c, c])
        ut, uc = T[:, c].copy(), Q[:, c].copy()
        T -= k * np.outer(ut, uc)
        Q -= k * np.outer(uc, uc)
    return picked
