"""New scheduler components: LEPIG posterior, gain calibrator, horizon budget, handoff controller,
simulator gradients, replay buffer, and the real-run promotion gate."""
import numpy as np
import pytest

from edge_scheduler.budgets import HorizonBudget
from edge_scheduler.gain_model import GainCalibrator, should_train
from edge_scheduler.lepig import FisherPosterior, greedy_select, lepig_scores
from opd_control.handoff.controller import HandoffConfig, HandoffController, HandoffPhase, QuantileGate
from opd_sim.learner import Buffer, Student, recipe_grads
from opd_sim.world import A, N_TASKS, World


def test_woodbury_matches_direct_inverse():
    rng = np.random.default_rng(0)
    post = FisherPosterior(12, prior_precision=2.0, refresh_every=10_000)
    for _ in range(5):
        phi, k = rng.standard_normal((3, 12)), rng.uniform(0.1, 1.0, 3)
        post.absorb(phi, k)
    assert np.allclose(post.S, np.linalg.inv(post.P), atol=1e-8)


def test_lepig_prefers_novel_directions_and_greedy_is_diverse():
    rng = np.random.default_rng(1)
    post = FisherPosterior(4)
    seen = np.tile([1.0, 0, 0, 0], (50, 1))
    post.absorb(seen, np.ones(50))
    cand = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
    target = np.array([[0, 1.0, 0, 0], [0, 0, 1.0, 0]])
    sc = lepig_scores(post.S, cand, np.ones(4), target, np.ones(2))
    assert sc[1] > 10 * sc[0]                                   # covered direction is worth little
    pick = greedy_select(post.S, cand, np.ones(4), target, np.ones(2), 2)
    assert set(pick) == {3, 1} or set(pick) == {3, 2}           # never both duplicates


def test_gain_calibrator_learns_linear_signal_and_rule():
    rng = np.random.default_rng(2)
    cal = GainCalibrator(2, ridge=1.0, forget=1.0)
    F, Y = [], []
    for _ in range(400):
        f = np.array([rng.uniform(0, 1), 1.0])
        y = 2.0 * f[0] - 0.5 + 0.05 * rng.standard_normal()
        cal.update(f, y)
        F.append(f)
        Y.append(y)
    F, Y = np.array(F), np.array(Y)
    assert np.allclose(cal.theta, np.linalg.solve(F.T @ F + np.eye(2), F.T @ Y))   # exact recursive ridge
    assert np.allclose(cal.theta, [2.0, -0.5], atol=0.1)
    m, sd = cal.predict(np.array([0.1, 1.0]))
    assert not should_train(m, sd, cost_ms=1.0, price=0.0)     # predicted harmful -> skip
    m, sd = cal.predict(np.array([0.9, 1.0]))
    assert should_train(m, sd, cost_ms=1.0, price=0.0)


def test_horizon_budget_caps_and_front_loads():
    hb = HorizonBudget(total_ms=1000, horizon_ms=100, reserve_frac=0.2)
    assert hb.can_spend(800, t_ms=0) and not hb.can_spend(801, t_ms=0)   # reserve held back early
    assert hb.can_spend(1000, t_ms=100)
    for g in np.linspace(1, 0.1, 40):
        hb.observe_ratio(g, 1.0)
    p0 = hb.price
    hb.charge(700)
    hb.update_price(t_ms=10)                                     # spent far ahead of target
    assert hb.price > p0


def test_quantile_gate_rate():
    rng = np.random.default_rng(3)
    g = QuantileGate(0.1, eta=0.05)
    fires = [g.check(rng.exponential()) for _ in range(20_000)]
    assert abs(np.mean(fires[5000:]) - 0.1) < 0.02


def test_handoff_scheduled_and_adaptive_regression():
    h = HandoffController(HandoffConfig(mode="scheduled", td_episodes=1, trial_share_step=1.0), 1)
    assert h.decide(0, {}).actor == "teacher"
    h.end_episode(0, True, False)
    assert h.phase(0) == HandoffPhase.STUDENT_TRIAL
    h.end_episode(0, True, True)
    assert h.phase(0) == HandoffPhase.STUDENT_PRIMARY
    a = HandoffController(HandoffConfig(mode="adaptive", query="audit"), 1)
    for _ in range(20):
        a.on_label(0, True, "warm")
    a.end_episode(0, True, False)
    a.end_episode(0, True, True)
    assert a.phase(0) == HandoffPhase.STUDENT_PRIMARY
    for _ in range(30):
        a.on_label(0, False, "audit")
    a.end_episode(0, False, True)
    assert a.phase(0) == HandoffPhase.STUDENT_TRIAL and a.counts["regressions"] == 1


@pytest.mark.parametrize("loss", ["nll", "accept_self", "bestofk"])
def test_mixture_logp_gradient_matches_finite_difference(loss):
    rng = np.random.default_rng(4)
    st = Student(6, seed=1)
    st.Wmu += 0.3 * rng.standard_normal(st.Wmu.shape)
    phi, a = rng.standard_normal((5, 6)), rng.uniform(-2, 2, (5, A))
    gW, _, _ = st.grad_logp(phi, a, np.ones(5))
    eps = 1e-6
    i, j = 2, 3
    st.Wmu[i, j] += eps
    up = st.logp(phi, a).sum()
    st.Wmu[i, j] -= 2 * eps
    dn = st.logp(phi, a).sum()
    st.Wmu[i, j] += eps
    assert np.isclose(gW[i, j], (up - dn) / (2 * eps), rtol=1e-4, atol=1e-6)
    b = {"phi": phi, "draws": a[:, None, :], "dvalid": np.ones((5, 1), bool), "mu": a,
         "cand": a[:, None, :] + 0.1, "cand_lp": st.logp(phi, a + 0.1)[:, None]}
    g = recipe_grads(loss, st, b, np.zeros(5), 0.55)
    assert all(np.all(np.isfinite(x)) for x in g if x is not None)


def test_buffer_policies_keep_capacity_and_balance():
    for policy in ("fifo", "reservoir", "balanced", "window"):
        buf = Buffer(4, 1, 1, policy, capacity=10, recent=4, rng=np.random.default_rng(0))
        for i in range(60):
            buf.add({"phi": np.ones(4) * i, "task": i % 3, "t_label": float(i)})
        assert len(buf) == (4 if policy == "window" else 14)
    buf = Buffer(4, 1, 1, "balanced", capacity=9, recent=1, rng=np.random.default_rng(0))
    for i in range(90):
        buf.add({"phi": np.zeros(4), "task": 0 if i < 80 else i % 3, "t_label": float(i)})
    tasks = buf.d["task"][buf.slots()]
    assert (tasks != 0).sum() >= 3                               # late tasks survive a long early task


def test_world_teacher_is_multimodal_only_at_walls():
    w = World(0)
    ep = w.episodes(np.arange(N_TASKS), np.random.default_rng(0))
    MU, W = ep.teacher_modes()
    assert np.allclose(W.sum(1), 1.0)
    assert (W[ep.fam != 1] [:, 1:] == 0).all()


def test_promotion_gate_rejects_regressions():
    from experiments.real.common import paired_gate
    rng = np.random.default_rng(5)
    parent = rng.uniform(1, 2, 12)
    assert paired_gate(parent, parent - 0.3 + 0.01 * rng.standard_normal(12))["promote"]
    assert not paired_gate(parent, parent + 0.3 + 0.01 * rng.standard_normal(12))["promote"]   # regression blocked
    assert paired_gate(parent, parent + 0.01 * rng.standard_normal(12))["promote"]              # no change: deploy
    assert not paired_gate(parent, parent + 0.01 * rng.standard_normal(12), mode="superior")["promote"]
    assert not paired_gate(parent[:3], parent[:3] - 1)["promote"]          # too few fresh labels
