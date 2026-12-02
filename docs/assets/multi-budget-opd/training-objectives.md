# Exact training objectives

These experiments freeze the base VLM and fit the action head. Its input includes VLM features, RGB thumbnails, robot proprioception and one previous transition. PEAR supplies action samples; it has up to twelve ledger transitions and can carry prior reasoning after an actually executed teacher action. Student inputs never include that reasoning or simulator object poses.

Let `a` be the six arm deltas normalized by `(20 cm, 20 cm, 20 cm, π rad, π rad, π rad)`, and let `g` be the gripper command's sign: close, hold or open. Both heads factor the action distribution as `pθ(g | x) pθ(a | g, x)`.

## DAgger-style MSE

The point target is the first PEAR draw. At each labeled state, the implemented loss is

$$
\ell_i^{\mathrm{MSE}}=\frac12\sum_{d=1}^6
\left(\frac{a_{i1,d}-\mu_{\theta,g_{i1},d}(x_i)}{s_d}\right)^2
-\log p_\theta(g_{i1}\mid x_i).
$$

Here `s = (0.25, 0.25, 0.25, 0.1, 0.1, 0.1)` in normalized units: 5 cm for XYZ and 0.314 rad for rotations. This is weighted arm MSE plus categorical gripper cross-entropy. It is equivalent to fixed-Gaussian arm NLL up to an additive constant. The second teacher sample is archived but excluded from this loss; on student states, the first draw is a point label and is not executed during collection.

## Distributional NLL

Each gripper class has a four-component diagonal Gaussian mixture for the arm. The loss averages the actual teacher draws at a state:

$$
\ell_i^{\mathrm{NLL}}=-\frac1{K_i}\sum_{k=1}^{K_i}
\left[\log p_\theta(g_{ik}\mid x_i)+
\log\sum_{m=1}^4 w_{\theta,m\mid g_{ik}}(x_i)
\mathcal N(a_{ik};\mu_{\theta,g_{ik},m}(x_i),
\operatorname{diag}\sigma_{\theta,g_{ik},m}^2(x_i))\right].
$$

The learned XYZ standard deviations are bounded to 0.05–1.0 normalized, or 1–20 cm. Rotation standard deviation remains 0.1 normalized. `K_i = 2` for new labels; the eight original demonstration states have one genuine draw, with missing second draws masked rather than duplicated.

This is Monte Carlo teacher-to-student action-density cross-entropy, used as the forward-KL distillation surrogate. Under a common action-density convention, the omitted teacher-entropy term does not depend on the head parameters. PEAR returns sampled JSON commands rather than an evaluable continuous action density, so we optimize sample NLL and do not report exact numerical KL values. There is no policy-gradient estimator, simulator differentiation, or gradient through the sampled rollout states.

## State weighting, collection and deployment

At each expanded budget, initial demonstration states receive two-thirds of the sampling mass, and added states receive one-third; states are uniform within each group. Mini-batch sampling implements that weighted loss. Each cumulative fit starts from scratch with fresh AdamW, seed 7 and 400 updates. Hidden dropout and continuous-input jitter are training-only.

The 500M correction branches use their current student's failed TRAIN rollouts. Ensemble uncertainty and phase coverage select which visited states receive labels. Active selection and demonstration replay change the state weighting relative to an unweighted expectation over every rollout state. The 2.2B correction branch uses the same 500M-collected states re-encoded with its own backbone; it is not a separate 2.2B own-policy experiment. The teacher-demonstration branches use teacher-visited states.

Native evaluation is deterministic: choose the most probable gripper class, then the highest-weight mixture component and its mean. It does not sample the fitted distribution or use density-weighted mode selection. The reported state distribution therefore comes from that deployed decoder.

The MSE/NLL comparison changes the number of supervised draws, arm-density parameterization and variance weighting together. It compares these complete recipes; it does not isolate which individual component causes a difference. All teacher-state and student-state outcomes, including regressions, are retained in [results.json](results.json).
