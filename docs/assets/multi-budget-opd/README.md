# Object1 matched-budget learning curves

## Completed second correction round

The actual cumulative budgets are **18 → 32 → 53 unique states**. Four clean successful teacher trajectories supplied the final demonstration pool; unsuccessful and wall-limited attempts were retained but excluded from that pool. The planned 80–100-state budget was not reached. Each correction arm collected forty new eligible K=2 pairs across eight failed TRAIN episodes; only the matched cumulative subset enters each checkpoint.

| Model / loss | Warm18 | Teacher demos32 | Corrections32 | Teacher demos53 | Corrections53 |
|---|---:|---:|---:|---:|---:|
| 500M MSE | 7/20 | 1/20 | 0/20 | 1/20 | 0/20 |
| 500M NLL | 4/20 | 5/20 | 3/20 | 2/20 | 0/20 |
| 2.2B MSE | 3/20 | 4/20 | 0/20 | 2/20 | 1/20 |
| 2.2B NLL | 5/20 | 16/20 | 2/20 | 3/20 | 2/20 |

The earlier 2.2B **demonstration-NLL** improvement from 5/20 to 16/20 remains a positive off-policy result: 11 gained starts, 0 lost, exact one-sided paired p=0.000488281, Holm-adjusted p=0.015625. It is not evidence of an own-policy correction gain. All final outcomes, including regressions, appear above and in the paired results.

Final verification: eight checkpoints reload with 53 unique causal inputs each; deterministic decoding and the variance floor pass. All 4,664 saved student commands reproduce (maximum normalized error 5.96e-08). [Final checks](budget90-checks.json).

## Native paired demonstrations

- [2.2B demonstration learning: held-out start 30, failure → success](demos/22b-nll-val30-before-after.mp4). Same warm 18 and off-policy 32 checkpoints; success at 114 versus failure at 280.
- [One 500M own-policy gain with matched control, held-out start 33](demos/500m-nll-val33-opd-comparison.mp4). Corrected student succeeds at 103 while warmstart and demonstration control fail at 280. This selected case coexists with the aggregate 4/20→3/20 regression.
- [Original episode clips and reproduction record](demos/500m-val33-reproduction.json). Re-recorded episodes do not add statistical samples.
- [An uncapped teacher disagreement in a real failed-grasp state](teacher-disagreement.md). This illustrates label ambiguity; it does not by itself establish the cause of every regression.

![Native success versus actual unique labels](success-curve.png)

![Sustained lift versus actual unique labels](sustained_lift-curve.png)

Frozen base-VLM features, PEAR action supervision, and an independently fitted action head. All results below use the same twenty Object1 starts30–49, with **zero teacher assistance**. Training and recipe selection use TRAIN0–9 only. These are real native LIBERO outcomes; incomplete teacher attempts never count as successful demonstrations.

The NLL heads have 1,334,779 parameters for 500M and 1,891,835 for 2.2B, with 128-wide hidden layers. The VLM weights remain unchanged. This is an action-head learning experiment, not VLM fine-tuning.

A subsequent [read-only TRAIN fitting audit](head-fit-audit.json) checks all saved heads without optimization or additional robot episodes. At 32 states, the 2.2B correction head's decoded XYZ action is on average 0.71 cm from the nearest valid teacher draw, versus 1.13 cm for its demonstration-trained counterpart. Both match at least one teacher gripper class at every training state, yet their native evaluation scores are 2/20 and 16/20. Smaller training error therefore does not explain control success. This diagnostic does not measure held-out action accuracy, certify teacher labels, or isolate head capacity; centimeter-scale errors can still matter for grasping.

[Full paired results](results.json) · [Promotion log](promotion-log.json) · [Checkpoints and feature mapping](manifest.json) · [Protocol](protocol.json) · [Exact losses and state weighting](training-objectives.md)

| Model | Branch / loss | Actual states | Native success | Wilson 95% CI | Sustained lift |
|---|---|---:|---:|---|---:|
| 500m | warmstart / MSE | 18 | 7/20 | 18.1–56.7% | 12/20 |
| 500m | warmstart / NLL | 18 | 4/20 | 8.1–41.6% | 9/20 |
| 22b | warmstart / MSE | 18 | 3/20 | 5.2–36.0% | 7/20 |
| 22b | warmstart / NLL | 18 | 5/20 | 11.2–46.9% | 7/20 |
| 500m | student-state correction / MSE | 32 | 0/20 | 0.0–16.1% | 0/20 |
| 500m | teacher demos / MSE | 32 | 1/20 | 0.9–23.6% | 3/20 |
| 500m | student-state correction / NLL | 32 | 3/20 | 5.2–36.0% | 5/20 |
| 500m | teacher demos / NLL | 32 | 5/20 | 11.2–46.9% | 8/20 |
| 22b | student-state correction / MSE | 32 | 0/20 | 0.0–16.1% | 2/20 |
| 22b | teacher demos / MSE | 32 | 4/20 | 8.1–41.6% | 12/20 |
| 22b | student-state correction / NLL | 32 | 2/20 | 2.8–30.1% | 5/20 |
| 22b | teacher demos / NLL | 32 | 16/20 | 58.4–91.9% | 17/20 |
| 500m | student-state correction / MSE | 53 | 0/20 | 0.0–16.1% | 0/20 |
| 500m | teacher demos / MSE | 53 | 1/20 | 0.9–23.6% | 1/20 |
| 500m | student-state correction / NLL | 53 | 0/20 | 0.0–16.1% | 0/20 |
| 500m | teacher demos / NLL | 53 | 2/20 | 2.8–30.1% | 5/20 |
| 22b | student-state correction / MSE | 53 | 1/20 | 0.9–23.6% | 2/20 |
| 22b | teacher demos / MSE | 53 | 2/20 | 2.8–30.1% | 5/20 |
| 22b | student-state correction / NLL | 53 | 2/20 | 2.8–30.1% | 2/20 |
| 22b | teacher demos / NLL | 53 | 3/20 | 5.2–36.0% | 3/20 |

The warmstart already learned from two PEAR demonstrations: 18 unique states, 28 genuine action draws. It is not an untrained VLM. A five-head bootstrap ensemble ranks between-head action variance on failing TRAIN episodes; phase coverage and stuck-state filtering restrict each query episode to 3–5 distinct states. This is an epistemic proxy, not exact information gain.

MSE uses the first teacher draw for arm regression plus gripper cross-entropy. Distributional NLL averages the available teacher draws within each state to estimate teacher-to-student cross-entropy. The replay weighting below determines the relative weight of states. Rollout states and teacher labels are held fixed during each fit; this is the usual distillation semi-gradient, not a policy-gradient estimator through the state distribution. Only the **500M student-state branch** is its own-policy distillation. Teacher-demonstration NLL is off-policy imitation. The 2.2B correction branch re-encodes the exact same 500M-visited states, so it is shared-state replay rather than 2.2B own-policy.

Every cumulative fit starts afresh, seed7, 400 AdamW updates, hidden dropout0.1, continuous-input jitter0.02, batch16, cosine3e-4→1e-5, weight decay0.01. Gripper commands and history-valid masks are excluded from jitter. The frozen VLM is not finetuned; the head also receives RGB thumbnails and proprioceptive/history features. Initial demonstration states receive total weight2 versus1 for added states. This same weighting applies to the matched teacher-state controls.

The recipe was chosen on TRAIN2–9 (6/16 successes regularized versus1/16 unregularized) before inspecting this frozen evaluation. Paired exact one-sided McNemar results include gained/lost starts, with conservative Holm adjustment over the predeclared family of32 comparisons. One training seed and twenty start states do not establish broad task or model generalization. Nominal budget names are directory labels; use the actual unique-state counts above.

The static robot-reference clarification is applied identically to all new teacher queries. The original warmstart demonstrations predate it. Prior teacher reasoning is carried only after an actually executed teacher action; student-state queries never receive invented prior teacher reasoning. Uncapped response quality does not guarantee a correct action. All attempted collection outcomes remain archived; only successful clean complete demonstrations enter the off-policy pool.

Reverse KL is excluded: log-probabilities conditional on a sampled reasoning trace are not exact marginal probabilities of an action. Disabling reasoning does not solve that equivalence for the reasoning-enabled teacher.

Load any portable head with `scripts/simple_opd_train.py::load_portable_checkpoint`; the model backbone is separately cached at the pinned revision in `protocol.json`. `manifest.json` maps each head to its packaged training features. Original absolute metadata paths record the source run. Use CUDA and canonical gripper history for native reproduction. Starts30–49 were not found in prior archived PEAR vision-student experiments; older numerical-teacher experiments did use some of these starts, so this is not a claim of global project-wide novelty.
