# Object1 matched-budget learning curves

Frozen base-VLM features, PEAR action supervision, and an independently fitted action head. All results below use the same twenty Object1 starts30–49, with **zero teacher assistance**. Training and recipe selection use TRAIN0–9 only. These are real native LIBERO outcomes; incomplete teacher attempts never count as successful demonstrations.

[Full paired results](results.json) · [Promotion log](promotion-log.json) · [Checkpoints and feature mapping](manifest.json) · [Protocol](protocol.json)

| Model | Branch / loss | Actual states | Native success | Wilson 95% CI | Sustained lift |
|---|---|---:|---:|---|---:|
| 500m | warmstart / MSE | 18 | 7/20 | 18.1–56.7% | 12/20 |
| 500m | warmstart / NLL | 18 | 4/20 | 8.1–41.6% | 9/20 |
| 22b | warmstart / MSE | 18 | 3/20 | 5.2–36.0% | 7/20 |
| 22b | warmstart / NLL | 18 | 5/20 | 11.2–46.9% | 7/20 |

The warmstart already learned from two PEAR demonstrations: 18 unique states, 28 genuine action draws. It is not an untrained VLM. A five-head bootstrap ensemble ranks between-head action variance on failing TRAIN episodes; phase coverage and stuck-state filtering restrict each query episode to 3–5 distinct states. This is an epistemic proxy, not exact information gain.

MSE uses the first teacher draw for arm regression plus gripper cross-entropy. Distributional NLL uses both available draws, with equal state weighting, to estimate the forward-KL teacher cross-entropy. Only the **500M student-state branch** is its own-policy distillation. Teacher-demonstration NLL is off-policy imitation. The 2.2B correction branch re-encodes the exact same 500M-visited states, so it is shared-state replay rather than 2.2B own-policy.

Every cumulative fit starts afresh, seed7, 400 AdamW updates, hidden dropout0.1, continuous-input jitter0.02, batch16, cosine3e-4→1e-5, weight decay0.01. Gripper commands and history-valid masks are excluded from jitter. The frozen VLM is not finetuned. Initial demonstration states receive total weight2 versus1 for added states. This same weighting applies to the matched teacher-state controls.

The recipe was chosen on TRAIN2–9 (6/16 successes regularized versus1/16 unregularized) before inspecting this frozen evaluation. Paired exact one-sided McNemar results include gained/lost starts, with conservative Holm adjustment over the predeclared family of32 comparisons. One training seed and twenty start states do not establish broad task or model generalization. Nominal budget names are directory labels; use the actual unique-state counts above.

The static robot-reference clarification is applied identically to all new teacher queries. The original warmstart demonstrations predate it. Uncapped response quality does not guarantee a correct action. All attempted collection outcomes remain archived; only successful clean complete demonstrations enter the off-policy pool.

Reverse KL is excluded: log-probabilities conditional on a sampled reasoning trace are not exact marginal probabilities of an action. Disabling reasoning does not solve that equivalence for the reasoning-enabled teacher.

Load any portable head with `scripts/simple_opd_train.py::load_portable_checkpoint`; the model backbone is separately cached at the pinned revision in `protocol.json`. `manifest.json` maps each head to its packaged training features. Original absolute metadata paths record the source run. Use CUDA and canonical gripper history for native reproduction. Starts30–49 were not found in prior archived PEAR vision-student experiments; older numerical-teacher experiments did use some of these starts, so this is not a claim of global project-wide novelty.
