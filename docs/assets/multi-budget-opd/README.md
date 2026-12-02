# Object1 matched-budget learning curves

Frozen base-VLM features, PEAR action supervision, and an independently fitted action head. All results below use the same twenty Object1 starts30–49, with **zero teacher assistance**. Training and recipe selection use TRAIN0–9 only. These are real native LIBERO outcomes; incomplete teacher attempts never count as successful demonstrations.

At the first expanded budget (**18 → 32 unique states**), the **2.2B teacher-demonstration NLL** model improves **5/20 → 16/20**, with 11 gained starts and no lost starts. The paired exact one-sided McNemar p-value is **0.000488**; the conservative Holm-adjusted value is **0.015625**. This is a positive **off-policy demonstration-distillation** result, not an on-policy improvement. Neither student-state correction branch improves aggregate success at this budget.

![Native success learning curves](success-curve.png)

The first expansion collected 20 clean K=2 correction states per loss, but the successful-demo pool supplied only 14 additional states. Every compared head therefore uses 32 states; unused corrections remain available for the next round. See [teacher attempts, query scores and label spread](teacher-collection.json), [exact teacher replay and partial progress](teacher-progress.json), and [checkpoint/command verification](budget50-checks.json). All 5,335 recorded candidate commands reproduce within 5.96e-8 normalized error. All candidates remain in Startup under the unchanged qualification gate.

Two illustrative held-out cases, selected after evaluation and not added to the statistical tally:

- **2.2B demonstration NLL, start 30:** [warmstart failure at 280](demos/22b-nll-warm-val30.mp4) → [student-only success at 114](demos/22b-nll-demos32-val30.mp4). This illustrates the aggregate demonstration-learning gain.
- **500M own-policy NLL, start 33:** [warmstart failure](demos/500m-nll-warm-val33.mp4) and [matched teacher-demo control failure](demos/500m-nll-demos32-val33.mp4), both at 280 → [student-only correction success at 103](demos/500m-nll-opd32-val33.mp4). This is a real newly solved case, alongside an aggregate regression from 4/20 to 3/20. All three frozen outcomes and step counts reproduced; [reproduction record](demos/500m-val33-reproduction.json).

[Full paired results](results.json) · [Promotion log](promotion-log.json) · [Checkpoints and feature mapping](manifest.json) · [Protocol](protocol.json)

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

The warmstart already learned from two PEAR demonstrations: 18 unique states, 28 genuine action draws. It is not an untrained VLM. A five-head bootstrap ensemble ranks between-head action variance on failing TRAIN episodes; phase coverage and stuck-state filtering restrict each query episode to 3–5 distinct states. This is an epistemic proxy, not exact information gain.

MSE uses the first teacher draw for arm regression plus gripper cross-entropy. Distributional NLL uses both available draws, with equal state weighting, to estimate the forward-KL teacher cross-entropy. Only the **500M student-state branch** is its own-policy distillation. Teacher-demonstration NLL is off-policy imitation. The 2.2B correction branch re-encodes the exact same 500M-visited states, so it is shared-state replay rather than 2.2B own-policy.

Every cumulative fit starts afresh, seed7, 400 AdamW updates, hidden dropout0.1, continuous-input jitter0.02, batch16, cosine3e-4→1e-5, weight decay0.01. Gripper commands and history-valid masks are excluded from jitter. The frozen VLM is not finetuned. Initial demonstration states receive total weight2 versus1 for added states. This same weighting applies to the matched teacher-state controls.

The recipe was chosen on TRAIN2–9 (6/16 successes regularized versus1/16 unregularized) before inspecting this frozen evaluation. Paired exact one-sided McNemar results include gained/lost starts, with conservative Holm adjustment over the predeclared family of32 comparisons. One training seed and twenty start states do not establish broad task or model generalization. Nominal budget names are directory labels; use the actual unique-state counts above.

The static robot-reference clarification is applied identically to all new teacher queries. The original warmstart demonstrations predate it. Uncapped response quality does not guarantee a correct action. All attempted collection outcomes remain archived; only successful clean complete demonstrations enter the off-policy pool.

Reverse KL is excluded: log-probabilities conditional on a sampled reasoning trace are not exact marginal probabilities of an action. Disabling reasoning does not solve that equivalence for the reasoning-enabled teacher.

Load any portable head with `scripts/simple_opd_train.py::load_portable_checkpoint`; the model backbone is separately cached at the pinned revision in `protocol.json`. `manifest.json` maps each head to its packaged training features. Original absolute metadata paths record the source run. Use CUDA and canonical gripper history for native reproduction. Starts30–49 were not found in prior archived PEAR vision-student experiments; older numerical-teacher experiments did use some of these starts, so this is not a claim of global project-wide novelty.
