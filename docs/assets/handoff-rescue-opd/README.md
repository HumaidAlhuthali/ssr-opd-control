# Phase 5: on-policy sample filtering and adaptive PEAR rescue learning

**This correction round did not produce a reliable aggregate OPD gain.** The best demonstration-only reference remains 27/40. Rescue training newly solves individual starts but loses earlier successes. Every comparison below uses sample NLL; data origin determines whether the supervision is on-policy, demonstration data or recovery replay.

[All paired outcomes, Wilson intervals and McNemar comparisons](results.json) · [Portable checkpoints and features](manifest.json) · [Saved-command verification](checks.json) · [Every rescue attempt](collection.json) · [Recorded CUDA runtime](runtime-environment.json)

All evaluations use CUDA with teacher assistance disabled. Both 20-start sets are reported, followed by their 40-start union. No training hyperparameters or 5 cm filter threshold were chosen from these outcomes. One training seed is used. Starts 30–49 are reused development data; 10–29 is an additional frozen set, but 10–19 has historical project use. Neither is described as globally virgin.

| Model | Arm | States | 30–49 success | 10–29 success | Combined success |
|---|---|---:|---:|---:|---:|
| 500M | Warmstart | 18 | 4/20 | 4/20 | 8/40 |
| 500M | Single-step pool, unfiltered | 77 | 0/20 | 0/20 | 0/40 |
| 500M | Single-step pool, filtered | 60 | 0/20 | 0/20 | 0/40 |
| 2.2B | Warmstart | 18 | 5/20 | 5/20 | 10/40 |
| 2.2B | Teacher demos32 | 32 | 16/20 | 11/20 | 27/40 |
| 2.2B | Single-step pool, unfiltered | 77 | 1/20 | 1/20 | 2/40 |
| 2.2B | Single-step pool, filtered | 60 | 0/20 | 0/20 | 0/40 |
| 2.2B | Warm + all clean rescues | 29 | 1/20 | 1/20 | 2/40 |
| 2.2B | Warm + filtered rescues | 25 | 4/20 | 6/20 | 10/40 |
| 2.2B | Demos32 + filtered rescues | 39 | 10/20 | 5/20 | 15/40 |

The per-start changes matter as well as the totals:

- Warm + all clean rescues versus Warmstart: 2 newly solved starts and 10 previously solved starts lost; one-sided paired p=0.996826, Holm-adjusted p=1.
- Warm + filtered rescues versus Warmstart: 8 newly solved starts and 8 previously solved starts lost; one-sided paired p=0.59819, Holm-adjusted p=1.
- Demos32 + filtered rescues versus Teacher demos32: 5 newly solved starts and 17 previously solved starts lost; one-sided paired p=0.997828, Holm-adjusted p=1.

## Partial progress across the same forty starts

| 2.2B arm | Sustained lift | First-CLOSE mean XY gap | First-CLOSE mean absolute Z gap |
|---|---:|---:|---:|
| Warmstart | 14/40 | 3.82 cm | 1.21 cm |
| Teacher demos32 | 29/40 | 2.63 cm | 0.81 cm |
| Warm + all clean rescues | 2/40 | 4.01 cm | 2.42 cm |
| Warm + filtered rescues | 14/40 | 2.91 cm | 2.13 cm |
| Demos32 + filtered rescues | 24/40 | 2.74 cm | 1.01 cm |

The backbones are frozen; learning updates the 1.33M (500M backbone) or 1.89M (2.2B backbone) action head. Both have 128-wide hidden layers. These results do not establish VLM fine-tuning.

## Rescue-state composition

| Arm | Total states | New student boundary states | New teacher recovery states |
|---|---:|---:|---:|
| Warm + all clean rescues | 29 | 1 | 10 |
| Warm + filtered rescues | 25 | 0 | 7 |
| Demos32 + filtered rescues | 39 | 0 | 7 |

The state screen can remove the takeover boundary itself. A row with zero retained student boundaries uses only teacher-controlled recovery additions; its artifact name is not evidence of pure own-policy sampling.

## Native demonstrations

[One newly solved student-only case, with the aggregate regression displayed](demos/22b-start37-rescue-learning.mp4): warm18 and demos32 fail start 37 at step 280; rescue29 succeeds at step 117. This post-hoc illustrative gain does not change the original sample counts. [Exact reproduction check](demos/22b-start37-reproduction.json).

[Adaptive PEAR rescue of TRAIN8](demos/adaptive-train8-pear-rescue.mp4): two student actions followed by eleven PEAR actions achieve official success at step 179; the student-only parent fails at 280. This is assisted success.

![Fixed disagreement filter](filter-ablation.png)

![Rescue-data learning](rescue-learning.png)

## Collection cost and shortfall

The bounded lease produced 1 clean successful rescue across 5 failing TRAIN starts and 9 attempts: 4 full native failures and 4 incomplete attempts. The requested three to four clean rescues were not reached. There were 104 attempted K=2 requests, 100 completed clean pairs, and 26 exact cached replays with no new query. Median completed request latency was 50.81s; the lease lasted 6755.21s. Only the successful trajectory contributes eleven new states and twenty-two draws to the all-rescue fit. [Cost details](collection-metrics.json) · [Per-step telemetry](telemetry.json).


## What was tested

**Phase 5A:** retain 42 of 59 unique NLL correction pairs from the prior 500M runs, dropping 17 for gripper-sign disagreement or XYZ separation above 5 cm. Keep 18 initialization states unchanged. Fit a fresh same-pool unfiltered 77-state control and a filtered 60-state head for each backbone. This remains 500M own-policy data and 2.2B shared-state replay. Screening conditions the training distribution; agreeing samples can still be wrong.

**Phase 5B:** the actual 2.2B NLL warm parent scored 3/8 on TRAIN2–9. Five failing starts triggered uncertainty after two student actions. The bounded local PEAR collection obtained **1 clean successful rescue trajectory**, with all unsuccessful/incomplete attempts retained. At most one success per start enters training. Exact physical-state and camera replay frees the same 4090 for PEAR; simultaneous local model residency and wall-clock robot handoff are not claimed.

[TRAIN-only failure diagnostics](diagnostics/README.md) separately check approach drift, effective gripper weighting, and the NLL implementation. They do not change the fixed fits or select hyperparameters from these evaluation results.

At each takeover PEAR executes choice zero of two real action draws and continues closed loop with T=0.3, medium reasoning, 12 executed transitions, and 512 prior-reasoning tokens only after its own executed actions. Capped or invalid responses are excluded. Only the first takeover state is student-visited; the rest are teacher-controlled recovery replay. Selecting successful rescues further conditions the dataset. The result is interactive imitation with sample NLL, not pure unassisted-student-occupancy forward KL and not a policy-gradient method.

Each requested rescue arm uses fresh 400-update regularized NLL fitting with the unchanged TRAIN-chosen recipe, seed 7 and frozen VLM. The original 18 initialization states have total weight 2; all other states together have weight 1, including the added 14 demonstration states in the demos32 branch. The filter applies only to new rescue states. Both draws are retained for admitted pairs. Missing second draws in the original eight demonstrations remain masked.

The rescue fits have different data budgets from their warm/demos32 references. Improvement would establish benefit from the complete interactive-data recipe, not isolate on-policy sampling from added teacher data. Paired one-sided tests report gains and losses; conservative Holm adjustment uses a 48-comparison family across both splits and their overlapping combined report. These tests describe this task and training seed.

The PEAR lease allowed at most four clean rescues within two hours and the 20:15 UTC hard cutoff; it stopped when the allowed attempts were exhausted. Actual attempts, incomplete episodes and lease timing are retained in the collection receipts. Final CUDA work runs with PEAR stopped. Cloud spend is zero. Reverse KL remains excluded because a sampled reasoning-trace conditional probability is not the marginal action probability.

## Completed supplemental diagnosis and three learning demos

After the fixed Phase 5 package was pushed, four bounded candidates tested preservation on TRAIN2–9. No new teacher queries were used, and no candidate passed the predeclared gate requiring all parent successes plus a new success. Therefore none advanced to the forty-start evaluation.

| 2.2B candidate | TRAIN success | Newly solved starts | Earlier successes lost |
|---|---:|---|---|
| Original parent | 3/8 | — | — |
| Full-head continuation | 1/8 | none | 2,3 |
| Full-head continuation + parent joint KL | 4/8 | 6,7,8 | 2,3 |
| Frozen bodies, free output updates | 0/8 | none | 2,3,4 |
| Frozen bodies, protected output updates | 1/8 | none | 2,3 |

The joint-KL checkpoint supplies [three verified before/after demos](parent-preservation/demos/README.md). Teacher labels come only from starts 0,1,8; successful-parent anchor observations come from 2,3,4. These are TRAIN examples, not held-out validation. [All soft-anchor results and portable heads](parent-preservation/README.md).

The protected-output test preserves predictions at saved successful observations to near machine precision, yet loses two successes. The untouched parent reproduces all six checked native trajectories exactly. A recorded TRAIN2 failure exposes a feedback sensitivity: 69 one-level pixel changes precede a semantic-feature shift and growing action differences. [Exact records and limitations](protected-outputs/README.md). Separately, preserving just the first two parent actions restores only one of eight 500M failures, so opening-trajectory drift is not a sufficient explanation. [Prefix intervention](diagnostics/prefix-preservation/README.md).

This investigation identifies teacher-label mistakes, changes in mixture/action proposals, and a fragile visual control loop. It does not establish a single universal cause or a reliable OPD fix. No long follow-up run was started. [Verified GPU-idle closeout](final-device-closeout.json) · [Final test audit](hourly-audit-13.json) · [Portable checkpoint and package checks](supplemental-package-checks.json). The compute scheduler remains with its teammate.
