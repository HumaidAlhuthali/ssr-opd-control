# TRAIN-only failure diagnostics

These read-only checks use saved features, checkpoints and native TRAIN0–9 records. They perform no optimization, new robot rollouts, teacher calls or evaluation-set tuning. The scheduled Phase 5 recipes remain unchanged.

## Where the 500M correction rollout breaks

[Exact TRAIN episodes, first-close measurements, commands and same-observation proposals](train-failure-audit.json). Compare the selected regularized warm18 parent with its 32-state correction checkpoint on identical Object1 TRAIN2–9 starts.

| Objective / parent | Success | Sustained lift | Mean first CLOSE macro (zero-based) | XY gap at first CLOSE | Absolute Z gap at first CLOSE |
|---|---:|---:|---:|---:|---:|
| MSE warm18 | 2/8 | 6/8 | 3.00 | 3.35 cm | 0.20 cm |
| MSE corrections32 | 0/8 | 0/8 | 2.50 | 6.45 cm | 1.90 cm |
| NLL warm18 | 4/8 | 4/8 | 3.13 | 4.06 cm | 0.58 cm |
| NLL corrections32 | 0/8 | 2/8 | 4.13 | 7.38 cm | 2.70 cm |

The NLL correction does not universally close earlier: its mean first CLOSE is later, while alignment and descent are worse. In the illustrative TRAIN8 pair, both close as the fourth macro action. The warm student succeeds at native step 107; the corrected student fails at 280. Their first approach proposals differ by 7.61 cm on the exact same reset observation. On the warm parent's pre-descent observation, however, their XYZ proposals differ by just 0.37 cm. In the corrected student's own resulting trajectory, its descent is 21.77 cm instead of the warm trajectory's 25.67 cm, and CLOSE occurs with a 3.73 cm vertical gap. These records support trajectory drift and poor preservation of earlier behavior as failure mechanisms; they do not isolate a single causal training defect.

Counterfactual proposals on a saved observation are not new closed-loop outcomes. This 500M analysis is not an evaluation of the ongoing 2.2B rescue-trained heads.

## NLL implementation check

For the actual 32-state NLL training pool and saved head, recompute categorical-gripper plus conditional Gaussian-mixture action NLL using `torch.distributions.Categorical`, `Independent(Normal)` and `MixtureSameFamily`. In float64, maximum sample-loss difference is 1.78e-15 and maximum parameter-gradient difference is 8.33e-17. This checks this implementation path; it does not establish that the surrogate improves task success.

## Effective gripper supervision

[Exact filtered/unfiltered weighting calculation](gripper-weight-audit.json). A 38.1% first-draw CLOSE rate in the 42 filtered correction states becomes **20.1% effective CLOSE-target weight** after averaging real draws per state and assigning two-thirds total weight to warm18. The corresponding unfiltered77 fit has 16.7% effective CLOSE weight. The successful demos32 fit has 9.8%, and the regressed demos53 fit 13.1%. Thus CLOSE supervision shifts, but raw subset percentages overstate the change in the optimizer's target mixture.

The filtered pool has eight observations meeting the heuristic `width < 1.5 cm and command < 0`. This is not a privileged-state proof that every gripper is empty. Different actions across different observations/history are not automatically teacher contradictions. Filtering, phase balancing and parent anchoring require matched closed-loop controls before being called fixes.

## A successful teacher rescue still contains mistakes

[Recorded states, both action draws and fixed-filter decisions](rescue-train8-teacher-audit.json) accompany the [native video](../demos/adaptive-train8-pear-rescue.mp4). PEAR achieves official success at native step 179, but its first grasp misses: at step 50 the gripper is closed to 0.4 cm; PEAR then lifts 20 cm and the object remains on the table at step 68. It reopens, retries and ultimately succeeds. The camera frames below show this sequence. Thus an uncapped response and eventual episode success do not certify every intermediate label as a useful expert action.

At the post-close state, the two real samples request a 20 cm lift with HOLD versus a 3 cm descent with OPEN. The fixed screen drops this pair. Across the eleven rescue states it retains seven, but also drops the student takeover boundary (5.10 cm disagreement) and the eventual successful transport/descent action (25 cm disagreement). This illustrates that screening can remove useful transition coverage as well as conflicts. It does not prove that removing these particular states causes a training regression. The scheduled filter threshold is unchanged.

![Native camera frames, preserved aspect ratio](train8-recovery-frames.png)

## Distribution fit versus the deployed action

[Mixture parameters on the exact same TRAIN8 reset observation](decoder-train8-reset.json). The warm NLL head chooses an approach near `(13.05, -8.36, 0.02)` cm with mixture weight 0.964. The corrected head still has a nearby component `(13.09, -7.42, 0.10)` cm, but assigns it only 0.332 weight; a shorter approach `(7.36, -3.30, -0.02)` cm receives 0.647 and is selected. Both heads choose HOLD with probability above 0.997. The drift is therefore not a gripper-class change or an inability to represent the older approach. It is a change in the conditional arm mixture and its greedy selection. No alternative decoder is substituted in any reported evaluation.

The correction pool also contains new reset observations (three at the 32-state budget), so a blanket claim that resets were never labeled would be false. The issue is not established as a single missing phase or a single head-capacity limit.

## New rescue-trained heads on successful parent observations

[Counterfactual action check](rescue-parent-behavior-drift.json) uses the 28 saved observations from the three successful 2.2B warm-parent TRAIN rollouts. The parent commands reproduce from those features. The all-rescue29, filtered25 and demos32-plus-filtered39 heads change the arm command by a mean 2.56, 2.06 and 3.22 cm respectively, with maximum changes of 15.91, 10.50 and 19.15 cm. None changes the gripper class on these observations. All three comparisons here are against warm18, including the demos32-plus-rescue arm.

Thus gripper-class imbalance alone cannot explain these particular command changes. The observation-level check motivates a bounded parent-preservation test, but does not establish the resulting trajectories or prove that each changed action is harmful. It uses no extra VLM forwards, teacher calls or evaluation-set tuning.
