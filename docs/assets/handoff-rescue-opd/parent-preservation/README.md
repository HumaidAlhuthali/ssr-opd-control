# Bounded parent-preservation test

Two fixed continuation fits use the exact same warm18 parent, unchanged parent normalization, the same 29-state rescue dataset and fresh 200-update AdamW. The only difference between them is a coefficient of zero versus one on a parent-distribution constraint. No new PEAR queries or VLM encodings are used.

The constraint is exact KL over the gripper, aligned mixture component and Gaussian action. It is an upper bound on marginal action KL, not a closed-form KL between Gaussian mixtures. Anchors are the 28 saved observations from three successful parent TRAIN rollouts, equally weighted per episode. Supervised loss retains the parent dropout/jitter settings; the anchor compares deterministic evaluation-mode distributions.

| Candidate | TRAIN2–9 success | Gained starts | Lost starts | Passes fixed gate |
|---|---:|---|---|---|
| parent-continuation | 1/8 | [] | [2, 3] | False |
| parent-joint-kl | 4/8 | [6, 7, 8] | [2, 3] | False |

The warm parent scores 3/8. Passing requires retaining every parent success and adding at least one new success. All candidate failures are retained; neither advanced to the forty-start evaluation. A separately reported output-constraint diagnostic followed on TRAIN only.

No further evaluation: Neither fixed candidate passed the TRAIN gate.


[All outcomes and paired statistics](results.json) · [Saved-command verification](checks.json) · [Pre-fit intent](pre-fit-intent.json) · [Protocol](protocol.json)

This follow-up is separate from the original Phase 5 recipes. Comparisons against fresh 400-update heads also change initialization, normalization, learning rate and total update count (400 parent + 200 continuation). They do not isolate anchoring. Only the two continuation arms form a matched anchoring comparison. Both twenty-start evaluation sets have already been used; no confirmatory generalization claim is made.

The `.pt` heads are portable through `scripts/simple_opd_train.py`; `features.pt` is their shared training pool. The `.py.txt` files are exact experiment-driver source snapshots with original workspace paths, supplied for inspection rather than as a standalone installation.

## What the failed preservation gate revealed

The anchored fit solves three previously failed TRAIN starts (6, 7, 8), while the matched unanchored fit gains none. It still loses the parent successes on starts 2 and 3. This is real learning with incomplete preservation; neither candidate passes the predefined gate, so neither receives the larger evaluation.

On the 28 saved successful-parent observations, anchoring reduces mean XYZ command drift to 0.117 cm, maximum 0.375 cm, with zero gripper or mixture-component switches. The unanchored control has mean drift 1.383 cm and a maximum of 10.571 cm. Native reset features for starts 2, 3 and 4 match the originals bitwise in both arms. This rules out a reset encoder mismatch for those checks, but small open-loop action differences still fail to guarantee closed-loop retention. [Counterfactual outputs](counterfactual-drift.json) · [Live reset check](live-reset-feature-check.json).
