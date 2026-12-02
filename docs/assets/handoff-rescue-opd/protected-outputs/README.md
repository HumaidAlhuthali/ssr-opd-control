# Output-layer preservation test

Both arms start from the same 2.2B warm18 parent and use the same 29-state teacher pool, fresh 200-update AdamW, seed 7, learning rate 1e-4→1e-5 and 2:1 warm/recovery weights. Both freeze the original MLP bodies and disable dropout/input jitter. Only their output residuals differ.

The free arm updates outputs in a full orthonormal basis of the augmented hidden features. The protected arm restricts residuals to the nullspace of the 28 hidden vectors from successful parent TRAIN2/3/4 rollouts. With frozen bodies, these residuals leave the parent outputs unchanged at those finite inputs in exact arithmetic. Both are converted back to ordinary portable `StableMacroHead` weights for inference.

| Arm | Updated parameters | Maximum saved-anchor action difference (normalized) | TRAIN success | Gains | Losses |
|---|---:|---:|---:|---|---|
| Original parent | 0 | 0 | 3/8 | — | — |
| Free output updates | 15,867 | 0.0549821 | 0/8 | none | 2,3,4 |
| Protected output updates | 12,423 | 3.58e-7 | 1/8 | none | 2,3 |

Both candidates fail the fixed preservation gate; neither receives the forty-start evaluation. Matching outputs on stored observations does not establish matching closed-loop trajectories. No VLM weights or teacher samples were generated in this test. Its body-freezing and noise settings differ from the earlier full-head comparison; only these two arms form a matched output-constraint comparison.

[All outcomes](train-episodes.json) · [Gate decisions](train-gates.json) · [Saved-command verification](checks.json) · [Protocol](protocol.json). The exact driver source is archived as `.py.txt`; the shared teacher features are in `../parent-preservation/features.pt`. `anchor-features.pt` contains the 28 unlabeled successful-parent observations.

## Tracing one lost success

The untouched warm parent was rerun on TRAIN2/3/4 and 6/7/8. All six native trajectories reproduce their original actions exactly, including successes at 119/129/105 and the three failures at 280. The parent checkpoint file also matches its published SHA256. [Baseline reproduction](../parent-preservation/demos/baseline-reproduction.json).

For TRAIN2, the protected head's opening XYZ commands differ from the parent by only 2.61e-7 and 4.99e-7 cm. At the next observation (native step 21), the reported robot state is still identical, but 2 agent-camera pixels and 67 wrist-camera pixels differ by one intensity level. The current semantic feature block changes by up to 0.07434, and the XYZ command differs by 0.00335 cm. A counterfactual that restores only that current semantic block reduces the command difference to 1.95e-5 cm. This is a saved-feature probe, not a new robot rollout.

By native steps 50 and 65, the observed XYZ command differences reach 0.237 cm and 0.955 cm. The unchanged parent head also changes its proposals on these new observations, so the sensitivity is partly inherited from the original visual policy. The RGB thumbnail and reported proprioceptive differences are recorded separately. [Pixel differences](pixel-drift-train2.json) · [Feature/action differences](feature-drift-train2.json).

This shows one concrete failure path: tiny trajectory/rendering changes move the policy away from its recorded observations; visual features and subsequent actions diverge. It does not establish the sole cause of every OPD regression, nor prove that a particular augmentation or larger model fixes it. The next substantive model test should address visual/control robustness, alongside the already demonstrated teacher-label mistakes; further static-anchor fitting alone is not established as a solution.
