Arm configs for `experiments/real/fit_arm.py`, one folder per 4090 check (see docs/agent-runbook.md).
Inside a folder every arm differs from `baseline.json` in exactly ONE setting. All arms hold out the newest
25% of correction states as fresh labels (`fresh_frac`), so every fitted head can also test the deploy gate.

- `objective` must match the parent checkpoint's objective (team `train_head` refuses MSE on an NLL parent):
  `R3_objective/mse_baseline.json` needs an MSE parent; fit it against an MSE parent on the SAME labels.
- `final/` holds the two systems for the Stage 4 confirmation. Edit `final/recommended.json` ONLY from Stage 2
  results, and freeze it (commit) before Stage 4 starts. `final/proposal.json` is an MSE arm: run it from an MSE parent.
