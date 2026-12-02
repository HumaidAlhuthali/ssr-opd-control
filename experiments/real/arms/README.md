Arm configs for `experiments/real/fit_arm.py`. `objective` must match the parent checkpoint's objective
(the team's `train_head` refuses an MSE fit on an NLL parent): for an MSE parent use `mse` /
`accept_self_mse`. The arms differ in one decision each from `baseline`, except `calibrated_gated`,
which is the recommended combination (NLL x LEPIG weights + fresh-label stopping + promotion gate).
