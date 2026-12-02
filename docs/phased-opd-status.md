# Local four-phase OPD experiment

User-authorized December 2, 2026. Use only the existing local RTX 4090; no Modal or other cloud allocation. Preserve failed attempts. Commit and push each phase before starting the next. Larger evaluation and the compute scheduler remain separate responsibilities.

| Phase | Status | Evidence |
|---|---|---|
| 1: 2.2B demonstration comparison | Complete; reuse the exact requested run | [Five checkpoints, twenty native checks, timing and memory](assets/simple-opd-2.2b/README.md), originally pushed as `a4ef155` |
| 2: Three paired adaptive rescue checks | Complete: student-only 0/3, adaptive 0/3 | [All six episodes and telemetry](assets/simple-handoff/object1-paired-20261202/results.json); no rejected teacher responses |
| 3: Teacher-state versus student-state label curves | Pending | Object0 TRAIN0–9 collection/tuning, frozen VAL10–29; starts 30–49 remain unused by this experiment |
| 4: Concurrent shadow-student profile | Pending | Teacher server stopped; measured local compute with replayed teacher delays |

Phase 1 used the same eighteen clean states, newly encoded with the pinned 2.2B model. All five heads received independent 400-update fresh-Adam fits with the requested calibration and variance settings. The executed-action MSE model scored 2/4, the other four models 1/4, with zero teacher queries. Package checks and GPU shutdown are already recorded; duplicating the experiment would add no requested evidence.

Phase 2 used the original 3/10 MSE warmstart. All six episodes completed at 280 steps. Adaptive TRAIN1/2/3 used twelve/twelve/seven teacher actions, all passing the response-quality screen. The entire lease, including the added serial no-thinking diagnostic and shutdown, lasted 1,780.76 seconds. The GPU was released.

The [no-thinking diagnostic](assets/simple-opd/no-think-ablation.json) reported zero reasoning tokens for all seventeen completed requests (median 3.15 seconds), but stopped at native step 208 under its 180-second wall limit. It is incomplete, not a completed native failure or proof of reduced competence. Historical low/medium/xhigh rows have explicit context and validator differences.

Revised Phase 3: use two full Object0 TRAIN0/1 demonstrations for initialization, then five and nine demonstrations for the off-policy reference. Select a single regularized/unregularized recipe using TRAIN2–9; the user explicitly approved keeping VAL10–29 frozen. Regularized fitting uses hidden-layer dropout 0.1, normalized continuous-input jitter 0.02 (discrete gripper signals and history-valid mask excluded), minibatch AdamW with weight decay 0.01, batch size 16, and cosine learning rate 3e-4 to 1e-5. Fit each cumulative dataset afresh. Use the same selected recipe across branches. Encode and evaluate both backbones on CUDA with PEAR stopped.

The 500M MSE and NLL correction collectors use their respective current parents and 3–5 distinct states per failing TRAIN2–9 episode. Retain two teacher draws, using the first point target for MSE. Match actual cumulative unique-state budgets to the teacher-state reference where collection permits, with a declared 2:1 initialization-demo versus added-state weighting. Publish the first expanded budget before starting the final expansion. Report twenty-start success counts, Wilson intervals, paired exact one-sided McNemar tests and stage metrics. Positive gains are not guaranteed; do not alter training based on VAL results or weaken promotion thresholds.

The 2.2B comparison re-encodes the same observations without new teacher queries: its correction branch is **replay of 500M-student-visited states**, not an own-policy 2.2B experiment. Counts use actual unique states, not nominal budget labels. Any collection shortfall will be reported.

Reverse KL is excluded. PEAR generates action JSON after a reasoning trace; a probability conditioned on one sampled `<think>` trace is not the marginal action probability. Exact marginalization over those traces is computationally intractable in this setup. We use sampled action supervision instead.
