# Local four-phase OPD experiment

User-authorized December 2, 2026. Use only the existing local RTX 4090; no Modal or other cloud allocation. Preserve failed attempts. Commit and push each phase before starting the next. Larger evaluation and the compute scheduler remain separate responsibilities.

| Phase | Status | Evidence |
|---|---|---|
| 1: 2.2B demonstration comparison | Complete; reuse the exact requested run | [Five checkpoints, twenty native checks, timing and memory](assets/simple-opd-2.2b/README.md), originally pushed as `a4ef155` |
| 2: Three paired adaptive rescue checks | Complete: student-only 0/3, adaptive 0/3 | [All six episodes and telemetry](assets/simple-handoff/object1-paired-20261202/results.json); no rejected teacher responses |
| 3: Teacher-state versus student-state label curves | Object1 gate passed; collection in progress | User requested Object1 pivot; tune TRAIN2–9 and use Object1 starts30–49 if the gate succeeds |
| 4: Concurrent shadow-student profile | Pending | Teacher server stopped; measured local compute with replayed teacher delays |

Phase 1 used the same eighteen clean states, newly encoded with the pinned 2.2B model. All five heads received independent 400-update fresh-Adam fits with the requested calibration and variance settings. The executed-action MSE model scored 2/4, the other four models 1/4, with zero teacher queries. Package checks and GPU shutdown are already recorded; duplicating the experiment would add no requested evidence.

Phase 2 used the original 3/10 MSE warmstart. All six episodes completed at 280 steps. Adaptive TRAIN1/2/3 used twelve/twelve/seven teacher actions, all passing the response-quality screen. The entire lease, including the added serial no-thinking diagnostic and shutdown, lasted 1,780.76 seconds. The GPU was released.

The [no-thinking diagnostic](assets/simple-opd/no-think-ablation.json) reported zero reasoning tokens for all seventeen completed requests (median 3.15 seconds), but stopped at native step 208 under its 180-second wall limit. It is incomplete, not a completed native failure or proof of reduced competence. Historical low/medium/xhigh rows have explicit context and validator differences.

Revised Phase 3: use two full Object0 TRAIN0/1 demonstrations for initialization, then five and nine demonstrations for the off-policy reference. Select a single regularized/unregularized recipe using TRAIN2–9; the user explicitly approved keeping VAL10–29 frozen. Regularized fitting uses hidden-layer dropout 0.1, normalized continuous-input jitter 0.02 (discrete gripper signals and history-valid mask excluded), minibatch AdamW with weight decay 0.01, batch size 16, and cosine learning rate 3e-4 to 1e-5. Fit each cumulative dataset afresh. Use the same selected recipe across branches. Encode and evaluate both backbones on CUDA with PEAR stopped.

The 500M MSE and NLL correction collectors use their respective current parents and 3–5 distinct states per failing TRAIN2–9 episode. Retain two teacher draws, using the first point target for MSE. Match actual cumulative unique-state budgets to the teacher-state reference where collection permits, with a declared 2:1 initialization-demo versus added-state weighting. Publish the first expanded budget before starting the final expansion. Report twenty-start success counts, Wilson intervals, paired exact one-sided McNemar tests and stage metrics. Positive gains are not guaranteed; do not alter training based on VAL results or weaken promotion thresholds.

The 2.2B comparison re-encodes the same observations without new teacher queries: its correction branch is **replay of 500M-student-visited states**, not an own-policy 2.2B experiment. Counts use actual unique states, not nominal budget labels. Any collection shortfall will be reported.

Reverse KL is excluded. PEAR generates action JSON after a reasoning trace; a probability conditioned on one sampled `<think>` trace is not the marginal action probability. Exact marginalization over those traces is computationally intractable in this setup. We use sampled action supervision instead.

Latest prospective amendment (before any Phase 3 validation): the user requested a clean Object1 TRAIN1 reset gate using the same medium-reasoning teacher. On a clean success, switch collection to Object1 TRAIN0–9 and reserve Object1 starts30–49 for all paired checks. Fall back to Object0 only if the Object1 teacher gate fails; preserve any time-limited attempt as incomplete. No validation-based task or hyperparameter selection. The earlier Object0 collection was interrupted after TRAIN1 failed at280 and TRAIN2 was partial; neither is a successful demonstration.

Query selection uses five independently initialized, 80%-size bootstrap heads on already frozen features (200 CPU updates each), following the confidence-proxy idea in [EnsembleDAgger](https://arxiv.org/abs/1807.08364). Rank between-head variance of conditional action means plus gripper probabilities, with action-based phase coverage and stuck-state deduplication. Within-head mixture spread is logged separately and excluded from ranking. This is an approximate epistemic signal, not exact mutual information or a calibrated safety guarantee. There are no extra VLM forwards or PEAR queries to fit/score the ensemble. Saved telemetry includes scores for all candidate states and membership of every bootstrap head.

The regularization and ensemble tests pass. A native integration check confirms the progress observer leaves physical states and camera pixels identical. Local full suite:2,110 passed,4 skipped (native integration separately passed); the newly added paired-statistics tests also pass. A five-head CPU pilot on cached500M features took4.00 seconds. Historical numerical-teacher Object1 experiments did evaluate some starts30–39, so do not call this split globally untouched across all project experiments. No prior PEAR vision-student use of Object1 starts30–49 has been found in the local archive scan; this is a scoped audit, not proof about unarchived runs.

Object1 gate result: native success130, ten cleanK=2 pairs. The initial300-second bound ended at61; an exact cached-prefix continuation completed the same reset episode. Phase3 now uses Object1, with held-out starts30–49 and all tuning on TRAIN2–9.
