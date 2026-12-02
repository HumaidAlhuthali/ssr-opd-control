# Local four-phase OPD experiment

User-authorized December 2, 2026. Use only the existing local RTX 4090; no Modal or other cloud allocation. Preserve failed attempts. Commit and push each phase before starting the next. Larger evaluation and the compute scheduler remain separate responsibilities.

| Phase | Status | Evidence |
|---|---|---|
| 1: 2.2B demonstration comparison | Complete; reuse the exact requested run | [Five checkpoints, twenty native checks, timing and memory](assets/simple-opd-2.2b/README.md), originally pushed as `a4ef155` |
| 2: Three paired adaptive rescue checks | Pending | Object1 TRAIN1/2/3; original 3/10 MSE parent; twelve teacher calls maximum per episode |
| 3: Teacher-state versus student-state label curves | Pending | Object0 TRAIN0–9 collection, VAL10–19 evaluation; final starts 25–49 remain unused by this experiment |
| 4: Concurrent shadow-student profile | Pending | Teacher server stopped; measured local compute with replayed teacher delays |

Phase 1 used the same eighteen clean states, newly encoded with the pinned 2.2B model. All five heads received independent 400-update fresh-Adam fits with the requested calibration and variance settings. The executed-action MSE model scored 2/4, the other four models 1/4, with zero teacher queries. Package checks and GPU shutdown are already recorded; duplicating the experiment would add no requested evidence.

For Phase 3, both 500M objectives start from a common dataset of three full clean demonstrations. Within each objective, on-policy and off-policy branches start from the exact same checkpoint. The 500M MSE and NLL collectors must use their respective current parents. The 2.2B comparison re-encodes these same observations without new teacher queries: its correction branch is **replay of 500M-student-visited states**, not an own-policy 2.2B experiment. Counts will use actual unique states, not nominal budget labels. Any collection shortfall will be reported.

Reverse KL is excluded. PEAR generates action JSON after a reasoning trace; a probability conditioned on one sampled `<think>` trace is not the marginal action probability. Exact marginalization over those traces is computationally intractable in this setup. We use sampled action supervision instead.
