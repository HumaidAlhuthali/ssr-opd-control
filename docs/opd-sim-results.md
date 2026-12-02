# Simulator pre-screen: which OPD and scheduler choices to carry to the 4090

**What this is.** `opd_sim` is a fast parametric stand-in, built to choose which arms are worth real
PEAR time. It is not LIBERO and not PEAR, so cite these results as "simulator pre-screen", never as robot evidence.

| Property | Value |
|---|---|
| Tasks | 3 scenes × 4 related task families = 12 tasks |
| Teacher | reasoning teacher, about 76% success; each sampled trace picks one valid mode, so labels are unimodal but the teacher marginal is multimodal |
| Student | Gaussian-mixture macro head over frozen features, highest-weight-mean decoding like the team's head |
| Costs | measured 4090 costs (2.2B: 85 ms per macro; CPU head update 2 ms) |
| PEAR | about 55 s (1 draw) / 120 s (2 draws) per label, on a separate machine |
| Run | 2 PEAR demos per kitchen task, then kitchen → living room → study → mixed → OOD visual shift |

**How to read the tables.**
- 8 paired seeds per arm, with the same layouts, starts and teacher noise across arms.
- Δ is the paired difference vs the reference arm, ± its 95% CI. A difference counts only if the CI excludes 0.
- **Final** = unassisted success over all 12 tasks after the mixed segment.
- **AUC** = mean unassisted success over the whole run, which measures learning speed.
- **Deployed** = success of the actual episodes, including teacher takeovers.
- **Reproduce:** `python -m opd_sim.experiments --seeds 8`. Full tables are in `runs/opd_sim/*.md`.

## Decisions and evidence

| Decision | Choose | Evidence (Δ vs reference, 95% CI) | Rejected, and why |
|---|---|---|---|
| Objective (E1) | **Two-draw NLL** (team's forward-KL) | Best among the safe objectives. MSE −0.056 ± 0.063 (AUC −0.040 ± 0.029); one draw −0.105 ± 0.081 | **accept-self** (AUC −0.095 ± 0.037): locks in the student's own errors. **best-of-K** (AUC −0.061 ± 0.038). **Pure reverse KL** and **RLVR** collapse (−0.37), even with a fair warm start and policy-gradient safeguards. **Ramp** (NLL + growing trace-conditioned reverse KL) is +0.054 ± 0.090, not significant, and needs a PEAR scoring endpoint. |
| Training-sample selection (E2/E2b) | **Weight by current NLL gap; add × LEPIG when updates per label are scarce** | 1 update per label: NLL×LEPIG **+0.074 ± 0.058**. 4 updates per label: NLL +0.065 ± 0.078 (n.s.) | **LEPIG alone** is consistently harmful (AUC −0.103 ± 0.050): it picks informative states the student already fits. Error priority and balanced sampling are neutral to positive. |
| Replay buffer (E5) | **Keep every labeled state** | Unbounded **+0.158 ± 0.070** vs FIFO-150. Labels are expensive and features are KBs. | No replay (recent window only) **−0.190 ± 0.104**. If a cap is ever needed, reservoir **+0.066 ± 0.035** and task-balanced **+0.047 ± 0.043** beat FIFO; LEPIG-curated eviction ≈ FIFO. |
| Whether to train (E3/E3b) | **Fixed, modest updates per new label (about 4)**, decided per round, not per step | About half of all single updates make held-out loss worse, even under fixed rules (SGD noise). Per-step predictors have no rank skill (Spearman ≈ −0.1 to 0.0) and stop training far too early (−0.32 to −0.36). Even a perfect per-step oracle only ties fixed-4 (−0.033 ± 0.108), with 10× fewer updates. | Calibrated per-step skipping, gap rule, probe-EMA (−0.089 ± 0.065), always-16 (−0.042 ± 0.069). Chunked early stopping with rollback ties fixed-4 (−0.009 ± 0.094) at 2× the updates. |
| Deploy gate (E3b/E3c) | **Non-inferiority gate on fresh labels**: deploy unless the new head is reliably worse | E3b: the prove-it-first gate costs learning speed (AUC −0.039 ± 0.033). E3c: the non-inferiority gate is cost-neutral (final +0.015 ± 0.092, AUC −0.012 ± 0.030) while blocking about 34 reliably-worse heads per run. | The simulator rarely regresses after training, unlike the team's real 10/10 → 6/10. The gate's value is regression protection, so it must not delay ordinary progress. |
| Who acts / which states to PEAR (E4/E4b) | **Adaptive handoff with an ensemble-disagreement takeover gate** (the team's EnsembleDAgger score) | OOD deployed success: proposal schedule 0.11–0.14 → ensemble gate **0.48–0.63** (+0.37 ± 0.15 and +0.49 ± 0.12 in two runs). Laplace gate +0.36 ± 0.11; entropy +0.31 ± 0.15; audits only +0.27 ± 0.09. | **Hindsight relabeling of failed episodes** is not supported: sharing the query budget starved takeovers, and a separate budget still did worse (0.32–0.41). **Cost:** adaptive variants lose some in-distribution deployed success (−0.14 ± 0.11), because they let the student act more during the trial phase. |

### Reading the "whether to train" result correctly

Training a head costs about 2 ms, so compute is never what makes an update a bad idea. The risk is a
regression. A single update's effect is mostly noise, so no cheap per-update predictor can sort good
updates from bad ones, and trying to do so mostly just stops learning. The robust design has two parts:
1. **Train a fixed, modest amount per new batch of labels.** Each fit is a single cheap CPU run.
2. **Put the intelligence into deployment.** A shadow head trains; the acting head is replaced only if
   fresh labels, which neither head trained on, do not show it to be worse.

This is what `experiments/real/fit_arm.py` implements (`decision: fixed`, `promotion: gated`, non-inferiority).

## Final head-to-head (E6): proposal baseline vs recommended system

**Proposal baseline:**
- MSE (DAgger);
- deterministic scheduled handoff with fixed audits;
- uniform replay over a FIFO-200 buffer;
- fixed 4 updates per label;
- no deploy gate.

**Recommended system:**
- two-draw NLL;
- NLL-gap sample weights;
- keep all labels;
- fixed 4 updates per label;
- non-inferiority deploy gate;
- adaptive handoff with an ensemble-disagreement takeover gate;
- under offline batch, the gate requests async labels instead of a takeover.

Both use the same PEAR settings. 8 paired seeds.

| link | arm | final | AUC | deployed, mixed | deployed, OOD | kitchen forgetting | PEAR h | labels |
|---|---|---|---|---|---|---|---|---|
| live | proposal | 0.285 | 0.225 | 0.604 | 0.016 | +0.115 | 24.5 | 700 |
| live | **recommended** | **0.451 (+0.167 ± 0.060)** | **0.308 (+0.083 ± 0.026)** | 0.562 (−0.042 ± 0.157) | **0.414 (+0.398 ± 0.115)** | −0.169 | 21.9 | 649 |
| offline batch | proposal | 0.123 | 0.105 | 0.104 | 0.023 | +0.057 | 48.4 | 1392 |
| offline batch | **recommended** | **0.345 (+0.222 ± 0.040)** | **0.109 (+0.109 ± 0.032)** above proposal | 0.240 (+0.135 ± 0.096) | 0.031 (+0.008 ± 0.076) | −0.174 | 46.8 | 1342 |

What the table shows:
- **The recommended system wins in both link modes,** on unassisted success and learning speed.
- **It uses fewer PEAR-hours.**
- **It turns kitchen forgetting into backward transfer** (negative forgetting), thanks to the kept-everything replay.
- **With a live PEAR link, it holds 41% deployed success through the OOD shift, versus 2%.**
- **Cost:** in-distribution deployed success is about equal (−0.042, not significant).

## PEAR link mode (E7): PEAR runs on a separate machine

| arm | final | AUC | deployed, mixed | deployed, OOD | labels | robot hours |
|---|---|---|---|---|---|---|
| live, proposal schedule (reference) | 0.385 | 0.286 | 0.656 | 0.109 | 670 | 13.8 |
| live, ensemble takeover gate | 0.372 (−0.013 ± 0.079) | 0.275 | 0.516 | **0.477 (+0.367 ± 0.151)** | 657 | 11.7 |
| offline batch, proposal schedule | **0.294 (−0.090 ± 0.063)** | **0.199 (−0.087 ± 0.036)** | 0.245 | 0.078 | 1292 | 0.3 |
| offline batch, ensemble gate as async labels | **0.262 (−0.122 ± 0.041)** | 0.196 | 0.214 | 0.039 | 1401 | 0.3 |
| offline batch, ensemble gate as safe halts | **0.286 (−0.098 ± 0.074)** | 0.200 | 0.198 | 0.055 | 1392 | 0.3 |

**A live network link to the PEAR machine is worth having.** Offline batch labeling learns significantly
worse, by about 0.09–0.12 final success, despite about 2× more labels. Two reasons:
- labels arrive one batch late (every 8 episodes here);
- they all come from states a weak student reached on its own. A live teacher instead leads early episodes and produces useful trajectories.

Without a live teacher, deployed success also stays low, because nobody can rescue an episode. The
price of the live link is robot wall time spent waiting for PEAR during takeovers, which is acceptable in
LIBERO because the simulator pauses. If only offline is possible:
- label in frequent, small batches (untested here: E7 used one batch every 8 episodes);
- start from a stronger offline PEAR warm start;
- within batch mode, the query rule and halting matter little.
