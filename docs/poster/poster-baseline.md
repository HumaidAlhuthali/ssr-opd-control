# Poster baseline: NeurIPS 2026 workshop

This is the text and figure slots for each box in the template. **[FIG x]** marks a placeholder frame; the figure specs are at the end. Numbers come from the files cited under each figure spec. Sections marked *(pending)* stay empty until the 4090 runs finish.

**Suggested layout (landscape template):**
- a title band;
- Section 1 as a full-width strip;
- Sections 2–4 as three equal columns;
- Section 5 as a full-width bottom band.

For a portrait template, stack 1 → 2 → 3 → 4 → 5.

---

## Title band

**On-Policy Distillation for Adaptive Teacher–Student Robot Control**
*Continual distillation from a 27B reasoning teacher into a 2.2B on-device VLM policy, under real-time compute limits*

[Authors] · MIT · [workshop name] · [QR code → repo]

---

## 1 · Problem and our solution

**The problem.**
- Reasoning VLM policies such as **PEAR-27B** think, then output one end-effector action. They are capable but slow: **69 s median per call on an H200**, and far too large for robot hardware.
- Small VLM students run in real time on an edge GPU (**2.2B student: about 77 ms p99 per decision on an RTX 4090**), but start weak: **10/40** successes on LIBERO-Object.
- **Goal:** the student learns continually on the device from the teacher, while the robot keeps acting in real time. Teacher calls should go where they help most.

**Our solution: three parts that work together.**
1. **Distillation algorithm.** Which teacher data to train on, with which loss, and how much training.
2. **Handoff mechanism.** When the teacher should demonstrate, what to ask it, and when a newly trained student may take over.
3. **Compute scheduler.** One GPU runs inference, training and self-verification without missing a control deadline.

**[FIG 1] System overview.** Edge box (RTX 4090) with the student, scheduler, training and gate; separate GPU with the PEAR teacher; arrows for observations, actions, label requests and swaps.

**Setup:**
- **Tasks.** LIBERO-Object: Object1 is the main task, Object0 the old task, and Object2 the unfamiliar (OOD) task.
- **Teacher.** PEAR (Qwen3.8-27B, NVFP4), two sampled actions per query.
- **Student.** Frozen SmolVLM2-2.2B encoder plus a 1.88M-parameter Gaussian-mixture action head, one decision per macro action.
- **Evaluation.** Native closed-loop episodes on fixed start sets: starts 10–29 and 30–49, 20 each.

---

## 2 · Distillation algorithm: what data, which loss, how much training

**The question.** Which recipe actually raises closed-loop success, when every teacher label costs about a minute?

**Variants tested on the real system** (2.2B student, native LIBERO episodes):

| Variant | Result | Takeaway |
|---|---|---|
| Teacher **full demonstrations** vs **single-step corrections**, at 32 states each (same recipe) | **16/20 vs 2/20** | Demonstrations are consistent labels; corrections were not |
| Demonstrations (32 states) vs warm start (18 states), 3 seeds | **27, 28, 22 /40 vs 10/40** (11 starts gained, 0 lost; p = 0.0005) | The only significant real gain so far |
| Distributional loss (NLL on two teacher draws) vs MSE | **27/40 vs 11/40** | Model the teacher's spread, not its mean |
| Dropping demonstration replay | **0/20** | Always replay demonstrations |
| Gradient updates per round: 40 / 100 / 160 / 400 / 1,600 | **1 / 6 / 3 / 1 / 9 of 20** | Non-monotonic; no fixed rule is safe |
| Sample weighting (LEPIG, NLL gap, error) | **0–1 /20** | No gain; dropped |
| Two online correction rounds | **9 → 13 → 1 /40** | Unchecked updates can collapse the policy |

**Math box: two-draw forward-KL distillation.**

PEAR reasons before it acts, so each query gives samples, not a probability. Two reasoning traces give two actions, a₁, a₂ ~ p_T(·|x).

- **Monte Carlo estimate of forward KL:**

  KL(p_T ‖ p_S) ≈ const − ½ Σ_{k=1,2} log p_S(a_k | x)

- **Student likelihood:**

  p_S(a|x) = p(g_a|x) Σ_m π_{g_a,m}(x) 𝒩(a; μ_{g_a,m}(x), diag σ²_{g_a,m}(x))

- **Training weights:** demonstration states are weighted 2:1 against corrections in each minibatch.

Reverse KL is excluded: a probability conditioned on one sampled reasoning trace is not the marginal action probability.

**[FIG 2a]** Success by training data: warm start vs demonstrations vs corrections, with seeds.
**[FIG 2b]** Success against gradient updates, with the demonstration-only controls.

**→ Design choice.**
- Demonstration-heavy training: demonstrations are at least 75% of states and weigh 2:1.
- Two-draw NLL loss, with a fresh refit of the whole pool each round.
- Several candidate heads per round, chosen by the closed-loop gate (Section 3).
- *Fair matched-recipe rerun (P3, `F_fair` on `VAL 10–29`):* single-step corrections scored **`2.67/20` mean** across 3 seeds (`5, 0, 3 / 20` fresh; `6, 5 / 20` parent-init) vs `demos32`'s **`11.67/20`** (`11, 15, 9 / 20`, recipe check `8/20`) — decisively confirming demonstration-heavy under the exact same recipe.

---

## 3 · Handoff: who acts, what to ask the teacher, when a new student takes over

**The question.** Can an uncertainty signal decide when the teacher takes over? Can we tell whether a newly trained student is better before deploying it?

**Variants tested:**
- **Takeover signals** (unfamiliar Object2 states vs familiar Object1 states):
  - **Laplace** (last-layer) uncertainty: AUROC **0.74**, correlation with actual error **0.62**;
  - ensemble disagreement: 0.68 / 0.38;
  - mixture spread: 0.68 / 0.26.
  - **None met the pre-registered bar** (fire on ≥ 2× as many OOD states).
- **Mid-episode teacher rescues:** 1 clean rescue in 9 attempts. Training on rescues scored **2/40 or 10/40 vs 10/40**: no gain.
- **Deploy gate, label loss (open loop):** correlation with real success **0.14**. It would have deployed 4 heads that got worse and rejected both that improved, including approving a **16/20 → 3/20** regression.
- **Deploy gate, real episodes (closed loop):** success on 20 starts predicts success on 20 other starts at correlation **0.84** (29 real heads).

**Math box: last-layer Laplace uncertainty, our escalation signal.**

The student head maps frozen VLM features to a last hidden layer, φ(x) ∈ ℝ¹²⁸. From there it predicts a gripper class g and, for each class, a mixture of Gaussians over the end-effector action (weights π_{g,m}, means μ_{g,m}, std σ_{g,m}).

1. **Effective precision of the mixture head.**

   κ(x) = Σ_g Σ_m p(g|x) π_{g,m}(x) · mean_{d∈xyz} σ_{g,m,d}(x)⁻²

2. **Posterior over the last layer** (Fisher / Gauss–Newton, prior λ = 1).

   P = λI + Σ_{i∈pool} κ(xᵢ) φ(xᵢ)φ(xᵢ)ᵀ,  S = P⁻¹

3. **Online update when a teacher label arrives** (Woodbury, O(d²), microseconds).

   S ← S − κ S φ φᵀ S / (1 + κ φᵀ S φ)

4. **Epistemic score.** It is large where the labeled pool has not yet constrained the head.

   u(x) = φ(x)ᵀ S φ(x)

5. **Escalation tiers**, over the states the student visited.
   - Thresholds: τ_c = Q_{0.88}(u) and τ_d = Q_{0.95}(u).
   - Failed episode with max_t u(x_t) > τ_d → **full PEAR demonstration from reset**.
   - Otherwise, states with u > τ_c → **single-step corrections**: at most 3 per episode, at least 2 turns apart.
   - Correction cap: C ≤ D(1−ρ)/ρ with ρ = 0.75, where D is the number of demonstration states. This keeps demonstrations at ≥ 75% of the pool.

*Builds on last-layer Laplace (Daxberger et al., 2021). Our additions are the mixture-precision weighting κ and its use to tier teacher requests under a label budget.*

**Tested but not adopted: LEPIG, a closed-form label-value score for the linear-Gaussian last layer (after EPIG, Bickford Smith et al., 2023).**
- **Formula**, for target states T:

  LEPIG(x) = (1/|T|) Σ_{t∈T} κ_t κ_x (φ_tᵀ S φ_x)² / (1 + κ_x φ_xᵀ S φ_x)

  It is the expected reduction in predictive variance on the states the student will visit.
- **Real result:** as a sample weight it gave no gain (0/20), so it was dropped.

**Deploy rule (closed-loop gate).**
- Deploy c* = argmax_c s_c only if s_{c*} ≥ s_cur + 2 on the same 20 starts.
- Report the exact one-sided McNemar test: p = Σ_{k=g}^{g+l} C(g+l, k) 2^{−(g+l)}, where g is starts gained and l is starts lost.

**[FIG 3a]** Takeover-signal quality: AUROC and error correlation per signal, with the pre-registered threshold.
**[FIG 3b]** Open-loop vs closed-loop gate: two scatter panels, ρ = 0.14 vs ρ = 0.84.

**→ Design choice.**
- Uncertainty-**tiered** teacher requests:
  - the most uncertain failures get a **full demonstration from reset**;
  - milder ones get single-step corrections.
- Laplace uncertainty **ranks** queries but never triggers instant takeovers.
- A new head deploys only if it beats the current one by **≥ 2 of 20 closed-loop episodes**.

---

## 4 · Compute scheduler: inference, training and verification on one GPU

**The question.** Can the edge GPU keep making decisions on time while it also trains and tests new heads?

**Measured:**

| | Decision latency p99 | Extra GPU memory |
|---|---|---|
| Student alone (2.2B, RTX 4090) | 76.7 ms | — |
| + paced shadow training on the GPU | **91.7 ms** (under the 100 ms deadline) | **+60 MB (+1.3%)** |
| + **unscheduled** CPU training beside control | **393.9 ms (8.1×)** | — |

- **One gradient step:** 1.25 ms on the GPU (head only; encoder frozen and features cached from inference).
- **Swapping in a new head:** 9 ms median, done between macro actions.
- **Teacher:** 69 s median and 214 s p95 per call, on a separate GPU and fully asynchronous. **Teacher labels, not GPU time, are the scarce resource.**

**How it works:**
- **One GPU owner.** Work runs in strict priority order: live decision, then swap, then gate episodes, then training chunks.
- **Admission control.** An op starts only if `now + worst-case cost + guard < next decision`.
- **Budget and safety.** A token bucket and a front-loaded budget, and a cooldown after any deadline miss.

**Math box: deadline-safe admission and front-loaded budget.**

- **Admission rule.** Run op o now only if it finishes before the next decision:

  t + Û_o + g < t_next,  Û_o = max(1.3 · p99(o), max of its last 8 runtimes),  g = 10 ms

- **Learning budget** (token bucket). Learning GPU time refills at r ms per minute. An op needs Û_o tokens and is charged its actual runtime.
- **Front-loaded cap.** With a total budget B over horizon H:

  cap(t) = B · [(1 − ρ_r) + ρ_r · t/H],  ρ_r = 0.2

  80% of the run's learning budget is usable immediately, and the rest is released linearly.
- **Safety.** A deadline miss disables learning for 5 s. Inference is never delayed by learning.

**[FIG 4a]** Decision-latency distributions: solo vs paced shadow training vs unscheduled.
**[FIG 4b]** Scheduler timeline: live decisions with training chunks and gate decisions admitted into idle gaps.

**→ Design choice.** All learning runs as small, admission-controlled GPU chunks around the control loop. The teacher is never on the critical path.

---

## 5 · Final design and results on the real system

**Final system, based on Sections 2–4:**
1. **Student acts** on the device; every visited state is scored by Laplace uncertainty.
2. **Tiered teacher requests** using u(x) = φᵀSφ (Section 3).
   - u > τ_d on a failed episode: a full PEAR demonstration from reset.
   - u > τ_c: single-step corrections.
   - Demonstrations are at least 75% of the pool.
3. **Shadow training** of several candidate heads (two-draw NLL, fresh refit), admission-controlled on the GPU.
4. **Closed-loop gate.** A candidate deploys only if it gains at least 2 of 20 episodes, then is swapped in between macros.
5. **PEAR runs off-device and asynchronously.** The robot never waits for the teacher.

**[FIG 5] Final system loop diagram.**

**What changed from simulation to the real robot:**

| Design question | Simulator pre-screen said | Real system showed |
|---|---|---|
| Loss | NLL > MSE | **Confirmed** (27 vs 11 /40) |
| Replay | Keep all data | **Confirmed** (0/20 without demonstrations) |
| Updates per label | Fixed ~4 | **Refuted** (1/20) |
| Deploy gate | Open-loop non-inferiority | **Refuted** (ρ = 0.14), replaced by a closed-loop gate |
| Takeover signal | Ensemble disagreement | **Refuted**: Laplace is best, but none qualifies |
| Scheduling needed | Yes | **Confirmed** (8.1× vs 1.2×) |

**Key results of the full system on the RTX 4090** *(measured Dec 2, 2026; see `docs/full-system-4090-results.md`)*:
- **[FIG 6a] Real-time stress test** (`docs/poster/fig6a-stress-test.png`): archived-observation replay with replayed PEAR latencies (800 ms macro period, 100 ms deadline). `ResourceGate` keeps p99 within **`1.03×`** of `solo` (`106.9` vs `103.7 ms`) and cuts deadline misses **8.9×** vs `unscheduled` GPU (`5.1%` vs `45.3%`) and **11.5×** vs `unscheduled_cpu` (`58.4%`), while preserving **`80%`** of rounds (`8` vs `10`) and **`90%`** of updates/h (`43.3k` vs `48.1k`) at lower average GPU power (`202.8 W / 162.0 J/dec` vs `217.7 W / 173.9 J/dec`), `6.6 ms` p50 atomic swap, and `+147 MB` training VRAM overhead.
- **[FIG 6b] Continual learning curve** (`docs/poster/fig6b-learning-curve.png`, P2 Rounds 1–2 complete): monotonic improvement across 2 live rounds on RTX 4090 + off-device Modal B200 PEAR (`13.0–15.6 s`/turn): Round 0 (`warm18`) `5/20` VAL / `5/20` on `30–49` (`10/40`) → Round 1 deployed `fresh_u1600_s7` (`18` demos + `3` Laplace corr, `85.7%` demo share) at **`11/20` VAL / `13/20` on `30–49` (`24/40`)** → Round 2 deployed `fresh_u1600_s7` (`18` demos + `6` Laplace corr, `75.0%` demo-share guard triggered) at **`14/20` VAL / `17/20` on `30–49` (`31/40 = 77.5%`, `+21/40` over `warm18`)**, while teacher macro share dropped **2.5×** (`33.2% → 13.4%`).
- **[TABLE 6c] Gate decisions per round**:
  - *Round 1 (`VAL 10–29` vs `5/20`):* `fresh_u400_s7` `10/20` (`+7/−2`, $p=0.090$), `fresh_u400_s11` `2/20` (`+1/−4`, $p=0.969$, **blocked regression**), **`fresh_u1600_s7` `11/20`** (`+8/−2`, $p=0.055$, **DEPLOYED**).
  - *Round 2 (`VAL 10–29` vs `11/20`):* `fresh_u400_s7` `9/20` (`+3/−5`, $p=0.855$, **blocked regression**), **`fresh_u1600_s7` `14/20`** (`+4/−1`, $p=0.188$, **DEPLOYED**, `17/20` on `30–49`).
- **[FIG 6d] TinyML extras** (`docs/poster/fig6d-tinyml-extras.png`):
  - *Model scaling:* SmolVLM2-2.2B (`4.56 GB`, `91.7 ms` concurrent p99) hits **`16/20`** vs 500M (`1.10 GB`, `70.1 ms` p99) at **`5/20`** (`+3.2×` success while staying <100 ms).
  - *Compressed replay memory (`demos32`, seed 7, discrete gripper/history kept exact):* `fp32` `27.5 MB/1k` (`8/20`, team ref `11/20`) → **`fp16` `15.3 MB/1k` (`1.79×` smaller, `11/20` zero loss)** → **`int8` `9.2 MB/1k` (`2.97×` smaller, `0/20` total closed-loop collapse)**.

**Limitations.**
- 20 starts per evaluation.
- A single task family (`LIBERO-Object`, Object1).
- Starts `30–49` were reused from earlier development, so no result here is confirmatory.
- P1 timing/energy tests replay archived observations with replayed PEAR latencies on a desktop 4090 (even `solo` had `1.9%` misses at `103.7 ms` p99).
- P2 runs real LIBERO episodes and live off-device PEAR as separate ordered processes (full single-process scheduler integration is next week's work).

---

## Figure specs (for the next step)

| Slot | Chart | Data source |
|---|---|---|
| FIG 1 | System diagram (boxes and arrows) | Section 1 text |
| FIG 2a | Grouped bars: success /40 for warm18, demos32 (3 seeds), corrections32 (Phase 3), MSE vs NLL | `docs/phased-opd-status.md`, `docs/assets/orcd-runbook-r1-r7/job3b_summary.json` |
| FIG 2b | Line: success /20 against updates (40–1,600), with control markers (400 full-batch 17/40, 1,600 6/40) | `job1_summary.json`, `job8_summary.json`, `job9_summary.json` |
| FIG 3a | Bars: AUROC and error correlation per signal, dashed threshold line | `docs/assets/orcd-runbook-r1-r7/signal_check.json` |
| FIG 3b | Two scatter panels: open-loop t vs native Δ (ρ 0.14); success on 10–29 vs 30–49 (ρ 0.84) | `gate_check.json`; job summaries |
| FIG 4a | Latency distributions or p50/p95/p99 bars | `docs/assets/simple-handoff/concurrent-scheduler-profile.json`, `docs/assets/orcd-runbook-r1-r7/r7_timing.json` |
| FIG 4b | Timeline schematic of admitted ops between decisions | Scheduler design |
| FIG 5 | Final loop diagram | Section 5 text |
| FIG 6a–d | Pending | `runs/stress/summary/stress.md`, `runs/live/*` (from `docs/full-system-4090.md`) |
| EQ 1–4 | Equation images (Figma doesn't render LaTeX): forward-KL estimate, Laplace posterior and score, escalation tiers, admission rule | Math boxes in Sections 2–4 |
