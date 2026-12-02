# SSR OPD Control — PEAR-to-vision robot distillation

[Phase 5 filtering and rescue experiments](docs/assets/handoff-rescue-opd/README.md) · [Object1 learning curves](docs/assets/multi-budget-opd/README.md) · [Earlier 500M demos](docs/assets/simple-opd/README.md) · [2.2B student results, videos and checkpoints](docs/assets/simple-opd-2.2b/README.md)<br>
[Simple handoff interface and live telemetry](docs/simple-opd-handoff.md)<br>
These pages contain the current package for the evaluation and scheduler teammates.

**What is trained:** the 500M and 2.2B VLM backbones are frozen. Learning updates
their 1.33M and 1.89M parameter NLL action heads, respectively; it does not
fine-tune the VLM weights. Both heads have 128-wide hidden layers. See the
[student architecture and training interface](docs/simple-opd-handoff.md).

The [local four-phase extension](docs/phased-opd-status.md) has completed its
Object1 learning curves at **18 → 32 → 53 unique states**. **2.2B demonstration-NLL
improves 5/20 → 16/20 at 32 states** (11 gains, no losses; Holm-adjusted paired
p=0.015625). This is off-policy PEAR distillation. Correction
regressions and the final-budget outcomes are preserved in the
[full curves and paired native videos](docs/assets/multi-budget-opd/README.md).
Phase4 device profiling is complete: both models ran concurrent GPU shadow-head
updates and ten atomic checkpoint swaps with PEAR stopped.
[Measured latency and memory](docs/simple-opd-handoff.md#concurrent-on-device-profile--december-2).
Phase 5 is complete on both twenty-start sets. For 2.2B, warmstart scores
**10/40**, demonstration-only training **27/40**, and the three rescue-trained
variants **2/40, 10/40 and 15/40**. These correction rounds do not establish an
aggregate OPD gain. A [selected before/after demonstration](docs/assets/handoff-rescue-opd/demos/22b-start37-rescue-learning.mp4)
shows real student-only improvement on start 37, alongside the aggregate regression.
The adaptive teacher also rescues TRAIN8 at step 179 after two student actions
and eleven PEAR actions; the matching student-only parent fails at 280.
[All paired outcomes, checkpoints, plots and collection costs](docs/assets/handoff-rescue-opd/README.md).
Phase2 scored 0/3 student-only and 0/3 adaptive. No Modal resources
are used.

The supplemental parent-preservation test produced **three genuine new student-only
TRAIN successes**: [TRAIN6](docs/assets/handoff-rescue-opd/parent-preservation/demos/train6-before-after.mp4),
[TRAIN7](docs/assets/handoff-rescue-opd/parent-preservation/demos/train7-before-after.mp4),
and [TRAIN8](docs/assets/handoff-rescue-opd/parent-preservation/demos/train8-before-after.mp4).
Sampled PEAR NLL plus a parent-distribution constraint changes success from
3/8 to 4/8, with three gains and two losses. It fails the preservation gate;
these demos establish specific learning, not a reliable aggregate OPD gain.
[All supplemental outcomes](docs/assets/handoff-rescue-opd/parent-preservation/README.md)
and [the observed visual-feedback instability](docs/assets/handoff-rescue-opd/protected-outputs/README.md)
are preserved. All GPU jobs are stopped; Modal spend is zero.

The following paragraphs describe the earlier, smaller experiments.

The completed **2.2B** addition uses the same eighteen clean demonstration states,
new CUDA features and five independent 400-update heads. Executed-action MSE
scores **2/4** across Object0/1 TRAIN0/1; both baselines, two-draw MSE and NLL
score **1/4**. Adding the PEAR demonstration teaches Object0 TRAIN0 (failure →
success at 131 steps) and retains Object1 TRAIN0 success (108). All twenty checks
disable the teacher. Median prediction latency is 83–86 ms on the RTX 4090,
with 4.251 GiB peak PyTorch CUDA allocation. This is demonstration learning on
demonstrated starts, not an OPD gain or a controlled scaling comparison.
[Before/after video](docs/assets/simple-opd-2.2b/object0-before-after.mp4) ·
[Full results](docs/assets/simple-opd-2.2b/results.json).

The 500M MSE student succeeds on Object0 TRAIN0 (129 native steps) and Object1 TRAIN0
(100), with zero teacher calls. Both starts were demonstrated. The package includes
the before/after teaching video, portable heads, features, and measured CPU latency.
The completed six-state-per-arm correction round scored **0/2 for DAgger-MSE versus
1/2 for its replay control**, and **0/2 for distributional OPD versus 0/2 for its
replay control**, on Object0 TRAIN0/1. Both controls received the same 200 extra
updates. These demonstration successes therefore do not establish an OPD gain.
[Simple handoff interface and observed outcomes](docs/simple-opd-handoff.md).

The larger historical comparisons below remain available, including their failures.

**The 500M base-VLM student has working native LIBERO demos, but the tested OPD
round has not improved success.** A completed ten-start comparison scored
**10/10 before OPD, 9/10 after OPD, and 9/10 after demonstration-only extra
training**. The three originally published post-OPD demos still reproduce 3/3
with teacher assistance disabled.
The corresponding MSE comparison is also complete: **3/10 before corrections,
1/10 after corrections, and 3/10 after demonstration-only extra training**.
Neither method has demonstrated a reliable learning gain in these probes.
The frozen 500M distributional comparison on **VAL10–19** is now complete:
**10/10 warmstart, 6/10 OPD, 10/10 demo-only replay**. All 296 recorded commands
reproduce exactly from the saved features and checkpoints. This is an observed
regression on those starts, with zero teacher assistance or evaluation updates.
[Validation results and uncertainty](docs/assets/object1-stability/validation.json).
The task is LIBERO Object1, putting the cream cheese in the basket. These are
development comparisons; the videos use TRAIN0/1/3. They do not qualify autonomous
handoff. This is a frozen vision-language backbone with a learned action
head, not a robotics-pretrained VLA.

[Student TRAIN0 video](docs/assets/base-vlm-opd500-demo/student-train0.mp4) ·
[TRAIN1](docs/assets/base-vlm-opd500-demo/student-train1.mp4) ·
[TRAIN3](docs/assets/base-vlm-opd500-demo/student-train3.mp4) ·
[Exact checkpoint](docs/assets/base-vlm-opd500-demo/checkpoint.pt) ·
[Measured results](docs/assets/base-vlm-opd500-demo/opd-results.json)

| Base VLM / learned head | PEAR demonstration initialization | After 50 OPD updates |
| --- | --- | --- |
| SmolVLM-256M / weighted arm MSE + gripper CE | 1/3 | 0/3 |
| SmolVLM-256M / conditional-mixture sample NLL | 3/3 | 1/3 |
| SmolVLM2-500M / weighted arm MSE + gripper CE | 0/3 | 1/3 |
| SmolVLM2-500M / conditional-mixture sample NLL | 3/3 | **3/3** |

All four heads start with the same eight genuine PEAR demonstration states and
400 updates. The teaching round collects two actual PEAR action samples at each
of eight states visited by the four students: two own-policy states per learner
and six same-round replay states from the other learners. Every head then receives
the same eight K2 states plus the original eight K1 demonstrations, with equal
weight per state. Historical correction labels are excluded. Each frozen native
evaluation uses the same three starts and official 280-step horizon. There are
zero teacher actions or optimizer updates during evaluation.

The distributional objective is teacher-sample negative log likelihood, i.e.
Monte Carlo forward KL up to the teacher entropy. Gradients update only the
action head; they do not pass through the simulator or PEAR. The MSE comparator
is a fixed-variance Gaussian objective plus categorical gripper CE. The mixture
also changes density capacity and learns variances, so this is not a loss-only
ablation. Neither experiment uses PPO, REINFORCE or an information-gain weight.

The 500M distributional result preserves an already successful demonstration
initialization; it does **not** prove that this OPD round improved its success
rate. The 256M regression is retained in the table.

The expanded comparison predeclared all TRAIN starts 0–9 and kept final starts
40–44 unused. All three arms share the unchanged 400-update 500M warmstart;
both continuations receive 50 additional updates with identical optimizer
settings and unchanged input normalization. OPD fails start9, while the
demonstration-only continuation fails start3. Both failures reach the full
280-step horizon. All 270 recorded commands independently reproduce exactly
from their saved features and checkpoints, with zero teacher assistance or
updates during evaluation. Thus neither continuation demonstrates a success
gain, and additional optimization alone also regresses on this small check.
These are development results, not held-out generalization or evidence that
MSE would fix the problem. [Complete comparison and audit](docs/assets/base-vlm-learning-gain/comparison-audit.json)
· [Predeclared protocol](docs/assets/base-vlm-learning-gain/protocol.json).

The matched 500M **MSE** comparison uses the same ten TRAIN starts and the same
400+50-update design within its own loss family. Its warmstart succeeds on
starts5/6/7, PEAR-correction continuation on start0, and demo-only continuation
on starts0/5/7. All 727 recorded actions reproduce exactly; every unsuccessful
episode reaches the full horizon. The earlier 0/3→1/3 MSE result is therefore
not evidence that the new PEAR corrections caused that success: the demo-only
control also succeeds on start0.
[MSE comparison audit](docs/assets/base-vlm-mse-learning-gain/comparison-audit.json)
· [MSE protocol](docs/assets/base-vlm-mse-learning-gain/protocol.json).

The completed short pilot uses each parent's own TRAIN decisions, retaining the
original PEAR demonstrations and equal-update controls. It freezes the head's
feature trunks and variances and fits only its final predictions. On TRAIN0–9,
MSE corrections score **0/10 versus 2/10** for their matched control;
distributional corrections score **9/10 versus 10/10** for their matched control.
All 619 commands reproduce exactly, and all frozen tensors remain unchanged.
This ablation did not solve the learning problem.
[Frozen-trunk audit](docs/assets/object1-stability/stable-native-audit.json) ·
[All original VAL stage measurements](docs/assets/object1-stability/stage-metrics.json).
See the
[agent context and next experiments](docs/agent-context-20261201.txt). A separate
[statistical protocol](docs/assets/base-vlm-learning-gain/statistical-protocol.json)
reserves 75 task/start pairs for the final frozen comparison, with exact paired
tests and correction for two primary hypotheses. Those final tests have not
run; positive significance is not an achieved result or a guarantee.
That deferred protocol needs an exposure audit before use: Object1 starts25–29
were already evaluated in the historical 256M study, so its proposed final set
must not be described as globally unseen.

The 256M failed rollout closes above the object and then carries an empty
gripper. Its saved demonstration fit remains good, but commands between those
examples change: on one identical archived observation the selected mixture
component changes from a downward command to an upward/sideways command.
That counterfactual action comparison identifies instability; it is not a
counterfactual simulator success test.
[Paired action audit](docs/assets/base-vlm-learning-gain/action-drift-audit.json)
· [Actual before/after camera observations](docs/assets/base-vlm-learning-gain/256m-before-after-observations.png).

Generic prompting of the
untouched VLMs scored 0/3; for the fair 500M JSON-format check, one episode
executed eight valid commands and failed at the full horizon, while two failed
to produce valid commands. Prompt failure and control failure are kept separate.
[All prompt variants and outcomes](docs/assets/base-vlm-opd500-demo/prompt-baseline-results.json).

The post-OPD policies also received two **untrained zero-shot transfer tasks**:
LIBERO Goal0 (open the middle drawer) and Goal7 (turn on the stove). All four
policies failed both tasks at their full 300-step horizons: **0/8**, with no
teacher actions, labels or updates. This demonstration has not acquired those
additional skills. [Transfer results](docs/assets/base-vlm-opd500-demo/transfer-results.json).

The delivered 500M checkpoint measured **51.4 ms median camera-to-macro-decision
inference** on the local RTX4090, with 1.10 GB peak PyTorch-allocated GPU memory
(1.15 GB reserved). This is encoder-plus-head inference, not an entire simulator
step or a physical robot servo deadline. All eight recorded-observation actions
reproduced within 1e-6 under that profile.
[Device measurements](docs/assets/base-vlm-opd500-demo/device-profile.json).

**The explicit student→PEAR→student handoff also has a successful native demo.**
At the grasp boundary, three student actions are followed by one real PEAR
close-gripper command and then four student actions, reaching success in 114
native steps. An earlier alignment-boundary handoff transferred authority
correctly but failed the task at 280 steps. Both attempts are retained; this is
an externally selected mechanism drill, not a learned recovery trigger.
The same checkpoint's CPU-only control succeeded twice on the same TRAIN0
start, with about 7.24 s median inference per action. The student used CPU
float32 while the local PEAR teacher occupied the 4090.

[Labeled successful handoff](docs/assets/base-vlm-opd500-demo/handoff-grasp-captioned.mp4) ·
[Unmodified native clip](docs/assets/base-vlm-opd500-demo/handoff-grasp-native.mp4) ·
[Earlier failed alignment handoff](docs/assets/base-vlm-opd500-demo/handoff-alignment-failed.mp4) ·
[Handoff audit](docs/assets/base-vlm-opd500-demo/handoff-2-audit.json) ·
[Loading and scheduler interface](docs/scheduler-interface.md#current-base-vlm-demonstration-package).
The labeled clip retains all native frames and adds an actor banner outside the
camera image. It shows simulation time; the 8.53 s teacher-query pause is not
part of the native frame sequence.

The current scope is this small base-VLM OPD demonstration, the MSE comparison,
and an explicit student/teacher handoff mechanism. The separate teammate owns
the compute scheduler. The user's later request explicitly permits an
MSE/DAgger-style comparison; the earlier DAgger-first project stage remains
historical scope. No long run or new Modal allocation was needed for this result.

To replay the three student-only demonstrations in the prepared Ubuntu
environment, use a new output directory:

```sh
PYTHONPATH=src .venv-smolvla/bin/python scripts/run_base_vlm_demo.py \
  --model-path external/smolvlm2-500m-video-4cde9d2 \
  --pear-root external/pear \
  --native-python external/pear-work/envs/libero/bin/python \
  --output runs/my-opd-demo
```

The command checks the checkpoint, source and local model-file hashes, then
runs three bounded native episodes. It needs the PEAR/LIBERO code and local
student model, but no running teacher server, teacher checkpoint, downloads or
training. Point the flags at the corresponding installs on another computer.

## Historical PEAR/vision experiments

The following checkpoints predate the matched base-VLM comparison above. Their
results remain unchanged and must not be mixed with the new checkpoint.

Exact command replay quantifies a partial improvement in the historical
**256M update400→update500 TRAIN3** example: consecutive held-lift steps increase
from **12 to 226**, and the closest held-object distance to the basket changes
from **37.72 cm to 1.37 cm**. Both still fail placement; the later policy carries
past the basket without releasing. Every archived macro-boundary camera and
measured state reproduces exactly. This selected example demonstrates partial
transport progress, not a controlled success-rate gain.
[Before/after video](docs/assets/pear-opd400-vs500-carry.mp4) ·
[Evaluation-only simulator measurements](docs/assets/object1-stability/partial-progress-pilot.json).

**The earlier published PEAR/vision student scored 2/3 on TRAIN0/1/3 and 5/20 on
held-out VAL10–29.** It is a separate-gripper sibling of the distributional OPD600
student: the learned arm path stays fixed while 100 updates fit an independent
gripper branch to the same 31 TRAIN observations. The held-out success rate is
**25%**, below the unchanged handoff admission gate. The requested project remains
unfinished: multi-task breadth, qualified autonomous handoff and the matched
label-budget comparison are unproven. No long run has started.

[Actual successful TRAIN1 rollout](docs/assets/pear-opd-separated-gripper-delivery/student-train1-success.mp4) ·
[Loadable head, support sidecar and exact source](docs/assets/pear-opd-separated-gripper-delivery/README.txt) ·
[Measured results and artifact pins](docs/assets/pear-opd-separated-gripper-delivery/delivery.json)

The requested project is **real PEAR teacher → vision student distributional
on-policy distillation and handoff in LIBERO + MuJoCo**. Skip the DAgger-first
stage; leave the compute scheduler to its separate owner. The main comparison
will initialize both students from the same PEAR demonstrations, then compare
teacher-visited and student-visited states at equal cumulative unique-label
budgets. This was the earlier project plan; the current requested comparison is
the 256M/500M MSE versus distributional experiment above. The eight inherited
demonstration labels count in both branches.
Shared initialization is now implemented; the matched comparison has not run.

## Earlier PEAR/vision status — December 1

The [separated-gripper integration reference](docs/assets/pear-opd-separated-gripper-delivery/README.txt)
contains the actual **1,130,560-parameter head**, its unchanged fixed normalizer,
the external frozen encoder contract and a separate support sidecar. It retains
**eight K1 PEAR demonstrations and 23 K2 student-state labels**, counted as 31
unique observations. This is an explicit architecture change and sibling of the
ordinary 700-update experiment, not a silent continuation or a new teacher.

Frozen CUDA-encoder/CPU-head evaluation succeeded on TRAIN0 in 8 macros/111 native
steps and TRAIN1 in 10/131; TRAIN3 failed at 23/280. The learned OPEN command now
arrives at the basket, but on TRAIN3 it accompanies a backward arm motion and the
cream cheese falls outside. Across the fixed held-out starts, **5/20 succeeded** and all
15 failures reached the 280-step horizon. There were no teacher actions,
optimizer updates, timeouts or truncations in either evaluation.

The 95% Wilson lower bound is **0.11186**, below the unchanged **0.6** TRIAL gate;
the exact-runtime controller remains `teacher_startup`. The package is an
**unqualified integration reference**, not handoff admission. Its
[experimental source ZIP](docs/assets/pear-opd-separated-gripper-delivery/experimental-source.zip)
contains the exact reviewed conversion/training scripts and tests; raw training
records and private ancestry are omitted. A separate zero-update conditional-OPEN
candidate is outside this published artifact and its results.

The preceding ordinary **700-update distributional OPD experiment scored 1/3** on
TRAIN0/1/3. Two fresh PEAR K2 pairs labeled preserved states from the current
600-update GPU student; 100 ordinary likelihood updates fitted all **31 states**
(23 K2 corrections plus eight K1 demonstrations). The saved basket observation
changed from HOLD to OPEN, but the full rollout took a different earlier arm
trajectory and released too late. Better fitting did **not** improve task success.

All 57 saved-state runtime checks passed before the frozen robot test. TRAIN0
succeeded in 8 macros/114 native steps; TRAIN1 and TRAIN3 failed at the full
280-step horizon. There were no teacher actions or updates during evaluation.
[Measured 700-update result](docs/assets/pear-opd700-summary.json) ·
[Actual 600 versus 700 TRAIN3 video—both fail](docs/assets/pear-opd600-vs700.mp4).
That ordinary full-head checkpoint did not proceed to held-out validation or a
long run. The separated-gripper sibling and its own validation are reported above.

The immutable **600-update checkpoint** remains available as an
[unqualified integration reference](docs/assets/pear-opd600-delivery/README.txt),
with its exact head, fixed normalizer, external encoder contract and separate
natural-risk support sidecar. It contains **21 K2 student-state labels plus eight
K1 demonstrations**. Frozen CUDA-encoder/CPU-head evaluation scored **1/3 on
TRAIN0/1/3**: TRAIN0 succeeded in 8 macros/111 native steps; TRAIN1 and TRAIN3
reached the 280-step horizon. Both failures now grasp and lower the cream cheese into
the basket, but never issue OPEN. There is no held-out or handoff qualification.

CPU/GPU numerical parity does not ensure identical closed-loop trajectories.
Later experiments have not changed this published checkpoint.
[Artifact and measured-result pins](docs/assets/pear-opd600-delivery/delivery.json) ·
[Loading and scheduler handoff contract](docs/scheduler-interface.md#portable-opd600-integration-reference).

The warmstart uses eight verified observations and eight actual actions from a
successful BF16 PEAR full-history demonstration, then 400 likelihood updates.
Its frozen SmolVLM-256M encoder supplies semantic features alongside two-camera
spatial RGB, robot proprioception and the previous confirmed transition. It does
not receive privileged object poses or scripted task actions.

| Warmstart | Training labels / updates | Native student-only result |
| --- | --- | --- |
| Original semantic gain 1.0 | Same 8 K=1 demonstrations / 400 | TRAIN0 failed at the full 280-step horizon |
| Fixed semantic gain 0.05 | Same 8 K=1 demonstrations / 400 | TRAIN0 succeeded: 8 actions, 112 steps |
| Gain 0.05, additional starts | No further labels or updates | TRAIN1 failed: 17 actions, 280 steps; TRAIN2 succeeded: 8 actions, 112 steps; TRAIN3 succeeded: 8 actions, 120 steps |

The change reduces the standardized semantic blocks' input magnitude before
fitting; it preserves the encoder, model architecture, RGB/proprioceptive scales
and training data. Training-state mean per-axis translation error is **0.00314
cm**, with **8/8 correct gripper classes**. These are fitting metrics, not a
held-out accuracy estimate. Calibration uses TRAIN0 only and remains explicitly
ineligible for production qualification.

Frozen warmstart VAL10–29 evaluation
finished at **11/20 successes (55%)**, with no teacher assistance or weight
updates. All nine failures reached the native horizon; none was truncated.
Its 95% Wilson lower bound is 0.3421, below the unchanged 0.6 handoff TRIAL gate.

**Actual distributional OPD has now run from this warmstart:** the local PEAR
NVFP4 teacher returned two samples at each of seven student-visited TRAIN1 states.
The first four states received 100 updates, retaining the eight original K=1
demonstrations. Correction fitting error fell **3.27 → 0.30 cm**, but frozen
native evaluation succeeded only on TRAIN0; TRAIN1 and TRAIN3 failed. These
starts are now matched to the unchanged warmstart: **2/3 before versus 1/3
after OPD**, including a confirmed regression on TRAIN3.
The final teacher request timed out within the 20-minute limit. Three additional
validated recovery states were preserved. A separate bounded continuation now
fitted all seven saved states, then acquired four fresh student states after three
student-only prefix actions. The resulting **300 cumulative OPD updates / 19
unique states** still score **1/3** on TRAIN0/1/3. A replay-only intermediate
checkpoint scored 0/3. The next attempt accepted zero labels/updates because one
complete PEAR answer arrived in `reasoning` with empty `content`. A strict parser
repair now accepts only unambiguous, complete terminal action JSON; the failed
request was never imported retroactively.

The earlier completed lineage had **500 OPD updates, 17 K2 student-state labels
plus eight inherited K1 demonstrations**. Its 37 collection macros were all
student-controlled; 20 teacher requests include the preserved failed attempts.
A fifth collection round retained two valid TRAIN3 carry states and stopped when
the third K2 request contained a truncated choice. A separate **100-update offline
replay fit** consumed those saved labels without any new teacher or robot calls,
retaining the model initialization, Adam state, RNG, replay and calibration.

The correction changed the saved carry-state prediction from OPEN to HOLD. In the
actual frozen TRAIN3 rollout, the student now grasps, lifts and carries the cream cheese
to the basket area without the previous premature drop. It then keeps moving
instead of placing and releasing. Overall TRAIN0/1/3 remains **1/3**, compared with
**2/3 for the unchanged warmstart**: TRAIN0 succeeds in 8 macros/111 native steps;
TRAIN1 and TRAIN3 fail at the 280-step horizon. This demonstrates learned carry
behavior, **not improved task success or qualified handoff**.

On the same 25 saved training states, NLL improves **−18.8021 → −19.1148** and
categorical gripper agreement improves **24/25 → 25/25**. Agreement compares the
sign of the student command with retained teacher width signs, as the policy's
categorical loss does. These are fitting metrics, not held-out accuracy.
[R5/R6 evidence](docs/assets/pear-opd-round6-summary.json) ·
[Actual before/after carry video](docs/assets/pear-opd400-vs500-carry.mp4) ·
[Fourth-round evidence](docs/assets/pear-opd-round4-summary.json) ·
[Second-round evidence](docs/assets/pear-opd-recovery-round2-summary.json).

The fresh robot-state gain ablation remains rejected: its gain 1 control
reproduced the original weights exactly, while gain 10 scored 1/3 on the same
three starts. No existing actor's calibration was changed. No gates have been
weakened and no long run has started.
[Gain ablation evidence](docs/assets/pear-proprio-gain-ablation-summary.json).

### Earlier PEAR diagnostics — separate lineages

The four-state distributional OPD repair used **4 student-visited states, 8 BF16
PEAR samples and 400 updates**. Its training error fell from 3.69 cm to 0.73 cm,
but both its initial and trained students failed a complete 280-step trial.
Those results are unchanged and do not belong to the successful warmstart.
The original 1,200-update / 384-state experiment also remains at **0/30 validation
successes**.

The historical one-transition teacher pilot executed 24 commands and reached
97/280 native steps without success before its request cap. It was truncated,
and its planned student continuation was withheld. An earlier full-history
xhigh teacher demonstration succeeded; it does not qualify the different
one-transition label protocol.

[Earlier OPD fitting result](docs/assets/pear-v5-400-fit.png) ·
[Earlier failed student rollout](docs/assets/pear-v5-400-student-failed.mp4) ·
[Historical teacher pilot](docs/assets/pear-one-transition-pilot-summary.json)

All **seven** task cloud GPU resources were confirmed closed as of **12:14:31 UTC
December 1**. Reported usage is **$8.55995325**, not a final invoice; conservative
reservations remain **$19.00**, below the $20 ceiling. Both matched BF16 attempts
made zero teacher POSTs: the first stopped before creation; the second resource
was created but never assigned a task and was closed by independent guards.
There was no third allocation. The SDK event-loop repair was tested only against
existing closed resources. Local 4090 NVFP4 evidence remains separate from BF16
comparison evidence, which is still absent.
[Detailed robotics status](docs/robotics-status.md).
[Portable student and scheduler integration contract](docs/scheduler-interface.md#portable-measured-pear-baseline).

## Separate numerical-teacher diagnostics

The following results use a numerical teacher and privileged simulator state.
They test the learning, handoff, and export infrastructure; **they do not establish
PEAR distillation, vision-based learning, or completion of the requested project**.
Their checkpoints, scores, videos, and exports cannot qualify the PEAR long run.

Two controlled diagnostic policies solve native pick-and-place tasks. Each task-specific
43,792-parameter policy uses measured simulator state and a numerical teacher:

| Native task | Updates / student-state labels | Unassisted validation | Final student tests | Final handoff tests |
| --- | --- | --- | --- | --- |
| Cream cheese → basket | 3,300 / 704 | 30/30 | 10/10 | 10/10 |
| Butter → basket | 4,800 / 1,024 | 30/30 | 10/10 | 10/10 |

Student-only tests made zero teacher calls. Handoff used nine teacher audit
actions for cream cheese and ten for butter across their ten test episodes.
Separate injected-risk drills on both tasks verified student → teacher → student
control and successful placement. These demonstrate switching, not automatic hazard detection.

[Learned pick-and-place video](docs/assets/simple-cream-cheese-student.mp4) ·
[Frozen evaluation](docs/assets/simple-cream-cheese-v4-evaluation-summary.json) ·
[Handoff drill](docs/assets/simple-cream-cheese-risk-handoff.json)

[Butter student video](docs/assets/simple-butter-student.mp4) ·
[Butter evaluation and selection history](docs/assets/simple-butter-v4-evaluation-summary.json) ·
[Butter handoff drill](docs/assets/simple-butter-risk-handoff.json)

Inference exports for these numerical-teacher diagnostics, including the
224 KiB cream-cheese artifact, are retained as local-only evidence and are not
included in the published repository.

Both exported graphs also completed one native training-start integration check
with zero teacher calls. Plate pushing remains experimental: its best pilot
reached 2/3 training starts, and its final bounded continuation regressed to 0/3.
No plate qualification or final test was run.

### Other controlled diagnostic results

A separate experiment uses native LIBERO physics, measured simulator state, a
numerical teacher, and a small MLP student. It optimizes analytic Gaussian-arm
plus categorical-gripper KL on student-visited states. Training executes only
student actions; teacher trajectories do not initialize the policy.

The corrected reaching student passed 30/30 held-out validation starts and
10/10 final test starts after 600 updates and 128 labeled student states. Student
test episodes used zero teacher calls. Qualification promoted the checkpoint to
student-primary control; handoff also passed 10/10, executing 19 student actions
and one teacher audit action. This is a named reaching subtask, separate from
the full placement results above. Butter's earlier 18/30 and 27/30 validation
candidates were rejected, preserving final test starts until the selected
checkpoint qualified. Physical perturbation recovery and PEAR/vision transfer
remain unproven. The original PEAR long-run gate remains blocked.

[Controlled experiment protocol](docs/simple-libero-baseline.md) ·
[Frozen evaluation summary](docs/assets/simple-reach-v2-evaluation-summary.json) ·
[Learned student video](docs/assets/simple-reach-student.mp4)

## Set up robotics

```bash
uv sync --locked --python 3.11 --extra dev --extra vlm
uv run --extra vlm python scripts/setup_robotics.py
```

Setup pins PEAR and LIBERO source revisions, isolates simulator dependencies, and writes `runs/local-robotics.json`. macOS uses native OpenGL; Linux uses PEAR's LIBERO/Mesa installer. External sources and model weights stay under ignored `external/`. Setup does not provision compute or download the PEAR 27B teacher.

Set `teacher_url` and `teacher_model` in the generated configuration to the actual serving endpoint, then:

```bash
uv run --extra vlm ssr-opd train --config runs/local-robotics.json --output runs/robot-opd
```

Robotics training requires a passing, source-bound preflight report. No current
candidate has passed it; use the bounded diagnostics described in
[the rerun decision](docs/long-robotics-run.md) to investigate failures first.

The robotics configuration uses pretrained image-and-language features. Each experiment trains one LIBERO task with disjoint train/validation/test trial IDs. OPD uses sampled forward cross-entropy, recent/history replay, and fixed update counts. Teacher errors stop collection; they never silently substitute a scripted controller.

Use `mode: opd` for student-controlled robotics collection and evaluate handoff separately. The robot collector rejects the older mixed-policy `handoff` collection path; that mode remains available for toy diagnostics only. Resource-aware compute scheduling remains with the separate owner.

## Record a trained robot checkpoint

After PEAR-supervised training:

```bash
uv run --extra vlm ssr-opd robot-rollout --checkpoint runs/robot-opd/checkpoint.pt --output runs/robot-video --trial 40 --actor handoff
```

This records native agentview/wrist video and the actual actions, control owner, handoff reasons, and success. It rejects toy checkpoints. `--actor student` evaluates without PEAR queries; `--device mps` overrides the learner device for local playback. The simulator and pretrained encoder must be installed on that host.

## Verify the simulator independently

On the prepared macOS environment:

```bash
PYTHONPATH="$PWD/src:$PWD/external/pear" LIBERO_CONFIG_PATH="$PWD/.venv-sim/etc/libero" .venv-sim/bin/python examples/check_robotics.py --output runs/robotics-check
SSR_RUN_ROBOTICS=1 uv run --extra vlm pytest -q tests/test_robotics_integration.py
uv run --extra vlm pytest -q
```

The scripted check uses simulator object poses only to test mechanics. Those privileged poses are **not** inputs to the VLM or OPD supervision. On Linux, use the simulator Python/config paths under `external/pear-work/envs/libero` generated by setup.

## Checkpoints and results

Training writes configuration, encoder metadata, per-iteration metrics, validation curves, model/optimizer/replay/RNG checkpoints, and final evaluations. Resume uses the same settings with a larger iteration count; use a fresh output directory for an older checkpoint. Exact numerical resume is tested on CPU diagnostics, not across devices or remote stochastic teacher runs.

`ssr-opd export` exports the action head to `torch.export`. VLM metadata identifies the required frozen encoder and revision; the head artifact is **not the complete VLM**.

## Documentation and code

- [PEAR integration](docs/pear-integration.md)
- [Experimental RTX 4090 teacher setup](docs/teacher-4090.md)
- [Methodology and evaluation](docs/methodology.md)
- [Compute-scheduler interface](docs/scheduler-interface.md)
- [Earlier toy diagnostics](docs/results.md): software tests, not robotics results

`robot_sim.py` runs robot physics, `pear.py` supplies remote supervision, `vlm.py` encodes images and language, `policy.py`/`losses.py` define action distributions and the objective, `experiment.py` runs OPD, and `handoff.py` owns control authority. `robot_rollout.py` records robot-camera video.

The grid/reach environments remain fast regression diagnostics. They are not the project demonstration or a substitute for LIBERO evaluation.

## Edge compute scheduler

`edge_scheduler/` decides when the edge GPU trains between real-time student actions and which
replay samples to train on. Overview, results and usage: [docs/edge_scheduler.md](docs/edge_scheduler.md);
design rationale: [docs/scheduler_design.md](docs/scheduler_design.md).
Experiments: simulator pre-screen results in [docs/opd-sim-results.md](docs/opd-sim-results.md); the 4090
procedure in [docs/experiment-workflow.md](docs/experiment-workflow.md); an agent-executable version in
[docs/agent-runbook.md](docs/agent-runbook.md) (`experiments/real/` holds the fit, query, selection and report tools).
