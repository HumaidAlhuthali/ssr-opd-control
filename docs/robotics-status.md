# PEAR-to-vision robotics status

**The published separated-gripper PEAR/vision candidate scores 2/3 on TRAIN0/1/3
and 5/20 on held-out VAL10–29. It is not handoff-qualified.** The prior ordinary
700-update checkpoint scored 1/3 on the matched TRAIN starts; the K1 warmstart
had succeeded on 3/4 observed TRAIN0–3 starts. These are distinct candidates and
experiments. The requested OPD + handoff project remains unfinished, and no long
run has started. Numerical-teacher diagnostics below remain separate evidence.

The intended setup is LIBERO/MuJoCo, camera observations, measured robot
proprioception, actual PEAR samples and student-controlled OPD collection. The
DAgger-first stage and compute scheduler remain outside this work. Shared PEAR
demonstration initialization and handoff are in scope.

## Separated-gripper integration reference, December 1

The [published bundle](assets/pear-opd-separated-gripper-delivery/README.txt)
contains exact checkpoint
`8b6025a254c82df261b355b5f1df0be648703239413d097e24c7b05545066f46`,
its portable action head, fixed normalizer and external encoder contract, plus a
separate natural-risk support sidecar. It preserves the older public OPD600
reference. The [outer delivery record](assets/pear-opd-separated-gripper-delivery/delivery.json)
binds both native evaluations and the exact inference runtime.

This explicit architecture change starts from OPD600 and copies its learned body
into an independent gripper branch. The original arm/body/mixture parameters,
normalizer and covariance remain frozen. Only the gripper branch receives 100
ordinary state-mean marginal-NLL updates on the same **31 unique TRAIN states:
eight K1 demonstrations and 23 K2 corrections**. No new labels, teacher calls or
native actions are collected for this fit. Inherited Adam moments are mapped by
parameter name and head-row slice. The head has **1,130,560 parameters**, of which
562,700 were trainable in this fit. Initial distributions/actions match OPD600
bitwise on 31 training and 43 recorded inputs; all 74 arm outputs and mixture
logits remain bitwise unchanged after fitting. This is a sibling of full700,
not ordinary OPD continuation, and the original 400 K1 warmstart steps remain
separate from its inherited 600 OPD steps and 100 new gripper-only steps.

| Frozen separated-gripper evaluation | Outcome | Student macros | Native steps |
| --- | --- | --- | --- |
| TRAIN0 | Success | 8 | 111 |
| TRAIN1 | Success | 10 | 131 |
| TRAIN3 | Native-horizon failure | 23 | 280 |
| VAL10–29 | 5/20 successes; 15 horizon failures | All student-controlled | 280-step limit per episode |

[Actual successful TRAIN1 video](assets/pear-opd-separated-gripper-delivery/student-train1-success.mp4).
On TRAIN3, the student reaches the recorded release state and now opens, but
its simultaneous backward arm motion leaves the cream cheese at the basket rim; it
falls outside. Gripper fitting improved this local behavior without solving
arm/release coordination or generalization.

Both evaluations used the exact dense float32 CUDA encoder/CPU-head runtime,
math SDPA and TF32 disabled. Each passed all 43 same-candidate saved/fresh feature
checks before simulation. There were no teacher actions, optimizer updates,
execution errors, timeouts or truncated episodes. Validation starts 15, 19, 20,
26 and 29 succeeded; all other planned starts reached the full horizon. The
**95% Wilson lower bound is 0.111860**, below the unchanged **0.6** student-TRIAL
gate. The independently verified runtime-bound consumer remains
**`teacher_startup`**. No warmstart/CPU evidence is borrowed, and no VAL or TEST
features entered this fit. These are initial states of one cream-cheese task,
not breadth across tasks.

The [source ZIP](assets/pear-opd-separated-gripper-delivery/experimental-source.zip)
contains byte-identical reviewed `experiment.py`, `conversion.py` and focused
tests with a deterministic inventory. It omits private plans, original ancestry
and training records, so source review and portable inference are available;
standalone reconstruction of the measured training run is not. The raw head
payload also omits the optimizer and parameter-freezing policy. A separate
zero-update conditional-OPEN candidate is not part of this delivery.

## 700-update staged OPD result, December 1

The [closed experiment](assets/pear-opd700-summary.json) added two fresh PEAR K2
labels on archived observations visited by the current frozen GPU600 student.
These are TRAIN3 observations before turns 8 and 9, at native steps 113 and 125.
The teacher saw the original camera/proprioception/history context, without future
frames or action hints. This staged round made two teacher requests and **zero
new native actions**; it does not claim fresh simulator collection.

After reconstructing the exact GPU features, 100 ordinary marginal-NLL updates
fitted 31 unique observations: eight inherited K1 demonstrations and 23 K2
student states. The unchanged 600-update model, Adam state, RNG, earlier data,
normalizer and covariance were verified before fitting. The new checkpoint is
`758b9b4ddf1e8ab0521cf9c33dc57e790009825ed8599c1a6e267c1fcfebb264`.
At the saved basket observation its OPEN probability rose from 1.04% to 99.19%.

That fitting result did **not** become improved native success:

| Frozen GPU700 start | Outcome | Student macros | Native steps |
| --- | --- | --- | --- |
| TRAIN0 | Success | 8 | 114 |
| TRAIN1 | Native-horizon failure | 34 | 280 |
| TRAIN3 | Native-horizon failure | 35 | 280 |

All 57 same-head saved-state parity checks passed before simulator creation.
Evaluation used zero teacher queries or optimizer updates, and all episodes,
causal action chains and resource cleanup completed. The [actual comparison
video](assets/pear-opd600-vs700.mp4) preserves both complete TRAIN3 camera streams,
synchronized by native step; both episodes fail. Inference waiting time is omitted.

TRAIN3 grasps and carries, but begins a different lift-and-carry trajectory
before reaching the labeled release state. It subsequently moves with the
gripper closed, disturbs the basket and opens after losing its grasp. An
identical-observation GPU diagnostic shows that **both** heads select vertical
lift on the recorded600 turn4 state and lift-plus-carry on the recorded700
turn4 state, with substantial mixture-weight margins. A near-tie decoder change
is therefore unsupported. The update changed the trajectory enough that its
saved-state release correction did not transfer.

The completed separated-gripper sibling is reported above with its own held-out
evaluation. Its result does not alter this full700 checkpoint. Qualified handoff,
breadth and the matched-label-budget comparison remain unfinished; this result
does not authorize a longer training run.

## 600-update OPD integration reference, December 1

The [portable OPD600 reference](assets/pear-opd600-delivery/README.txt) contains
the actual checkpoint
`609a1cef6cc632fbd3df32871c924b6f4165d50a693545639298b2ebfa95c3b5`.
It has **600 cumulative OPD updates, 21 K2 student-state labels and eight inherited
K1 demonstrations**, or 29 unique TRAIN states. The 400 demonstration warmstart
updates remain separate. Collection records preserve 25 teacher requests,
including failed attempts, and 54 student-executed macros; teacher labels did
not authorize teacher control actions.

Frozen native evaluation used the pinned float32 CUDA encoder with a CPU head,
math SDPA and TF32 disabled. All 55 recorded-state parity cases passed using
this same 600-update head on both CPU and GPU features before native execution.
The later trajectories are a runtime-specific result, not identical CPU replay.

| TRAIN start | Outcome | Student macros | Native steps |
| --- | --- | --- | --- |
| 0 | Success | 8 | 111 |
| 1 | Native-horizon failure | 18 | 280 |
| 3 | Native-horizon failure | 17 | 280 |

Both failing trajectories now grasp, lift and lower the cream cheese into the basket,
but never issue OPEN. Overall success remains **1/3**. The subsequent700 experiment
above uses release supervision on preserved GPU-native states, because CPU and
GPU closed-loop trajectories can diverge despite tight saved-state parity. Those
labels and checkpoints are separate from this immutable reference.

The package includes the head, fixed normalization and a separate range-only
natural-risk sidecar; it excludes raw training observations, images, teacher
credentials, optimizer state and the compute scheduler. Both head formats
reproduce all 29 saved TRAIN features after relocation with **zero arm error and
exact gripper decisions**. Head/normalizer buffers and support bounds match
exactly without refitting. [Delivery evidence](assets/pear-opd600-delivery/delivery.json)
pins the newer packaging/handoff runtime commit separately from the frozen
training source. This is an **unqualified integration artifact**, not completed
OPD improvement, held-out qualification or demonstrated autonomous handoff.

## Earlier 500-update continuation, December 1

The completed lineage has **500 OPD updates, 17 K2 student-state labels and
eight inherited K1 demonstrations**, or 25 unique training states. All 37
collection macros were executed by the student. There were 20 teacher requests,
including three failed requests; no teacher action was executed during collection.
The 400 warmstart updates remain separate from these 500 OPD updates.

| Frozen checkpoint | TRAIN0/1/3 successes |
| --- | --- |
| Shared PEAR demonstration warmstart | 2/3 |
| OPD100 | 1/3 |
| Replay200 | 0/3 |
| OPD300 | 1/3 |
| OPD400 | 1/3 |
| Offline replay 500 | 1/3 |

Round 5 retained two new valid K2 TRAIN3 carry states after a four-action student
prefix. Its third request contained one length-truncated choice, so the entire
pair was rejected. All responses and failed-query accounting were preserved;
there were zero updates and the actor remained identical to OPD400. No redundant
native evaluation was run for that unchanged actor.

Round 6 fitted all 25 saved states for **100 offline replay updates**, with zero
new labels, teacher requests, encoder calls, resets or native actions. It retained
Adam moments, Torch RNG, every prior training row and fixed calibration/covariance.
Inherited teacher metadata is explicitly recorded as inherited, not a live health
check. The fit completed in 30.75 seconds with finite losses and gradients. Its
checkpoint is `9cbb0bd8fded3891a63579285c4e917c6926ccc577e487dc37f35ca46f17288f`.

| Same saved-state fitting metric | Before | After |
| --- | --- | --- |
| Mean NLL, all 25 unique states | −18.8021 | −19.1148 |
| Mean NLL, existing 23 states | −19.1792 | −19.1805 |
| Mean NLL, two new carry states | −14.4656 | −18.3602 |
| Categorical gripper agreement | 24/25 | 25/25 |
| Critical carry state's HOLD probability | 0.2558 | 0.9981 |

Gripper agreement maps each teacher width and deterministic student command to
its sign: CLOSE, HOLD or OPEN. Width magnitudes such as −0.125 and −1 represent
the same class under the actual hybrid loss and controller. Agreement means the
student class matches at least one retained teacher sample at that state. These
are training-state metrics, not held-out accuracy or teacher qualification.

Frozen native evaluation completed cleanly in 431.78 seconds, without teacher
queries, updates, aborts or truncation:

| Start | Outcome | Student macros | Native steps |
| --- | --- | --- | --- |
| TRAIN0 | Success | 8 | 111 |
| TRAIN1 | Native-horizon failure | 30 | 280 |
| TRAIN3 | Native-horizon failure | 17 | 280 |

TRAIN3 now closes around the cream cheese, lifts it with a measured 4.2 cm finger gap,
and carries it above the basket. Original camera frames confirm the object is
held. The prior OPD400 actor opened and dropped it at the first carry turn; the
new actor retains HOLD there. At native step 87 it is at robot-base
XYZ (60.0, 11.3, 20.3) cm, then carries farther to Y24.9 cm and raises to Z24.1 cm instead
of descending and placing. It continues past the basket and never issues OPEN.
TRAIN1 still misses the grasp; TRAIN0 success is retained. Thus the learned carry
correction is visible in native execution, while **overall task success remains
1/3 and placement is unresolved**. No scripted grasp, placement rule or privileged
object-state input was inserted.

The earlier parser repair remains strict: only complete, unambiguous terminal
fenced action JSON can fall back from empty `content` to a documented reasoning
field. The historical failed response was not imported retroactively. Truncated
K2 pairs remain rejected as a whole. The teacher remains unqualified, and the
unchanged warmstart's held-out result is still 11/20 with a Wilson lower bound
below the handoff gate. No gate was weakened and no long run has started.

The fresh proprioception-gain ablation remains rejected: gain 10 scored 1/3 versus
the original 2/3 on matched starts, despite exact gain 1 tensor reproduction and
tight fitting of the same eight demonstrations. Its diagnostic action replay
matched all 37 macros, 280 task steps and original camera pixels; neither fingerpad
ever contacted the target cream cheese. Privileged contact readings were used only for
failure analysis, never as features, labels or action inputs.
[Paired ablation evidence](assets/pear-proprio-gain-ablation-summary.json).

As of **12:14:31 UTC December 1**, all **seven** task cloud GPU resources were
provider-confirmed closed. Reported usage is **$8.55995325**, not a final invoice;
conservative reservations remain **$19.00** under the $20 ceiling. Both matched
BF16 attempts made **zero teacher POSTs**. The first stopped in preflight before
creation; the second resource was created but never assigned a task, and
independent guards confirmed its closure. No third allocation occurred. The SDK
event-loop repair was tested only against existing closed resources; it does not
establish a successful BF16 server or a BF16/NVFP4 comparison.

[R5/R6 counts, fit and native evidence](assets/pear-opd-round6-summary.json) ·
[Uncut native carry comparison](assets/pear-opd400-vs500-carry.mp4) ·
[Video provenance and limitations](assets/pear-opd-carry-comparison-summary.json) ·
[Fourth-round history](assets/pear-opd-round4-summary.json) ·
[Second-round history](assets/pear-opd-recovery-round2-summary.json) ·
[Measured handoff signal limitations](scheduler-interface.md#handoff-package-and-readiness)

## Successful PEAR demonstration warmstart, December 1

A verified BF16 PEAR full-history/xhigh episode supplies **8 unique observations
and 8 single actions** for cream cheese → basket (`libero_object`, task 1,
TRAIN0). Training performs 400 full-batch negative-log-likelihood updates, with
each demonstration row included once. This is **K=1 supervised warmstart**, not
distributional OPD on student states. No new teacher requests or native actions
occur during this offline fit.

The gain-0.05 checkpoint's frozen native evaluations are:

| Start | Result | Student macro actions | Native steps | Teacher queries/actions |
| --- | --- | --- | --- | --- |
| TRAIN0, demonstrated start | Success | 8 | 112 / 280 | 0 / 0 |
| TRAIN1, additional start | Failure at full horizon | 17 | 280 / 280 | 0 / 0 |
| TRAIN2, additional start | Success | 8 | 112 / 280 | 0 / 0 |

The first rollout's success, zero teacher calls, unchanged weights and unchanged
source are recorded in its native evaluation summary. TRAIN1/2 use the same
frozen checkpoint without further labels or updates. Overall this is **2/3
training-start successes**, or **1/2 on the additional starts**. No validation or
final-test start is used here. A three-start diagnostic is not a qualified
success-rate estimate.

[Actual TRAIN0 student video](assets/pear-bootstrap-gain005-student-success.mp4) ·
[Public measured summary](assets/pear-bootstrap-gain005-summary.json)

The checkpoint SHA256 is
`00633d39f77fe120ee5f60bb11d6fda265ef0bf9a9efb6fe466da331849a9238`.
Its frozen SmolVLM encoder has 256,484,928 parameters; a small hybrid Gaussian-arm /
categorical-gripper head consumes 4,254 features comprising previous/current
semantic and spatial RGB features, robot proprioception, the confirmed previous
action and a history-valid mask. Privileged object state, teacher reasoning and
scripted task actions are not student inputs. The fitted mean per-axis XYZ error
on the eight demonstration states is **0.003137861 cm** and gripper classification
is **8/8 correct**. Those are training metrics only.

The additional unchanged-checkpoint TRAIN3 control succeeded in **8 macros /
120 native steps**, with no teacher queries or updates. This completes a matched
TRAIN0/1/3 comparison: **warmstart 2/3 versus first OPD batch100 1/3**. TRAIN3
regressed after OPD, so lower correction fitting error is not task improvement.
Across all four warmstart training starts observed so far, success is 3/4; the
separate held-out result remains 11/20.

### What changed after the first warmstart failed

The gain-1.0 warmstart fitted these same eight feature/action rows but failed
TRAIN0 after 19 commands and the full 280 native steps. Re-encoding its archived
observations reproduced the saved actions exactly. A read-only counterfactual
replaced selected feature blocks with the corresponding demonstration blocks.
Replacing the semantic blocks recovered predictions close to the demonstration;
replacing RGB or proprioceptive blocks alone did not have the same effect.
For example, on the eighth saved observation, the original predicted Z command
was about **−1.91 cm** against the demonstration's **−18 cm**; substituting its
semantic blocks produced **−18.02 cm**. These counterfactual actions were never
executed. This diagnoses feature sensitivity on those rows, not visual necessity
or generalization.

The reviewed retry fixed semantic gain at **0.05 before optimization** by dividing
only the fitted semantic scale buffers by 0.05. The encoder, architecture,
physical RGB/proprioceptive scaling, labels and raw feature tensors stayed the
same. The subsequent TRAIN0 success supports this bounded repair; it does not
show that feature scaling alone solves other tasks. Single-demo normalization
still records calibration trial `[0]` and `production_calibration_eligible=false`.
The long-run calibration and native/conditioning requirements below are intact.

### Bounded OPD and handoff checks

The first bounded OPD probe has run from this successful warmstart. It loads the exact frozen checkpoint and gain,
uses fresh Adam, and permits at most 16 new student-owned states with K=2 actual
PEAR samples and 400 updates. Each new state's loss averages its two samples;
each inherited demonstration contributes its one original action. Collection
executes the deterministic student action before querying its saved pre-action
observation. Per-batch checkpoints, all samples, HTTP responses and raw
observations are retained. A separate frozen evaluation makes no teacher calls.

The first opt-in teacher pilot was stopped after an experimental runner bug
omitted the gripper clarification from the actual HTTP request. Its output is
invalid as evidence for the revised protocol, not a failed qualification of
that protocol. No new student labels or updates were collected. The request path
is fixed with an end-to-end HTTP regression test; 110 focused tests pass. A
corrected pilot verified all five successful HTTP requests, executed five actions
over 61 native steps, and then aborted when the sixth request timed out near its
finite deadline. It remains incomplete and unqualified. The successful
full-history demonstration does not qualify this different label protocol.
Frozen unassisted evaluation on VAL10–29 completed with **11/20 successes (55%)**.
All 20 episodes completed, with nine native-horizon failures, no truncations,
no teacher queries, and no weight or calibration changes. These are starting
states of one task, not 20 different tasks. The independent audit verified 818
artifacts, 47 source hashes, and six parent bindings. The 95% Wilson lower bound
is **0.3421**, below the unchanged **0.6** handoff TRIAL threshold.
PEAR/vision handoff remains unqualified and unproven. A teacher-assisted episode cannot be reported
as student-only success, and synthetic switching tests cannot supply native
qualification evidence.

The bounded B200 session closed by its **08:19:48 UTC on December 1** hard
deadline. Provider inventory and terminal checks confirmed all six cloud GPU
sessions closed at 08:20 UTC. Its $3.55 reservation leaves total conservative
reservations at **$18.60**, below the $20 ceiling. Nonoverlapping reported usage
was **$8.55994670** at closeout; it is not a finalized invoice. No new student OPD
run occurred during this session.

Local NVFP4 qualification continues separately. A serving audit found that six
GB of CPU offloading reduced generation to about two tokens/second. The same
checkpoint's previously verified zero-offload, .93 GPU allocation, four-image,
10240-token profile has been restored: 19.75 GiB of weights and 1.11 GiB of KV
cache fit the 4090. Historical steady generation was about 30.8 tokens/second;
the restored server now generates about 29–31 tokens/second. Its first complete
600-second diagnostic budget ended after 14 confirmed macros and 167/280 native
steps without task success. It is an interrupted diagnostic, not a completed
native-horizon failure. It shows target/grasp confusion despite correct command
execution, so it supplies no teacher qualification or student labels.

The 09:00–09:20 UTC local correction probe used xhigh reasoning, at most 7,000
output tokens per sample, K=2, eight planned TRAIN1 states and at most 200 updates.
It completed **seven valid K2 states / 14 real choices**, with eight confirmed
student actions over 102 native steps and no teacher-executed actions. The eighth
request timed out without a response. The first four labeled states received
**100 updates**; three additional states, including OPEN/recovery labels, remain
saved in the interrupted checkpoint but untrained. No batch200 exists.

Independent fitting audit: correction mean per-axis XYZ error fell **3.2668 →
0.2969 cm**; demonstration error changed **0.00314 → 0.02738 cm**, with all gripper
classes retained. The state-averaged K1/K2 objective, exact HTTP samples, source
bindings, gradients and frozen normalization/covariance passed audit. All 14
teacher samples had zero rotation deltas; no inverse-variance rotation-gradient
pathology occurred.

Frozen batch100 native results were TRAIN0 success (8 macros / 113 native steps),
TRAIN1 failure (23 / 280), and TRAIN3 failure (21 / 280), with no teacher calls.
The changed TRAIN1 approach introduced an intermediate-height observation where
the policy closes too high. A read-only feature audit reproduced the action
exactly and found weak height sensitivity: changing only the recorded Z feature
did not change CLOSE, while substituting the preceding frame's RGB changed it
to HOLD. The training set lacks an open-gripper descent state near that height.
These diagnostic counterfactuals were never executed.

The subsequent bounded continuations preserved the verified optimizer and all
saved states, then queried fresh student-owned TRAIN1 trajectories near descent.
Their completed outcomes are reported above. The lineage remains unqualified. Held-out validation, teacher competence and handoff
admission are separate, and the thresholds and final-test split are unchanged.
[Exact bounded-run accounting](assets/pear-opd-local-train1-xhigh-summary.json).

## Planned PEAR comparison

Page 4 of the project plan proposes the same PEAR demonstration initialization
for both students, followed by teacher-state collection for one and student-state
collection for the other. Shared initialization is now implemented and has the
bounded native result above. The teacher-state versus OPD comparison, matched
update/unique-label budgets, and held-out evaluation are still pending. Each
branch's cumulative unique-label count must include the eight inherited labels;
replay adds no labels. Existing pure-OPD runs used different initializations and
remain separate historical diagnostics. Neither numerical-teacher results nor
this small warmstart qualify the full PEAR/vision comparison or handoff.

## Historical diagnostics

The sections below preserve outcomes and diagnoses at their named stages.
Statements about the then-current student and earlier gates apply to those
lineages; the milestone above and the five-start requirements under
“Evidence required before a longer PEAR run” describe the present status.

## Exact label-protocol pilot, December 1

This historical bounded check ran the actual BF16 PEAR teacher alone using the student's
label protocol: medium reasoning, one previous confirmed transition, upstream
macro actions, task 1 and TRAIN start 0. It made 24 requests, executed all 24
actions and generated 9,587 completion tokens. It did not finish the task before
the predeclared 24-request cap, reaching 97 of 280 native steps. The record is
**truncated by the diagnostic budget**, not a full-horizon task failure. Sources
and input files remained unchanged; 224 archived artifacts were hash-verified.

Because that teacher check did not succeed, the prepared 16-label/four-round
continuation was not launched. That separate vision-student lineage stopped at four labels and 400
updates. No new student result, handoff qualification or long-run authorization
was produced. The optional audited restart path now preserves replay, optimizer
and RNG state across a changed serving endpoint, and records batch fit before
and after updates; these capabilities passed unit tests but were not exercised
in new actual-PEAR student training here.

The B200 was terminated before its 20-minute deadline. All five task GPU sessions
were confirmed closed at that pilot closeout. Nonoverlapping provider reports then totaled $6.33111271 at
closeout; these can lag and are not a finalized invoice. Conservative task
reservations at that stage were $18.95 under the $20 ceiling; the reconciled
current figure is recorded above. See the
[public pilot summary](assets/pear-one-transition-pilot-summary.json).

<a id="latest-bounded-pear-repair-test"></a>

## Earlier four-state distributional OPD test

**The four-state fitting test completed; the student still failed the native
task. No long run was started.** At this test's closeout, all its cloud GPU
sessions had been stopped. Its closed-hour Modal usage report totals
**$4.94795602**; the provider's final invoice is not independently verified.
Conservative task reservations including
the final session total $18.95 against the user's $20 ceiling.

The teacher was `mit-han-lab/Qwen3.8-27B-PEAR`, BF16, revision
`65176e435e5fa80a059ebfafaf8215e6ad00a83e`, served by vLLM 0.28.0 with
Transformers 5.10.4 on one bounded B200 session. The student used the frozen
256,484,928-parameter SmolVLM encoder and a 569,408-parameter action head. Its
4,254 inputs contain previous/current semantic, spatial RGB and proprioception
features, plus the confirmed previous action and validity mask. No privileged
object pose or scripted teacher was used.

Collection used native `libero_object` task 1 (cream cheese into basket), TRAIN
start 0, one-transition context, upstream unbounded macro-action semantics,
medium reasoning, temperature 1, top-p .95 and K=2. Every sampled student action
completed before PEAR labeled the immutable pre-action observation. All eight
raw HTTP action samples were retained. Four labels were followed by 400 Adam
updates at 3e-4, fixed covariance, and batch size 16. There was no teacher-action
warm start, automatic continuation, or held-out data use.

| Measurement | Initial student | After 400 updates |
| --- | ---: | ---: |
| NLL on the same four training states, all K samples | −17.0163 | −19.0056 |
| X absolute error against all eight samples | 6.00 cm | 0.75 cm |
| Y absolute error against all eight samples | 4.44 cm | 0.81 cm |
| Z absolute error against all eight samples | 0.625 cm | 0.625 cm |
| Mean per-axis translation error | 3.69 cm | 0.73 cm |
| Separate frozen student-only TRAIN0 success | 0/1 | 0/1 |
| Evaluation native steps | 280 | 280 |
| Evaluation teacher queries / optimizer updates | 0 / 0 | 0 / 0 |

Lower NLL indicates improved sample-density fitting at unchanged covariance;
it is not a measured KL to the teacher or a generalization result. All 400
gradients were finite; 18 updates were clipped (minimum factor .284), and the
last 100 were unclipped. Gripper gradients remained nonzero. The strict replay
audit verified raw image/request/response hashes and all response-to-target
derivations. The full regression suite passed: **1,224 passed, 3 skipped**.

The trained robot reproduced the first approach command, then continued similar
motions without completing a grasp. The diagnostic labels cover one episode's
first 16 native steps: **0 CLOSE, 6 HOLD, 2 OPEN samples; no lift command**.
This is insufficient evidence for a grasp/lift/place policy. The first hidden
Tanh layer also became strongly saturated (94–98% of units on these four rows);
the observed fitting gain does not establish useful behavior on new states or
explain that saturation's causal effect. These are remaining experimental
questions, not grounds to launch more iterations on the same four states.

Teacher qualification remains unresolved. The earlier full-history xhigh
reference solved one start in 113 native steps. A graph-served xhigh attempt
then exhausted its 8,192-token completion limit without an executable action.
After repairing a broken-pipe transport failure, the final medium reference
executed 19 valid raw commands and failed at the complete 280-step horizon.
That failure was retained; its failed 3/3 qualification was never reclassified
as a pass. The four-label run was explicitly a separate, unqualified optimizer
diagnostic, and all long-run visual/native/handoff gates remain intact.

Artifacts: [fitting figure](assets/pear-v5-400-fit.png),
[failed frozen-student video](assets/pear-v5-400-student-failed.mp4),
[earlier teacher-only success](assets/pear-bf16-teacher-success.mp4).
Full local evidence is under `runs/pear-vision-repair-20261130/`, including
`student-gradient-probe-analysis.json`, `student-gradient-feature-audit/summary.json`,
the three immutable probe/evaluation directories, and scoped Modal receipts.

## Evidence required before a longer PEAR run

A short integration run and a successful teacher demonstration are insufficient
by themselves. Acceptance must bind the same task, PEAR checkpoint and effective
request protocol, student encoder/schema, calibration, source, and frozen student
checkpoint to the following evidence:

- Real PEAR requests with all K ≥ 2 action samples, immutable pre-action camera
  images/proprioception, actual student execution traces, and raw replay hashes.
  Student collection uses no teacher actions, privileged object poses, or
  numerical-teacher targets. A history-aware label may use only the confirmed
  prior transition; it cannot use the student action being labeled.
- Episode-disjoint conditioning evidence from those labels, with at least three
  reserved episodes and no normalization fitting on held-out observations. The
  gate requires a positive lower confidence bound for camera-only permutation
  NLL gain and for improvement over a separately fitted, matched-budget
  proprioception-only control, plus physical arm errors and gripper confusion.
  Control weights, feature fill means and the original student checkpoint are
  saved and verified. These tests do not substitute for native task success.
- Independent full-native-horizon PEAR-only, frozen-student-only and initial
  untrained-student pilots on five predeclared distinct training starts each.
  PEAR and the trained student must each succeed on at least four starts, and
  the trained student must exceed the initial student's successes. No aborted
  episodes are permitted. Student-only evaluation must have zero
  teacher calls/actions. Report all starts and failures; preserve validation and
  final-test starts until the candidate and protocol are fixed.
- Separate handoff qualification and execution evidence after student competence;
  assisted success or an injected-risk switch is not student-only success.

These are long-run qualification requirements, not demonstrated results or a
precise success-rate estimate. A 16-label bounded diagnostic alone cannot
establish them. The repaired gate verifies v5 transition conditioning and raw
request/response-to-target provenance. Continuation v2 also binds the per-label
HTTP evidence and original camera images; legacy v1 artifacts remain readable
but cannot qualify or resume the corrected experiment.

## Code audit, November 30

The audit fixed silent target broadcasting in sampled likelihood training,
undefined zero-probability categorical KL terms, and cancellation that could
erase small action variances. It also fixed malformed uncertainty coercion,
handoff bypasses in robot recording, incorrect completion accounting at a
macro-action cap, repeated runtime episode IDs, and missing implementation
dependencies in the preflight source binding. Recording now checks encoder
compatibility and policy-version consistency; student-only recording no longer
requires a handoff controller or replay. The older mixed-policy robot collector
is explicitly rejected; pure OPD collection and separate handoff evaluation
remain the supported path. Nonfinite training settings fail before startup.

The three native LIBERO integration checks passed on the local Mac: persistent
and replayed motion agree, the native horizon terminates correctly, and physical
open/close/hold semantics agree with the action codec. Numerical, provenance,
recording and handoff regression tests also pass. These checks made no PEAR
queries and performed no robotics training updates. Existing frozen experiment
bundles were not modified or launched.

Task learning remains unproven. The previous full-placement teacher failures
are not explained away by these fixes. A reliable teacher on the simpler task
suite and a bounded student-learning result are still required before another
long run. The history-aware teacher also receives information absent from the
original current-only student. The repaired v5 candidate receives the same
confirmed prior transition as its one-transition teacher; the full-history
teacher reference remains a separate comparison. The
sampled PEAR objective is documented as density fitting from action samples,
not access to an exact teacher action density or a measured KL.

## Historical learning diagnosis, November 30

**The student is not yet task-capable. No new long run is authorized.** The
original remote experiment failed at 2:50:09 PM Eastern during its deferred
teacher baseline: `ValueError: Teacher generation did not finish normally`.
Its completed training remains 1,200 updates and 384 labeled states, with final
student validation at 0/30 successes. Final teacher and handoff evaluations
were not completed.

The next local optimizer diagnosis found that shrinking learned Gaussian
variances produced very large arm gradients; global clipping then suppressed
the gripper gradients. An explicit fixed-covariance annealing diagnostic,
zero arm-mean initialization, the categorical gripper, and feature
standardization now fit a small set of real teacher distributions accurately.
This retains every teacher sample and the joint distributional objective.

A single candidate trained for 4,000 offline updates on 289 archived
student-visited states was evaluated once on 63 reserved states from seven
episodes. Its observation-conditioning gain is 52.85 NLL units, with paired
episode-bootstrap 95% interval [33.55, 70.30]. However, translation RMSE is
1.17 cm on fitting states and 5.84 cm on held-out states. The candidate is
`runs/diagnostic-20261130/fixed-candidate-oldfeatures-v1/candidate.pt`.

Its real student-only simulator checks finished at 3:55:10 PM Eastern. Both
deterministic and sampled policies failed training trial 0 at the full
220-native-step horizon, using 18 and 37 macro actions respectively. These
checks made zero teacher queries and zero optimizer updates. Their traces,
original camera images, and videos are in
`runs/diagnostic-20261130/fixed-candidate-robot-eval-v1`.

The old replay also lacks crucial grasp-transition supervision: all three
teacher CLOSE samples occur with the gripper already nearly closed
(0.1–0.4 cm measured width); none starts from an open gripper. Only 16 of 704
teacher actions descend more than 5 cm, and 523 have exactly zero vertical
motion. Both new rollouts never close the gripper. More offline fitting cannot
create the missing labels.

The visual audit found that both camera images reach the VLM correctly, but
its pooled last-token feature poorly exposes object position. A camera RGB
spatial feature branch is implemented as an explicit opt-in schema. It has
not yet been trained or established as a successful robot policy. Old replay
did not preserve raw images, so it cannot be honestly re-encoded with that
branch. New bounded diagnostics preserve lossless images, exact pre-action
context, and all teacher samples; they execute only student actions during
collection and never generate a long-run approval report.

The failed student also exposed a representation discontinuity. With identical
images and all other state fields, changing roll from -3.14 to +3.14 radians
(a physical difference of about 0.00319 radians) changed one deterministic
action by 17.41 cm. The text-embedding path alone reproduced that switch.
The opt-in continuous v4 encoder removes numeric state from the VLM prompt and
appends XYZ, sine/cosine orientation, measured width, and the native gripper
command. With spatial RGB16, it has 2,123 features. Actual CPU checks show the
semantic/pixel prefix is exactly unchanged by angle wrapping; only the small
physical pose difference remains. Legacy encoding is retained for inspection
but rejected by the long-run preflight.

Another measured issue was reset-only feature calibration. On 55 saved robot
states, calibrating on a duplicated single reset saturated 39.91% of first-layer
Tanh units; ten distinct training resets reduced this to 5.51%. Using the known
pixel and proprioceptive scales with those ten resets reduced it to zero in
this diagnostic. These are activation measurements, not learned task results.
The evidence uses the explicitly labeled transitional 2,122D v3 features;
v4 adds the separately verified native command feature.
The corrected calibration now uses all ten training resets, estimates statistics
only for semantic features, and preserves known physical scales for pixels and
proprioception. Checkpoints retain that calibration provenance. These changes
have not yet produced a successful student policy.

After remote access was restored, the maximum-12-action teacher-only diagnostic
was retrieved and its archive checksum verified. It stopped at its diagnostic
cap after 79 native steps, with no success, no abort, and zero training updates.
The teacher approached the bowl, descended, closed around it, and then issued
five consecutive close commands while the measured gap remained about 5.5–5.7 cm.
Its stateless responses repeatedly treated that gap as if no close had occurred.

A single same-observation memory probe preserved the original two images,
sampling fields, and task prompt, adding only four verified executed
transitions. Both original samples were CLOSE with no arm motion; both new
samples requested a 15 cm lift with HOLD (one also translated horizontally).
This is one stochastic context comparison and does not establish task success.
A separate same-observation probe added only the current native gripper command
and its control semantics. Both samples still requested CLOSE; one also descended
1 cm. Merely exposing current actuator intent did not reproduce the history
probe's lift on this observation.
A bounded teacher-only evaluation with the same execution-history addition
started at approximately 4:21 PM Eastern, on training trial 0, with a maximum
of 24 macro actions. It finished at 4:42:53 PM Eastern with **0/1 success**:
17 teacher actions, the full 220-native-step horizon, no abort or truncation,
unchanged source, and zero training updates. The complete downloaded archive
and all observation-image checksums were verified.

The images establish that the target bowl never moved. The teacher closed empty
fingers near the ramekin and repeatedly inferred a grasp from a nearly zero
finger gap. One requested descent was clipped from 24.5 to 20 cm, leaving the
gripper higher than intended, but horizontal alignment was also wrong. All
responses completed normally. History removes one loop but does not establish a
competent teacher. A one-request, same-image/state probe now varies only the
teacher's reasoning effort from its inherited low setting to medium; no robot
actions or student training occur in these probes. Medium reasoning produced one
recovery action and one incorrect transport action. The model rejects `high`;
its supported stronger setting is `xhigh`. Both xhigh samples exhausted a 4,096
token budget without an action. At 6,000 tokens both completed normally and
chose OPEN plus horizontal repositioning toward the still-ungrasped bowl.
These are same-state stochastic probes, not successful task evaluations.

A paired native-simulator counterfactual reproduced all six archived sensor
poses and native counts exactly. Two identical resets replayed the first five
selected actions, changing only the descent from -20 to -24.5 cm in one branch.
Neither branch moved the target bowl during the lift; the deeper descent
contacted the ramekin instead. Clipping is a real controller-contract mismatch,
but correcting that distance alone does not fix the failed grasp. This test used
zero teacher queries or student updates. Privileged object poses are restricted
to `action-clipping-paired-v1/diagnostic-only` and never enter learner inputs or
supervision.

Production now supports explicit `teacher_reasoning_effort` and an optional
task-independent controller-contract prompt. The contract states actual clipping,
gripper sign/HOLD semantics, and that motion completion/finger gap do not prove
a grasp. Both new PEAR configs enable it; legacy requests remain inspectable.
The 4090 teacher server successfully restarted with a 10,240-token context and
the same weights and GPU allocation. Its reported cache supports 11,776 tokens.
A fresh teacher-only trial started at approximately 5:12 PM Eastern with xhigh,
6,000 response tokens, history4, and the explicit controller contract. It aborted
at 5:28:28 PM Eastern after **five requests, four executed actions, and 46 native
steps**, with no success and zero student updates. On request five, sample 0
completed a CLOSE action in 1,074 tokens; sample 1 exhausted 6,000 tokens. The
whole two-sample response was rejected, so neither action from that request ran.
The original evidence is preserved in
`runs/diagnostic-20261130/teacher-xhigh-contract-01-remote`.

A paired medium-reasoning probe on that same saved observation completed both
samples normally; both requested CLOSE with no arm motion. It made one teacher
request, no robot moves, and zero student updates. Completing the response did
not establish a grasp. A separate native diagnostic exactly reproduced all five
archived sensor states through the four approach actions, executed the recorded
CLOSE, and then applied a **scripted +20 cm HOLD lift**. No object moved during
either close or lift: every recorded object-position delta was zero. The native
diagnostic made zero new teacher requests, labels, or student updates. The
scripted lift is a grasp measurement, not a teacher-selected action or a task
success. Evidence is in `teacher-medium-contract-turn004-01/summary.json` and
`teacher-close-native-v1/report.json` under `runs/diagnostic-20261130`; privileged
object measurements remain in the latter's `diagnostic-only/physics.json`.

Teacher control now has a separate `act()` API that requests exactly one sample
from the same configured distribution. Teacher-only evaluation, control rollouts,
and handoff use it; the control diagnostic records effective `n=1` parameters.
A truncated or malformed action still fails without retrying or selecting a
different sample. `label()` remains a complete K-sample target with K >= 2, and
`teacher_samples` remains 2. Pure OPD collection and paired-probe defaults are
unchanged. Teacher-owned training collection still makes one K-sample label
request, executes one selected sample, and retains all K samples for learning.
The control fix removes an unnecessary failure from an unused completion; it
does not repair the demonstrated missed grasp or establish teacher competence.
No corrected online student run or new long run has started, and these latest
probes added zero student optimizer updates.

The runtime audit found no version or architecture mismatch. Installed vLLM
0.28.0, Transformers 5.10.4, and Torch 2.13.0 match PEAR's official deployment
environment in `external/pear/scripts/install/server/constraints.in`; its newer
training environment is separate. Qwen3.8 intentionally declares
`Qwen3_5ForConditionalGeneration` and uses `Qwen3VLProcessor`. The full vision
tower is loaded and has no quantized layers. A CPU-only check of the archived
turn-5 image pair preserved both 512-by-512 images and their camera order,
producing 256 visual tokens per camera. The server's 262,144-pixel cap and the
checkpoint's default produced bitwise-identical pixels and token IDs for these
images. Camera/frame and preprocessing audits have not found an adapter
mismatch; the teacher's interpretation of the visible gripping point remains
a separate question.

The 4090 uses Marlin weight-only NVFP4 and CUTLASS FP8 kernels; PEAR's specialized
deployment kernels target Blackwell GPUs. A bounded numerical check tested one
complete checkpoint layer, `layers.0.mlp.down_proj` (5,120 by 17,408), against an
independently decoded CPU float64 reference. With four fixed BF16 inputs,
Marlin's relative L2 error was 0.166517%, matching the BF16-output-rounding
baseline; maximum absolute error was 0.0150469 in layer-output units. The check
used 132.8 MiB of tensor memory and finished in 2.77 seconds. It ran during a
coordinated server-free window, made no teacher requests or robot actions, and
exited before the server restarted. This rules out a gross packing/scaling
fault for that layer, not whole-model numerical equivalence or adequate teacher
quality. Tensor, scale, input, and kernel-source hashes are in the
[numerical report](../runs/vlm-signal/marlin-one-layer/marlin-one-layer-gpu-check-v2.json).

A robot-only calibration probe clarified that the wrist camera's projected TCP
is approximately pixel (256, 427), rather than the image center, and supplied
the robot's contact-pad references and heights above the known table plane.
The calibration uses robot/camera geometry and robot joint state, with no target
object coordinates or action recommendations. Some joint values came from a
local native reproduction, so it remains diagnostic evidence rather than a
validated deployment sensor path. Appending only this calibration to the saved
medium-reasoning request left both sampled actions unchanged: CLOSE with no arm
motion. The one request executed no actions and produced no training labels or
updates. Clarifying the geometry did not fix the requested action. See the
[calibration comparison](../runs/diagnostic-20261130/teacher-calibration-turn004-01/comparison.json)
and `geometry-input-audit-v1/diagnostic-only/robot-calibration.json`.

The server subsequently restarted with the image-per-request limit increased
from two to four, allowing one previous camera pair alongside the current pair.
That was the only serving-setting change: the same weights, 10,240-token
context, BF16 KV cache, and reported 11,776-token cache capacity remain in use.
No FP8 KV-cache experiment was run.

A separate saved-observation pair compared current-only input with one complete
previous observation and its selected assistant response, including prior
images and reasoning. Both branches omitted the four-turn execution ledger and
retained the controller contract. Both used one sample, medium reasoning,
temperature 0.7, and a 5,000-token response budget. Current-only requested XYZ
changes of [-2, -1, -4] cm; one-prior-turn requested [0, 0, -3] cm. Both used
HOLD and completed normally. These were two teacher requests with **zero
executed actions, simulator steps, or student updates**. One stochastic sample
per branch cannot establish a causal history benefit, a grasp, or task success.
The [pair summary](../runs/diagnostic-20261130/teacher-history-pair-v1/result/summary.json)
and its prepared manifest retain the requests, image hashes, and token counts.
Both bounded native branches are now complete. The current-only branch made
three fresh requests and executed four actions after the reproduced approach,
ending at native step 66 with three repeated CLOSE commands, no selected lift,
and no task success. The one-prior branch, retaining the previous images and
selected response including reasoning, made three fresh requests and executed
four actions, ending at native step 80. Its teacher-selected 15 cm lift raised
the intended bowl **14.7126 cm**; the other objects did not move. This establishes
an actual grasp and lift on that branch, not placement or full-task competence.
The branches diverged in their first action, so later scene differences prevent
isolating memory alone. See the [current-only report](../runs/diagnostic-20261130/current-only-native-v1/report.json)
and [one-prior grasp findings](../runs/diagnostic-20261130/one-prior-native-v1/diagnostic-only/findings.json).
Object measurements remain diagnostic-only and never enter teacher requests or
student labels.

The subsequent [placement continuation](../runs/diagnostic-20261130/one-prior-placement-v1/report.json)
exactly reproduced the eight previously executed actions, then made six fresh
requests and executed six teacher actions. At native step **174**, the bowl was
still held: no OPEN command had been issued and the native success flag remained
false. The six-action budget ended before release. This was a continuation of an
observed grasp, not a fresh full-policy evaluation. A final bounded attempt
reproduced all **15 saved robot states through 14 actions** exactly, but its SSH
connection failed during the mandatory CPU token-count check. It stopped before
any new teacher POST or action: **0 fresh requests, 0 new actions**, simulator
exit code 0, and unchanged evidence. The failure and replay are preserved in
the [final-attempt report](../runs/diagnostic-20261130/one-prior-final-v1/report.json)
and [token-counter error](../runs/diagnostic-20261130/one-prior-final-v1/new-action-000/cpu-tokenizer-process.json).

A separately transferred continuation then ran directly on the Ubuntu PC. All
15 replayed robot-state/native-count comparisons passed, followed by four fresh
teacher requests and four confirmed, unclipped actions. It stopped at native
step **218** because of the four-action cap, not the 220-step native horizon.
It issued **zero OPEN commands** and task success remained false. The first
new move increased target-to-plate XY separation from **4.017 to 11.439 cm**;
the plate moved **9.702 cm in XY** over the segment. The final action descended
3 cm and closed again. Recorded reasoning mixed camera-frame interpretations
and later rejected the previously observed rim grasp; the exact body causing
the plate displacement is not established. The
[execution audit](../runs/diagnostic-20261130/portable-final-result-analysis-v1/verified-findings.json)
verified source hashes, original context, token parity, and confirmed actions;
the [failure analysis](../runs/diagnostic-20261130/portable-final-result-analysis-v1/causal-report.json)
keeps object measurements separate from all policy inputs. Valid request and
execution records did not produce competent placement. This remains one
mixed-protocol diagnostic trajectory, with zero training updates, not a fresh
teacher qualification.

A separate controlled probe removed prior teacher reasoning entirely. At the
same archived post-close state, current-only input produced two CLOSE samples
(one also descended 0.5 cm); adding only the preceding original camera pair,
state, and canonical JSON of the actually executed action produced two
LIFT+HOLD samples, at +10 cm and +8 cm. Both requests used K=2, temperature 0.7,
medium reasoning, the same controller contract, and a 5,000-token output budget.
All four samples finished normally; CPU/server prompt counts matched at 1,141
and 1,966 tokens, and evidence hashes were unchanged. This
[action-only history comparison](../runs/diagnostic-20261130/action-only-history-probe-v1/result/summary.json)
executed **zero actions** and created **zero training labels or updates**. It
shows a difference at one teacher-visited state, not a success rate or a learned
student result.

The frozen CPU counter has now run successfully on the actual PC interpreter
and pinned tokenizer/processor assets. For the exact two-camera and four-camera
requests, [medium/5,000-token validation](../runs/diagnostic-20261130/opd-results-1836/cpu-counter-portable-v1/results/summary.json)
measured **1,141 and 1,966 prompt tokens**. The
[xhigh/8,000-token validation](../runs/diagnostic-20261130/cpu-reasoning-budget-remote-v1/results/summary.json)
measured **1,179 and 2,004**, confirming the 38-token effort-dependent increase.
The four-camera xhigh example uses 10,004 of the declared 10,240-token budget,
leaving **236 tokens**. Both checks preserved source/request hashes and made
zero generation requests, robot actions, or updates. Every subsequent request
still needs its own exact count and must stop before HTTP if the context budget
is exceeded; these two examples do not justify trimming, retries, or a universal
fit claim. A fresh teacher-only xhigh trial using one actual prior transition
without prior reasoning is the next planned check. No result or success from
that trial is claimed here, and stronger reasoning is not a demonstrated fix
for the placement failure.

All of these teacher diagnostics added **zero student optimizer updates**.
No fresh full-horizon teacher qualification, successful student pilot, or
completed handoff evaluation has been established. Student training and the
long-run gate remain blocked.

Evidence includes `fixed-candidate-failure-analysis-v1/failure-analysis.json`,
`replay-coverage-v1.json`, the checksum-verified `teacher-current-01-remote`
archive under `runs/diagnostic-20261130`, and `runs/vlm-signal` reports.
The full history-aware teacher archive is `teacher-history-current-01-remote`,
with a causal trace in `teacher-history-current-01-analysis/report.json`.
The frozen-source full suite passed **616 tests**, with three opt-in simulator
tests skipped. Ruff passed for all source, scripts, and tests. Logs are
`runs/diagnostic-20261130/full-test-n1-act.log` and `full-ruff-n1-act.log`.

An earlier corrected isolated diagnostic source was transferred to Ubuntu and all 47
source files plus its configuration verified by checksum. That unrun bounded configuration uses continuous v4,
RGB16, fixed physical calibration, a categorical gripper, fixed covariance
annealing, and four actual executed history turns for the teacher. A prospective
16-label pilot would update after each student action (100 updates per label,
1,600 total), then evaluate sampled and deterministic policies for the full
native horizon. This is a learning diagnostic, not an expectation of success
from 32 teacher action samples. That bundle has not run and its four-turn teacher
protocol has not qualified; it is not a launch-ready consequence of the newer
one-prior grasp result.
The existing diagnostic's `--checkpoint` is explicitly weights-only: it does
not restore replay or Adam and must not be described as cumulative continuation.
The separate `--continue-from RUN_DIR` interface now restores verified replay,
weights, Adam moments and update count, fixed normalization, and training RNG
state. It starts a fresh physics episode and uses a fresh run namespace/output
directory. Continuation requires matching configuration, teacher protocol, and
source hashes, plus the complete verified parent archive chain; incomplete or
faulted parents are rejected. Each explicitly requested continuation permits at
most 16 new labels and 1,600 updates, with lineage limits of 64 labels and 6,400
updates. Segment counters and cumulative counters are separate. Tests cover
exact next-action/update equivalence, no calibration refit or covariance reheat,
and evaluation that does not perturb the training RNG. This is implemented and
locally validated, not evidence of a completed robot continuation or permission
for a long run.

The real Ubuntu initialization path also passed: 2,123 features, ten unique
training reset observations, the expected fixed physical calibration metadata,
and all finite model tensors. This check executed zero actions, queried no
teacher, and made zero optimizer updates. Its report is
`runs/diagnostic-20261130/v4-initialization-check-01.json`.

At this historical stage, the gate required three training starts and one
success per actor. That earlier threshold has been superseded: the current
requirements above demand five distinct starts, at least four successes each
for teacher and trained student, strict improvement over the initial student,
and no aborts, alongside exact source/configuration/checkpoint binding and
held-out conditioning evidence.

## Earlier verified state and rerun block, November 30

At **2:34:20 PM Eastern on November 30, 2026**, the original Ubuntu run had
completed **1,200 optimizer updates and 384 labeled states**. Independent reading
of its last iteration record confirmed all 30 final-iteration student validation
episodes completed with **0/30 successes**, zero aborts, zero teacher queries,
and 540 student macro moves. Mean episode duration was 72.10 seconds.
The original process entered its deferred 30-episode teacher baseline at
2:33:25 PM; no teacher episode result was yet reported. Final
student/teacher/handoff test evaluations remain pending. These live records are
newer than the local diagnostic checkpoint, which contains completed iteration
11, 1,100 updates, and 352 states. No new run has been started.

The audit found a concrete gripper representation bug. PEAR's native controller
interprets a negative width command as fully close, a positive command as fully
open, and **exact zero as hold**. The downloaded checkpoint's 704 teacher samples
contain 3 close, 577 hold, and 124 open commands. Its deterministic student closes
on all 352 replay observations, including all 264 states whose two teacher
samples both say hold. The continuous Gaussian gripper cannot assign probability
mass to exact hold. XYZ commands are nearly constant across observations, and
74.6% of first-layer Tanh activations are saturated. These findings explain
specific failures in the existing learner; they do not establish teacher task
competence.

The corrected local source uses a hybrid action distribution with an exact
close/hold/open categorical gripper, fitted feature standardization, and a
normalized arm standard-deviation floor of 0.001. Checkpoints and exports use the
same action rule and normalization. Three real native-simulator checks passed
in 29.23 seconds, including measured open, close, and hold behavior. The full
local suite passed 226 tests, with three opt-in simulator tests skipped there
and then passed separately. Ruff and launcher shell syntax checks also passed.
This validates
the control contract, not a learned policy's ability to solve the task.

The corrected offline candidate is **not ready for another long run**. In the
final source-bound diagnostic, all 63 held-out observations produce hold commands. XYZ RMSE
against the nearest sampled teacher action is 4.23 cm. The paired episode
bootstrap 95% interval for the conditioning benefit across seven held-out
episodes is [-2.0214, 3.9225] NLL units, crossing zero. The actual
`validate_candidate_evidence` call rejected the candidate for this reason;
source hashes matched before and after the diagnostic. These are offline results;
no successful robot pilot or passing preflight evidence has been produced.

Both `experiment.run` and the longer-run launcher now require a verified
preflight manifest tied to exact configuration, source, and candidate checkpoint
hashes. The gate requires measured native controller behavior, positive
held-out observation-conditioning evidence, and independent full-horizon teacher
and student pilots on at least three unique training trials each, with at least
one success for each actor and no aborted episodes. Validation/test trials cannot
be used for these pilots. A new long run stays blocked until those checks pass.
The existing remote run has not been replaced or restarted by these local fixes.
Future runs initialized from an offline candidate record inherited training
and source-checkpoint provenance separately from new-run counters; their baseline
is explicitly named `initial_student`, not `untrained_student`.

An independent adapter review found no additional camera, coordinate-frame,
unit, or action-parser mismatch. The deployed teacher does differ from upstream
PEAR evaluation: it receives only the current observation, uses low reasoning
with an 8,192-token context and two-image limit, and uses a different sampling
configuration. These differences are not proven causes of the failed policy.
The small number of close labels may also reflect the failed student's visited
states. Teacher-only closed-loop success under the exact intended deployment
must be demonstrated before further training; published PEAR success rates do
not validate this adapter automatically.

Evidence is retained under `runs/diagnostic-20261130`, including
`action-diagnostics.json`, `learning-diagnostics.json`, `collection_coverage.json`,
and `conditioning-final-v2/{report,conditioning,gate-result}.json`. The final
candidate records 1,200 offline updates on 289 fit observations, 63 held-out
observations, and zero new teacher queries or simulator steps. See the
[longer experiment record](long-robotics-run.md) for the gated launch interface.

## Earlier afternoon training check, November 30

At 1:55:52 PM Eastern on November 30, 2026, experiment PID 1067765 and its
sleep-inhibitor wrapper PID 1067763 were alive after 14 hours, 19 minutes, and
19 seconds. The progress record, last updated at 1:54:41 PM, showed
`collection_started` in iteration 12, with **1,100 completed optimizer updates
and 382 labeled states**. This final training iteration had completed 30 of its
32 new labels, with one label request pending.

Independent checkpoint inspection then confirmed completed iteration 11,
1,100 updates, and 352 saved labeled states; the minimum and maximum optimizer
step counters were both 1,100. The live label count includes iteration-12 work
beyond that checkpoint.

Iteration 11 validation completed all 30 episodes with **0/30 successes**, zero
aborts, zero teacher queries, and 524 student macro moves. Mean episode time was
69.9087136 seconds. The full teacher baseline, handoff qualification, and final
student/teacher/handoff evaluations remain pending; no final evaluation JSON
files existed at this check. Training progress does not establish task-learning
success. The running job was not changed.

## Morning training check, November 30

At 8:43:41 AM Eastern on November 30, 2026, the latest remote progress record
(updated at 8:43:00 AM) showed iteration 8 collecting data, with **700 completed
optimizer updates and 255 labeled states**. It had collected 31 of that
iteration's 32 new labels, with one pending request. The experiment PID 1067765
and sleep-inhibitor wrapper PID 1067763 remained alive at the 8:42 AM check,
after 9 hours, 5 minutes, and 58 seconds. No errors were observed in the recent
log. The status check did not change the running job.

The saved checkpoint, modified at 8:05 AM and approximately 1.9 MB, records
iteration 7, 700 updates, and 224 labeled states. Independent inspection verified
that all optimizer step counters equal 700. The live label count includes
iteration-8 work beyond that saved checkpoint.

Iteration 7 used 32 student macro moves, zero teacher moves, and 32 teacher label
queries during collection, which took 2,571.434 seconds. Its unassisted validation
finished all 30 episodes: **0/30 successes**, zero aborts, zero teacher queries,
and 501 student macro moves. Mean episode time was 67.05678 seconds. Training
was progressing, but these results did not establish task-learning success.
The deferred teacher baseline and final student/teacher/handoff test evaluations
were pending. See the [longer experiment record](long-robotics-run.md).

## GPU teacher setup, November 29

The official PEAR NVFP4 checkpoint finished downloading to the Ubuntu RTX 4090
machine. A CUDA computation check passed. GPU-only loading exceeded VRAM during
Marlin conversion; 6 GiB of CPU weight offload allowed loading to finish, reporting
13.74 GiB of GPU model memory. After configuring the isolated CUDA toolkit and
native stochastic sampler, the vLLM server started and returned its model ID.
The first real robot-camera request returned two valid sampled actions. A
reversible, guarded Marlin conversion-memory fix then allowed the model to run
entirely on the GPU at approximately 31 tokens/second rather than 1.8. The first
GPU-only probe returned exactly the same sampled messages and token usage as the
offloaded probe. The fix passed 90 exact GPU comparisons and reduced temporary
allocation in a representative test from 100 MiB to about 2.25 MiB.

The restarted integration run completed at 10:21 PM Eastern on November 29.
It collected four states reached by student actions, queried two PEAR action
samples per state, and completed 20 optimizer updates to the 99,004-parameter
action head. The 256M VLM encoder remained frozen. All four replay entries record
student behavior, and checkpoint optimizer states independently confirm step 20.
Checkpoint weights are finite. Evaluation and native robot-camera checkpoint
playback also completed.

The run is stored under `runs/robot-opd-4090-fast-smoke`. Student, teacher, and
handoff each had zero successes in one deliberately truncated two-step test
episode. Those numbers are integration diagnostics, not a valid estimate of
task-solving performance. Each run writes `progress.json` with its actual stage,
label count, completed optimizer updates, and timestamp.

## Executed robot check

[Camera video: agentview and wrist](assets/libero-scripted-check.mp4)

![Franka lifting the bowl in LIBERO](assets/libero-lift.png)

- Environment: `libero_spatial`, task 0, trial 0.
- Task: pick up the black bowl between the plate and ramekin and place it on the plate.
- Execution: 79 native physics/control steps, 6 macro commands.
- Outcome: LIBERO's success predicate returned true when the bowl contacted the plate.
- Recording: 80 native camera frames, 20 fps, 1024x512, four seconds.
- Controller: **scripted privileged-state waypoints using PEAR's MotionController**, not a learned VLM or PEAR teacher. This is a mechanics and recording check only. The first center-grasp and high rim-grasp attempts missed; lowering the rim grasp produced the successful check shown here.

## Executed model/integration checks

- Actual pretrained `HuggingFaceTB/SmolVLM-256M-Instruct` loaded on Apple MPS.
- Both real robot camera images plus instruction and measured robot state produce finite 583-dimensional student features.
- Changing the task instruction changes the embedding; the language input is not discarded.
- One action-head optimizer step with synthetic distribution targets passes. This validates the gradient path only and uses no PEAR supervision.
- One measured encoder forward pass took about 1.73 seconds on this Mac. This is not a latency distribution or edge performance guarantee.
- A real MuJoCo integration test confirms a 2 cm upward macro command moves the arm and that persistent and replay backends agree within 0.2 units of the reported centimeter/radian state.

## Not yet established

The original run completed 1,200 action-head optimizer updates and final-iteration
validation with zero successes in 30 episodes, then failed during its teacher baseline.
The downloaded 1,100-update checkpoint also had zero successes in 30 episodes. Trained task success,
teacher task competence, final held-out test results, and useful handoff
performance remain unestablished. The corrected candidate has not passed the
new rerun gate. Compute scheduling is excluded as requested.

## Longer run launch, November 29

The user authorized the longer run and full-length robotics/handoff evaluation.
The [prepared experiment](long-robotics-run.md) targets 384 labeled states and
1,200 updates, with thirty validation starts and ten final test starts. Its
simulator cap covers LIBERO Spatial's complete 220-native-step horizon.
The launch-version implementation passed 151 unit/integration tests plus both
then-available opt-in real LIBERO checks, including native horizon termination.

The full 206,592-byte source archive was transferred through Magic Wormhole,
verified against its SHA-256 on the Ubuntu PC, and extracted after backing up
the existing source. The pinned LIBERO/Mesa installer completed its real
initial-observation check with two 512-by-512 camera views. The teacher endpoint
was healthy and returned `pear-27b-nvfp4-550e58fc-low`. Tailscale was disabled
without joining a tailnet.

At approximately 11:36 PM Eastern, the detached longer-run launcher started
under `systemd-inhibit` with PID 1067763, confirmed in
`runs/robotics-4090-long.pid`. The launcher requests sleep inhibition and can
continue independently of the AnyDesk connection. Its log is
`runs/robotics-4090-long.log`.

Runtime setup completed. The CPU learner check confirmed finite 583-dimensional
features, two real camera views, and actual robot motion; one encoder call took
3.559 seconds. This is a setup measurement, not an evaluation result. The system
inhibitor list also confirmed the OPD sleep block for PID 1067763.

The experiment, PID 1067765, entered its 30-episode untrained-student baseline at
11:40:17 PM Eastern (2026-11-30T04:40:17.839032+00:00). Its first progress record
reported zero labels and zero optimizer updates. By 11:41:35 PM Eastern, three
of thirty baseline episodes had completed, each reaching the full 220-native-step
horizon, with zero successes, zero aborted episodes, and no teacher queries.
The run still had zero labels and zero optimizer updates at that launch-stage
check. OPD collection subsequently began, reaching the verified November 30
progress above. `runs/robot-opd-4090-long/progress.json` records completed work.

## Separate numerical-teacher diagnostics, November 30 evening

These preserved results use a numerical teacher and privileged simulator state.
They are infrastructure diagnostics, not PEAR supervision or vision-policy learning.
They do not satisfy the requested project or its PEAR long-run gate.

The numerical-teacher reaching policy completed:
600 updates on 128 student-visited states, 30/30 unassisted held-out validation
successes, and 10/10 final student-only test successes. No teacher action was
executed during training or student-only evaluation. Validation promoted the
frozen checkpoint through the existing handoff controller; nominal handoff
also achieved 10/10, with 19 student actions and one teacher audit action.

This reaching result uses privileged simulator state and a small MLP. Its goal
is a point above the cream-cheese object; it is a custom subtask, separate from
the full placement result below.

The V4 cream-cheese policy now also completes the **original native LIBERO
pick-and-place task**: 30/30 unassisted validation starts and 10/10 final tests,
after 3,300 updates and 704 student-state labels. Teacher validation was 29/30;
teacher-only, student-only and handoff each scored 10/10 on final starts.
Student-only used zero teacher queries. Handoff used 104 student moves and
nine teacher audit moves. The independent arm/gripper MLP has 43,792 parameters.

A separate injected-risk drill verified actual student → teacher → student
control, followed by native placement success. The trigger was an explicit
risk flag, not an observed physical failure or a calibrated uncertainty estimate.
PEAR/vision transfer and physical perturbation recovery remain unproven.

Butter's 3,900- and 4,200-update candidates achieved 18/30 and 27/30 validation
successes. Qualification rejected both and kept final test starts untouched.
The selected 4,800-update, 1,024-label checkpoint then achieved 30/30 unassisted
validation and 10/10 final student-only tests. Teacher-only and handoff also
passed 10/10; handoff used 113 student moves and ten teacher audit moves.
The validation set was reused for model selection; final starts were evaluated
only after qualification. Plate pushing remains an unqualified experiment.

[Protocol and limitations](simple-libero-baseline.md) ·
[Frozen result](assets/simple-reach-v2-evaluation-summary.json) ·
[Learned student recording](assets/simple-reach-student.mp4)

[Full pick-and-place evidence](assets/simple-cream-cheese-v4-evaluation-summary.json) ·
[Placement recording](assets/simple-cream-cheese-student.mp4) ·
[Handoff drill](assets/simple-cream-cheese-risk-handoff.json)

[Butter evaluation and selection history](assets/simple-butter-v4-evaluation-summary.json) ·
[Butter student recording](assets/simple-butter-student.mp4)
