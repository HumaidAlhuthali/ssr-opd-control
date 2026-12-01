# Interface for the compute-scheduler owner

The project has two implementation owners. This repository's OPD/handoff work
owns learning correctness, robot action authority and promotion evidence. The
separate scheduler owner chooses when to request labels, which training examples
to use, and when an update fits alongside inference. Excluding scheduler
implementation from the OPD work does **not** exclude integration support.

No compute scheduler is implemented. The experiment runner deliberately uses fixed collection budgets and fixed training update counts. It does not score samples, predict GPU completion times, prioritize a queue, or enforce inference deadlines. The async label queue is transport backpressure only.

## Current base-VLM demonstration package

The [500M package](assets/base-vlm-opd500-demo/README.txt) contains the exact
post-OPD checkpoint, fixed input normalizer, 16-state encoded training cache,
source capsule, three unassisted native videos and the four-arm comparison.
It uses SmolVLM2-500M-Video-Instruct at revision
`4cde9d208e19519c36917aa170fffc7e381aa0ad`: 507,482,304 frozen backbone
parameters plus 1,334,779 trainable head parameters. The three recorded
development successes establish a working demonstration, not promotion
evidence. The old references below are separate checkpoints.

For this package, the concrete learning interface is
`ConditionalMacroHead` in `src/ssr_opd/vlm_comparison.py`. An update computes
`equal_state_objective(head, features, targets, valid)`, calls `backward()`,
clips the gradient norm to 5 and takes one Adam step. `targets` has shape
`[states, K, 7]`; `valid` distinguishes the eight K1 demonstrations from the
eight K2 states. Never count padded targets as teacher draws. Preserve the
normalizer and encoder manifest when publishing a new head. The preserved
checkpoint also includes optimizer and RNG state for an explicit continuation.

The new small handoff interface is `MacroActionHandoff` in
`src/ssr_opd/macro_handoff.py`:

1. At a paused simulator macro boundary, the caller selects an owner with
   `select_owner("teacher", reason=...)` or `select_owner("student", reason=...)`.
2. `issue_ticket(owner, policy_id=...)` returns the immutable proposal identity
   and a copy of the exact current observation.
3. Compute that actor's command on that observation, then call
   `dispatch(ticket, raw_macro)`. The dispatcher validates ownership, checkpoint
   identity through the ticket, observation binding, expiry and single use.
4. Consume the environment's confirmed transition before requesting another
   command. Selecting another owner cancels any outstanding proposal. An
   uncertain execution failure closes the dispatcher instead of retrying.

These calls must be serialized. Physics pauses while a macro proposal is being
computed; an already executing macro cannot be interrupted. This interface
does not provide real-time control while a physical robot continues moving.
`scripts/vlm_robot_evidence.py` runs the explicit student→PEAR→student mechanism
drill and a separate CPU student-only control. The first fixed switch at macro 2
transferred authority correctly but failed the task. A subsequent fixed switch
at macro 3 succeeded: three student macros, one genuine PEAR close-gripper macro,
then four student macros, 114 native steps total. Both separate CPU controls
succeeded on the same TRAIN0 start. These are experimental conditions, not a
learned risk detector or an admission decision. The existing `HandoffController`
validation gates remain unchanged.

The same 500M checkpoint measured 51.4 ms median inference and 1.10 GB peak allocated
GPU memory in its recorded-observation 4090 profile. CPU control measured about
7.24 s per macro decision. The two single-action PEAR handoff queries took 53.12 s
and 8.53 s; raw K2 training-query timings are separately preserved in
[teacher-collection.json](assets/base-vlm-opd500-demo/teacher-collection.json).
These measurements provide workload inputs, not a concurrent GPU scheduling
guarantee. The student ran on CPU while PEAR owned the GPU in both handoff tests.

The scheduler owner can choose label timing, replay batches, update budgets
and the caller's requested actor. Labeling and control remain separate calls:
K2 PEAR samples are training targets; only a separately authorized current-state
K1 response can move the robot. Head `diagnostics()` exposes predictive action
variance and gripper entropy. Those are not calibrated failure probabilities,
epistemic uncertainty, or expected information gain. No information-gain
weighting or compute scheduling is implemented here.

The integration points are small and separate:

| Interface | Owner and contract |
|---|---|
| `Student.act(features)` | Inference: returns an action and predictive-uncertainty heuristic |
| `HandoffController.decide(signal, response)` | Handoff: authorizes one current-state action, requests teacher control, or returns a pause/stop decision |
| `Teacher.act(observation)` | Control: draws one teacher action; separate from the K-sample training label |
| `Teacher.label(observation)` | Teacher: returns full probabilities or K sampled normalized commands |
| `AsyncLabeler.submit(...)` / `drain()` | Transport: preserves request identity and original state |
| `ReplayBuffer.sample(...)` | Storage: default recent/history uniform sampling |
| `DistillationTrainer.update(batch)` | Training: exactly one optimizer step, returns its loss |
| `HandoffController.observe_validation_result(result)` | Handoff: accepts unassisted held-out evidence bound to one checkpoint and disjoint episode IDs |

An external arbiter can decide when to call `update`, whether to request another label, or which batch to supply. It must not mutate a student while another thread is using the same parameters for inference. The current runner avoids this by collecting first and updating afterward. For concurrent deployment, the scheduler owner should use model snapshots and swap only at a control boundary.

Use `decide` for dispatch; `choose` is a compatibility intent API. The current LIBERO adapter pauses physics while waiting for teacher control and rejects late or mismatched responses. This does not provide continuous control of a physical robot during teacher latency.

Maintain these invariants when integrating:

1. Label requests carry `uid`, immutable observation, `policy_version`, `behavior`, and collection iteration. Never execute a returned action against a later observation.
2. A unique labeled observation is counted once, regardless of its number of teacher samples or replay uses. Report teacher queries separately from teacher-executed moves.
3. Handoff selection does not authorize changing the training objective or silently converting mixed-control trajectories into pure on-policy data.
4. Never feed handoff-assisted success into the unassisted promotion gate.
5. Training completion must precede validation of that version. Track versions if swapping snapshots.
6. Keep train, validation, and final test starts disjoint. Scheduling decisions may use training data, not final test outcomes.

## Handoff package and readiness

| Deliverable for the scheduler owner | Current state / remaining work |
| --- | --- |
| Inference and one-update APIs above, with tests | Implemented. `DistillationTrainer.update` is one complete optimizer step, not an interruptible GPU operation. |
| Replay records with observation ID, collection policy version, behavior and target distribution | Implemented in `Example` / `ReplayBuffer`. The bounded `bootstrap_pear_opd.py` runner already counts its eight inherited PEAR demonstration states once, with cumulative labels = 8 + new unique states. A matched teacher-visited versus student-visited comparison with shared initialization and a verified ledger for both arms remains unfinished. |
| Frozen checkpoint publication and handoff validation contract | Version-bound controller and validation interfaces implemented. `scripts/scheduler_integration_example.py` demonstrates private learner/inference copies, atomic publication at a control boundary, and fresh evidence binding, with synthetic CPU concurrency tests. Actual-device concurrent deployment is not validated by this example. |
| Portable PEAR vision checkpoint and exact evaluation configuration | The separated-gripper reference below is loadable with its 2/3 TRAIN and 5/20 exact-runtime VAL record; the older K1 and OPD600 artifacts remain available. No candidate is handoff-qualified. |
| Device timing and memory profile | Recorded CPU and RTX 4090 encoder/head measurements, accelerator memory, CPU replay/update costs and observed teacher HTTP round trips are available below. Concurrent contention and observation-to-dispatch timing remain unmeasured. |
| Runnable fixed-schedule integration baseline | Collect-then-update runner exists. Deadline-aware concurrent robotics integration and an end-to-end scheduler integration example remain unfinished. |
| Evaluation contract | Compare fixed and adaptive scheduling at matched teacher-label and training-compute budgets, with handoff thresholds fixed and final test starts untouched. |

The current risk signal has a measured limitation: all **76 cached-feature
evaluations** across the warmstart and 100/200/300-update checkpoints were below
the **0.5** return threshold. This includes the actual batch100 empty-grasp close
at **0.169737**, and the final300 state with **23.5 cm** disagreement between two
PEAR targets at **0.276909**. These are cached TRAIN0/1 observations, not complete
rollout traces. The **0.75** takeover / **0.5** return thresholds operate on
an uncalibrated signal derived from predictive action variance. In
`bootstrap_pear_handoff.py`, the default diagnostic supplies unfamiliarity only
through an explicitly injected test fixture. Its optional `--natural-risk-inputs`
adapter now combines verified TRAIN feature ranges with a confirmed empty-close
sensor cue; see the [adapter contract](handoff.md#calibration-and-eventual-libero-evaluation).
No useful autonomous risk-triggered PEAR/vision handoff is qualified. The independent
checkpoint-bound validation check retained STARTUP for the parent's 11/20 result
and rejected that same evidence for all three OPD checkpoint hashes.

The bounded diagnostic's current single 20-start validation batch also cannot
establish PRIMARY promotion. With its explicitly unmeasured teacher reference of
1.0, the required lower bound is **0.85**, while even 20/20 has a 95% Wilson lower
bound of **0.8389**; promotion patience additionally requires two disjoint batches.
This limits the current diagnostic plan, not the controller's general capability.
Thresholds and validation gates remain unchanged, and an injected switch must not
be presented as evidence of natural risk detection or successful recovery.

A later [frozen500 signal trace](assets/pear-student-handoff-signal-summary.json)
re-encoded all **55 recorded observations** from TRAIN0/1/3 and reproduced every
executed action exactly. The existing `SupportMonitor` was fitted only on the
checkpoint's 25 unique training features; thresholds were unchanged. It flagged
0/8 states on successful TRAIN0, 14/30 on failed TRAIN1, and 6/17 on failed
TRAIN3. On TRAIN1, the first flag appeared at turn15/native step152, ten decisions
after the first close; the intervening measured gripper gap fell to 0.4 cm and
then 0.1 cm. On TRAIN3 it flagged turn7/native step100 during placement divergence,
then cleared for turns8–11. This supports detection of some later feature drift,
not reliable early grasp-failure detection. All 55 uncertainty scores were
**0.163763–0.337051**, below both existing thresholds. This was offline signal
recomputation, with no actual switch, teacher recovery, validation tuning or
promotion. One successful trajectory without flags does not establish a false
positive rate.

## Portable separated-gripper integration reference

The [reviewed delivery](assets/pear-opd-separated-gripper-delivery/README.txt)
contains checkpoint `8b6025a2…`, with a **1,130,560-parameter action head** and an
external frozen SmolVLM-256M encoder. The head and support files are exact copies
of the reviewed private export; the new outer
[delivery record](assets/pear-opd-separated-gripper-delivery/delivery.json)
adds its completed runtime-bound validation. The original public OPD600 package
is unchanged.

```python
from scripts.package_pear_candidate import load_candidate
from scripts.bootstrap_pear_handoff import NaturalRiskInputs

student, metadata = load_candidate(
    "docs/assets/pear-opd-separated-gripper-delivery/candidate"
)
risk = NaturalRiskInputs.from_sidecar(
    "docs/assets/pear-opd-separated-gripper-delivery/natural-risk-support",
    "docs/assets/pear-opd-separated-gripper-delivery/candidate",
)
```

Use packaging/handoff runtime commit `89bcf636…` or the publication checkout with
identical verified runtime files. The exact raw feature contract remains 4,254
dimensions with previous/current camera features, measured proprioception and
confirmed previous action. The normalizer includes fixed semantic gain 0.05.
Portable loading and support restoration perform no fitting. All 31 saved TRAIN
inputs reproduce with zero arm error and exact gripper decisions after relocation;
this artifact check is distinct from robot success.

This is an explicit separate-gripper architecture and training scope. It copies
the OPD600 body for a new gripper branch, retains mapped Adam moments and fits
only that branch for 100 ordinary NLL steps on **eight K1 plus 23 K2 states**.
The inherited arm/body/mixture, calibration and covariance stay frozen. Labels
are counted once, and this fit adds no teacher requests or robot collection.
The [exact experimental source](assets/pear-opd-separated-gripper-delivery/experimental-source.zip)
is reviewable, but its omitted private ancestry/data are required to rerun the
original experiment. It is not supported as an ordinary OPD continuation.

The raw portable head stores parameters and buffers, **not optimizer state or a
`requires_grad` policy**. If continuing this specific experiment, independently
restore its bound optimizer and freeze the arm/body/mixture again; loading the
bundle alone does not perform either step. The snapshot/publication example
below remains an integration pattern, not authorization to train every returned
parameter or publish a newly trained version without fresh evidence.

Measured dense CUDA-encoder/CPU-head performance is **2/3 on TRAIN0/1/3** and
**5/20 on fixed VAL10–29**, with no teacher control or learner updates. TRAIN3
opens while backing away at the basket rim and drops the cream cheese outside. The
95% Wilson lower bound **0.11186** is below the unchanged **0.6** TRIAL threshold;
the controller stays **`teacher_startup`**. The sidecar supplies only existing
TRAIN-range and confirmed-empty-close risk inputs; it does not grant action
authority, calibrated uncertainty or successful handoff.

The validation consumer rejects these CUDA results in the legacy CPU handoff
path. A CUDA executor must independently establish the exact runtime contract
before passing it as `expected_runtime`; it cannot copy that expectation from
the evidence. This delivery does not include a live qualified CUDA handoff or a
compute scheduler. The separate conditional-OPEN modular candidate and its
results do not transfer to this checkpoint.

## Portable OPD600 integration reference

The [actual OPD600 delivery](assets/pear-opd600-delivery/README.txt) is an
**unqualified integration reference** with 29 unique TRAIN states: eight K1 PEAR
demonstrations and 21 K2 student-state corrections. It includes the raw trainable
head, fixed normalizer, deterministic exported head and a separate portable
natural-risk support sidecar. Encoder weights, optimizer state, raw observations
and the compute scheduler are excluded.

The [delivery record](assets/pear-opd600-delivery/delivery.json) pins checkpoint
`609a1cef…`, frozen training commit `ba756963…`, and the distinct packaging/handoff
runtime commit `f24006f…`. The older training commit predates the portable
sidecar API. Use the pinned runtime or the publication checkout with identical
verified runtime files; retain the bundle separately if checking out an older
commit. The public inventory also preserves the original private-delivery hash.

```python
from scripts.package_pear_candidate import load_candidate
from scripts.bootstrap_pear_handoff import NaturalRiskInputs

student, metadata = load_candidate("docs/assets/pear-opd600-delivery/candidate")
risk = NaturalRiskInputs.from_sidecar(
    "docs/assets/pear-opd600-delivery/natural-risk-support",
    "docs/assets/pear-opd600-delivery/candidate",
)
```

Both head formats reproduce all 29 actual saved training states on Ubuntu and
macOS with zero arm error and exact gripper decisions. The sidecar contains only
float32 low/high feature bounds and provenance; it restores the existing support
monitor without fitting. Its exact checkpoint, feature schema, source hashes,
TRAIN-only accounting and confirmed-empty-close rule are verified. Use the same
4,254-dimensional external encoder/history/action contract recorded in the head
metadata. The support inputs do not alter admission, hysteresis or action
authority, and do not demonstrate qualified handoff.

Frozen CUDA-encoder/CPU-head evaluation scored **1/3 on TRAIN0/1/3**: success in
8 macros/111 native steps on TRAIN0, then failures at 18/280 and 17/280. Both
failures grasp and lower the cream cheese into the basket but never issue OPEN. No
held-out validation is attached, and the warmstart's 11/20 result cannot transfer.
CPU/GPU closed-loop divergence motivated the later staged release-state labels
on preserved GPU-native observations; those experiments did not modify this
reference. Keep later checkpoints, evidence and sidecars separate.

## Portable measured PEAR baseline

The [candidate bundle](assets/pear-warmstart-candidate/) contains the actual
PEAR demonstration warmstart with **11/20 frozen VAL10–29 successes**. It is a
**K1 warmstart, not an OPD-improved or handoff-qualified policy**. Its measured
performance and qualification flags travel with the artifact. The separate OPD
checkpoints have not improved the matched native result.

The bundle contains `head.pt` (2.32 MB), `student.pt2` (2.48 MB), metadata and a
SHA-256 inventory. The 569,408-parameter head includes its frozen normalization.
It expects raw 4,254-dimensional features from the separately obtained, pinned
SmolVLM-256M encoder and exact camera/history contract in `metadata.json`.
Encoder weights, private training records, optimizer state and a compute
scheduler are not included. The bundle can be loaded without the original
experiment directories:

```python
# Run from this repository; install its normal Python dependencies first.
import sys
import torch
sys.path.insert(0, "scripts")
from package_pear_candidate import load_candidate

student, metadata = load_candidate("docs/assets/pear-warmstart-candidate")
# features must come from the pinned encoder/preprocessing/history contract.
with torch.no_grad():
    actions = student.deterministic_action_tensor(features)
```

The loader checks artifact hashes, model schema and the installed head kernels.
For an inference-only runtime, `torch.export.load(".../student.pt2").module()`
returns the deterministic action head; verify the bundle inventory first.
Outputs are normalized XYZ/RPY and categorical gripper commands. They still
require the documented upstream action adapter and handoff authorization before
execution. The metadata preserves `production_calibration_eligible=false` and
both deployment/handoff qualification flags are false.

[Round-trip evidence](assets/pear-warmstart-portability-check.json) records exact
model tensors and zero action difference on all eight saved TRAIN observations.
Both artifacts were checked on Ubuntu/Torch2.13.0+cpu; loading and full-batch
parity were also checked on macOS/Torch2.15.0. Compatibility with other Torch
versions is not established. This check performs no new robot rollouts and adds
no qualification evidence. The verified native validation remains bound to the
original checkpoint SHA-256 and is not transferable to a retrained candidate.

Use `scripts/package_pear_candidate.py` to export a later reviewed bootstrap or
OPD checkpoint. It validates the lineage under its own pinned frozen source,
exports only the head/contract, checks restored actions on all saved TRAIN
features, and never grants deployment qualification. The scheduler owner can use
the loaded `Student` with the private snapshot/update example below.

## Measured CPU costs, December 1

[`scripts/profile_pear_student.py`](../scripts/profile_pear_student.py) profiles
verified frozen artifacts without simulator or teacher calls. The
[sanitized measurement record](assets/pear-student-cpu-profile-summary.json)
binds the profiler, frozen sources, checkpoints and full local report by SHA-256.
The machine was an Intel Core i9-14900KF with 32 logical CPUs; this process used
**one Torch thread, one interop thread and float32 CPU inference**. Software was
Torch 2.13.0+cpu, Transformers 4.57.6, NumPy 2.4.6 and Pillow 13.0.0.

| Operation | Measured samples | Unit | p50 | p95 | p99 |
| --- | ---: | --- | ---: | ---: | ---: |
| Warmstart encoder + head | 15 | seconds | 6.496 | 6.556 | 6.584 |
| Batch100 encoder + head | 15 | seconds | 6.441 | 6.607 | 6.616 |
| Warmstart head, cached features | 15 | ms | 0.1260 | 0.1344 | 0.1351 |
| Batch100 head, cached features | 15 | ms | 0.1228 | 0.1289 | 0.1293 |
| Replay tensor preparation | 30 | ms | 0.0040 | 0.0045 | 0.0076 |
| Complete disposable Adam update | 30 | ms | 2.092 | 2.136 | 2.142 |
| Observed PEAR K2 HTTP round trip | 7 | seconds | 133.647 | 180.110 | 183.250 |

Each model had three full encoder/head warmup passes, followed by the same
15 recorded observations: eight PEAR demonstration states from TRAIN0 and seven
student-visited TRAIN1 states. All re-encoded features and cached-feature head
predictions matched exactly. The seven student behavior actions also reproduced
under their recorded policy versions. Demonstration actions belong to PEAR;
they were not required to equal the student's predictions. The interrupted
checkpoint had seven correction rows but retained the batch100 weights.

The encoder processes the previous and current camera frames independently when
history exists. The two reset observations therefore cost about 3.2 seconds each,
while the other observations cost about 6.4–6.6 seconds. Cached-feature head
timing omits that encoder work. Replay preparation measures stacking seven
cached feature/sample tensors; it excludes encoding and disk I/O.

Optimizer timing used a **private disposable clone**: three warmup steps and
30 measured steps, with fresh Adam and the exact 15-state replay objective.
Every demonstration contributes one state and each new state's two samples are
averaged within that state. Timing includes replay stacking, zeroing gradients,
forward loss, backward, gradient clipping and `Adam.step`. These 33 profiling
steps did not change the actor, create a training checkpoint or increase the
experiment's training-update count. Source and archived run hashes stayed fixed.

Process high-water RSS was **1,959,501,824 bytes (1.825 GiB)**, including model
loading and artifact verification. This is process memory, not GPU memory or the
student parameter size. The seven teacher timings came from existing successful
HTTP response metadata, each returning two complete samples. The eighth request
timed out and is excluded from those percentiles, with its failure recorded
separately. No new PEAR requests were issued for profiling.

These percentiles use linear interpolation on small samples; p95/p99 are not
tail guarantees. No capture, simulator dispatch, IPC, concurrent inference/update
contention or complete observation-to-command path was timed. The measurements
do not establish RTX 4090 or edge-device performance, handoff readiness or a
compute-scheduling policy. The encoder dominates the measured CPU inference cost;
the scheduler owner must also account for contention and the actual dispatch path.

## Measured RTX 4090 inference costs, December 1

The [sanitized CUDA profile](assets/pear-student-cuda-profile-summary.json) covers
the same 15 archived observations and the same original warmstart/batch100 heads
as the CPU profile. A separate offline-prepared runtime used Torch 2.13.0+cu130,
Transformers 4.57.6 and **float32**, with TF32 disabled and math SDPA. Each model
received five warmups and 30 synchronized timed samples, cycling through those
15 states. Both the encoder and head ran on the RTX 4090.

| Operation | Samples | p50, ms | p95, ms | p99, ms |
| --- | ---: | ---: | ---: | ---: |
| Warmstart encoder + head | 30 | 108.260 | 109.812 | 113.461 |
| Batch100 encoder + head | 30 | 107.987 | 108.959 | 109.448 |
| Warmstart head, resident features | 30 | 0.1324 | 0.1525 | 0.1685 |
| Batch100 head, resident features | 30 | 0.1283 | 0.1386 | 0.1463 |

The full measurement includes image preprocessing, previous/current encoding,
the encoder's GPU-to-CPU feature return, feature transfer back to the GPU head,
and the returned action. Peak allocated CUDA memory was **1,365,254,656 bytes
(1.272 GiB)**; peak reserved CUDA memory was **1,423,966,208 bytes (1.326 GiB)**.
Process high-water RSS was **2,338,631,680 bytes (2.178 GiB)**, a separate host
memory measure. The run performed no optimizer updates or teacher queries.

All 30 CPU/GPU comparison cases passed the predeclared tolerances. Nonsemantic
features, gripper choices and selected mixture components matched exactly.
Maximum semantic-feature difference was **5.01e-5**; maximum normalized arm
difference was **4.59e-6**. Model tensors, frozen source/run hashes and existing
environments remained unchanged. This establishes recorded-state numerical
agreement for these two heads. The separate native500 check below measures task
outcomes; neither check establishes edge-device performance or deployment qualification. These
small-sample percentiles are not tail guarantees, and capture, simulator dispatch,
IPC and concurrent training contention remain outside the measurement.

### Separate frozen500 native CUDA check

The [native comparison record](assets/pear-student-cuda-native500-summary.json)
uses the unchanged 500-update checkpoint with a **CUDA float32 encoder and CPU
head**. Its runtime override is explicit; the earlier latency table used the
original warmstart/batch100 heads with both encoder and head on CUDA. Before
creating LIBERO, the native wrapper passed all 55 saved CPU observation comparisons:
maximum semantic difference **8.30e-5**, normalized arm difference **2.98e-6**, and
exact nonsemantic features, gripper choices and selected mixture components.

| TRAIN start | CPU outcome | CUDA outcome | CPU / CUDA macro actions | CPU / CUDA native steps |
| --- | --- | --- | ---: | ---: |
| 0 | Success | Success | 8 / 8 | 111 / 113 |
| 1 | Failure | Failure | 30 / 29 | 280 / 280 |
| 3 | Failure | Failure | 17 / 16 | 280 / 280 |

Both runtimes achieved **1/3** on these TRAIN starts. Reset camera pixels and
proprioception matched exactly, but later trajectories differed; numerical
tolerance on saved states does not imply identical closed-loop behavior. Every
CUDA action/native transition was checked, and weights, normalization, frozen
source and original CPU evaluation artifacts stayed unchanged. The bounded run
closed in 108.03 seconds including loading, parity checks and native execution;
that duration is not an observation-to-dispatch latency measurement. It used no
teacher queries, updates or handoff intervention, and adds no held-out validation
or deployment qualification. All owned processes closed and the GPU was idle
when closure was verified.

## Snapshot publication example

`scripts/scheduler_integration_example.py` is an integration seam, not an adaptive
scheduler. It uses the real `Student.act` and `DistillationTrainer.update` APIs.
It accepts CPU models only and has no teacher, simulator, GPU, or resource-policy
calls. Its optional executable demonstration performs one synthetic update:

```sh
PYTHONPATH=src python scripts/scheduler_integration_example.py --synthetic-demo
```

The caller first loads and verifies its checkpoint using the existing bootstrap or
OPD loader. Construct `SnapshotExchange` with that student, a fresh
`HandoffController`, and its exact encoder/preprocessing/calibration contract. The
example does not replace checkpoint provenance checks or establish qualification.
Its content hash binds the model specification, every parameter and buffer, and
the supplied contract; this hash is distinct from a serialized checkpoint-file
hash. The encoder itself is outside this CPU feature-input example and must remain
frozen and match the bound contract.

The API has four stages:

1. `begin_candidate(learning_rate=...)` makes a private learner copy of the current
   version. `candidate.update(batch)` performs one complete optimizer step under
   the learner lock; the caller supplies the batch and owns all selection policy.
2. `candidate.seal()` makes another detached, frozen copy under the same lock.
   Later updates to that learner cannot change the sealed candidate. Inference
   snapshots expose predictions and version/hash identity, not mutable parameters.
3. On the serialized control thread, keep `with exchange.control_step() as policy`
   open from observation/feature binding through inference, arbitration, any
   teacher wait, and command completion or explicit abort. `policy.act(features)`
   returns a prediction tagged with its exact identity. Existing handoff rules
   still determine whether any action may execute. Publishing within this scope,
   from another thread, or from a candidate based on an older active version/hash
   is rejected. Between scopes, `exchange.publish(sealed)` atomically installs the
   new snapshot and calls `activate_policy(new_version)`, resetting handoff evidence
   to STARTUP. A background `exchange.infer(...)` reader may finish on the old
   immutable snapshot after publication; such a prediction is not dispatch authority.
4. After verifying fresh, completed, student-only held-out evaluator artifacts for
   the new snapshot, call `exchange.observe_validation(identity, result)`. Both the
   hash and active version must match. This binding layer retains the controller's
   original thresholds and provenance requirements; it does not verify evaluator
   files itself, relabel old results, or carry qualification across updates.

The concurrency tests hold a learner halfway through an optimizer mutation and
hold an inference reader across publication. They verify that readers see a
complete old or new snapshot, that stale/foreign candidates cannot publish, and
that publication revokes old validation. They also cover normalization-buffer and
contract isolation. Python's private attributes are an API convention, not a
security boundary. The example does not implement durable checkpoint publication,
crash recovery, cross-process synchronization, GPU stream/event fencing, or memory
admission; a deployment integration must address those for its actual runtime.

The device profile should report warmup procedure, sample counts, hardware and
software versions, batch sizes, p50/p95/p99 durations and peak memory. GPU timings
must account for asynchronous execution; CPU enqueue time alone is insufficient.
Profile the deployed encoder and head together, and profile inference both alone
and while updates contend for resources. The isolated CPU/4090 diagnostics do not
establish concurrent scheduling feasibility or edge-device performance.

The scheduler can use prediction uncertainty, disagreement and failures as
features. `Student.act` currently supplies a predictive-uncertainty heuristic and
`SupportMonitor` uses feature ranges; neither is calibrated epistemic uncertainty
or a demonstrated estimate of learning benefit. The scheduler owner chooses and
validates the prioritization rule. Handoff retains authority over who executes an
action, including stale-response rejection and teacher/student promotion.

`iterations.jsonl` exposes collection and update durations; `results.json` exposes
inference/controller/teacher-wait timing and control fractions. Current evaluation
timing stops before adapter command dispatch, and the existing aggregate late
fraction includes hold rows. Before reporting the proposal's full
observation-to-issued-command latency, instrument the dispatch boundary and use
executed commands as the denominator; report holds and aborts separately. These
logs are preliminary measurement inputs, not a real-time guarantee.
