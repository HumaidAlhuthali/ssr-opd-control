# Minimal PEAR → base-VLM training and handoff

The students use frozen **507,482,304-parameter SmolVLM2-500M-Video-Instruct** or **2,246,784,880-parameter SmolVLM2-2.2B-Instruct** backbones with learned conditional action heads. They receive camera images, the instruction, robot proprioception, and one confirmed previous transition. Neither has a robotics-pretrained action decoder or privileged object poses. PEAR supplies action labels.

Only the action head is trained: the NLL heads contain **1,334,779** and **1,891,835** parameters respectively, with 128-wide hidden layers. Images and language pass through the frozen backbone; RGB thumbnails and robot/history features also enter the head. The head produces a categorical gripper distribution and a conditional Gaussian-mixture arm distribution. These experiments do not fine-tune the VLM or its language-output decoder. The original proposal allowed action-head updates but did not require a frozen backbone or this head width. Those are implementation choices for a cheap, small-data baseline, not requirements of OPD or experimentally established optimal architecture choices.

## Training interface

`scripts/simple_opd_train.py` exposes `train_head`, `save_portable_checkpoint`, and `load_portable_checkpoint`. `scripts/simple_vlm_experiment.py` provides `encode`, `fit`, and `evaluate` commands, each taking `--plan PLAN.json --output NEW_DIRECTORY`.

The matched demonstration comparison uses identical labeled states, two real PEAR samples per new state, and equal state weights. Original one-sample demonstrations have masked padding:

- **MSE:** squared normalized arm-action error, plus categorical gripper cross-entropy.
- **Distributional NLL:** negative log likelihood of the PEAR samples under the student's conditional Gaussian-mixture/categorical distribution. This estimates the forward-KL gradient with teacher entropy omitted. There is no policy-gradient or simulator gradient.

For a collected state `o_i` with `K_i` real PEAR draws, its loss is
`L_i = -(1/K_i) sum_j log pi_student(a_ij | o_i)`. Training differentiates only
the student log likelihood, treating the collected states and teacher samples as
fixed. This is the usual distillation semi-gradient; it does not differentiate
the student-induced state distribution. MSE instead fits the first draw's arm
command and gripper class. Missing second draws are masked, never duplicated.
The new multi-budget experiment selects uncertain, phase-diverse student states
and replays demonstrations. Its state weighting therefore differs from an
unbiased average over the entire current student's rollout distribution.

The NLL becomes **on-policy distillation** when labels come from states visited by the checkpoint being refined. Full PEAR rollouts are demonstrations; PEAR continuations after a legacy student prefix are recovery replay. Those sources stay distinct in checkpoint metadata. Demonstration-only improvement does not establish an OPD gain.

Reverse KL is excluded from the current experiment. PEAR's action JSON follows a sampled `<think>` trace; conditional token probabilities for that trace do not provide the marginal probability of the action. Exact marginalization over the possible reasoning traces is computationally intractable in this setup, so we retain teacher-action samples and forward-KL/NLL supervision.

`scripts/simple_student_corrections.py` queries PEAR on archived, teacher-disabled parent rollouts. It verifies the recorded actions against that exact parent, retains both teacher draws, refines with replay, and saves a replay-only control with the same extra updates. Each objective uses its own parent states. Teacher labels are never substituted for executed student actions in the archived trajectory.

An additional MSE variant uses the first action actually executed in each successful demonstration, rather than both sampled targets. It succeeded on two demonstrated starts; see the [working student package](assets/simple-opd/README.md). Its own-policy correction arm likewise uses the first sampled point target. The NLL correction arm uses both samples. Their parents and selected failure starts differ, so the within-arm replay controls are the relevant comparison; this is not a controlled ranking of the two algorithms.

The trainer uses fresh Adam each round, full MSE head capacity, a normalized XYZ standard-deviation floor of 0.05 (1 cm), rotation standard deviation 0.1 normalized (0.314 rad), and semantic gain 0.3. The decoder chooses the highest-weight mixture component. The new encoder normalizes previous gripper commands by sign; old checkpoints require their original encoder schema.

Portable checkpoints contain model weights/specification, encoder manifest, input calibration, training rows/indices, loss, label-state count, and round. Use the saved encoder device/precision and schema. Report unique labeled states, collected draws, and training targets separately when one-sample and two-sample data are mixed.

The tested CUDA learner uses **PyTorch 2.13.0+cu130 and Transformers 5.22.2**; [the full recorded environment](assets/handoff-rescue-opd/runtime-environment.json) includes tokenizer and image-library versions. A matching model ID, revision and feature dimension do not establish numerical encoder compatibility across library versions. Before evaluating these heads in another environment, compare frozen features for the same saved observations and reproduce known native outcomes. The published 2.2B demos32 NLL checkpoint succeeds on starts 30/31/32 at 114/113/110 native steps in the recorded 4090 environment. Reproduction checks are not additional statistical samples. An external runtime failure must not be reported as a model failure.

## Handoff interface for the scheduler teammate

`scripts/simple_handoff.py` provides `SimpleAdaptiveHandoff`:

1. Construct with the loaded head, its training feature tensor, and `SimpleHandoffConfig`.
2. Call `choose_actor(features, observation.context)` to get actor, trigger, student proposal, uncertainty, feature-distance ratio, and head latency.
3. If the actor is teacher, query PEAR and validate the response before execution.
4. After executing the chosen action, call `record_step(...)`.
5. Save `episode_summary(success, native_steps)`.

Use `features["features"][checkpoint["training_indices"]]` as the handoff reference. A packaged feature file can contain correction rows that a replay-only control did not train on.

`scripts/simple_live_handoff.py` implements this loop and also supports label-only teacher queries while the student retains control. This is a small threshold controller, not the compute scheduler or a calibrated risk guarantee. It uses uncertainty, unfamiliar observations, and an empty-close cue. The teacher-call budget is explicit; when exhausted, control returns to the student. A nonempty gripper gap alone does not prove a grasp.

Per-step JSON reports actor/reason, uncertainty, relative feature distance, student/teacher/total inference latency, and cumulative executed teacher requests. Episode summaries also record attempted requests, completion, native success, and step count. Simulator/render time is separate. Operational takeover now defaults to one action sample per request; label-only collection still requests two. The older live check below used two samples per request.

## Actual 2.2B student takeover and rescue learning — Phase 5

The actual CUDA 2.2B warm parent scored 3/8 on TRAIN2–9. Its five failing starts triggered the uncertainty rule after two student actions. Exact simulator-state and camera replay freed the local GPU for PEAR to continue from each takeover. This is staged, physically matched handoff; it does not measure simultaneous model residency or end-to-end wall-clock robot takeover.

The bounded lease obtained one clean successful rescue, on TRAIN8 at native step 179, versus a student-only failure at 280. It used two student actions and eleven PEAR actions. Nine attempts across five distinct starts yielded one success, four full native failures and four incomplete attempts. All 100 completed K=2 requests passed the cap/response screen; four additional attempted requests did not complete. There were 26 exact cached-pair replays with no new teacher query. [Native rescue video](assets/handoff-rescue-opd/demos/adaptive-train8-pear-rescue.mp4) · [Per-step telemetry](assets/handoff-rescue-opd/telemetry.json) · [Collection cost](assets/handoff-rescue-opd/collection-metrics.json).

Only the first rescue state is on the unassisted student's trajectory. The remaining ten states are teacher-controlled recovery replay. The fixed disagreement filter keeps seven states and removes the takeover boundary. Consequently, the filtered additions contain zero own-policy boundaries. An uncapped, ultimately successful teacher trajectory still contains a failed grasp and empty lift; it is not a sequence of uniformly correct actions.

On the same forty teacher-disabled starts, warm18 scores 10/40 and demos32 scores 27/40. Warm plus all rescue states scores 2/40; warm plus filtered rescue states 10/40; demos32 plus filtered rescue states 15/40. The package preserves individual gains as well as regressions. [Full paired results and portable heads](assets/handoff-rescue-opd/README.md). These results do not qualify an autonomous Primary handoff. The separate scheduler remains responsible for scheduling decisions; these artifacts provide policy versions, telemetry, measured costs and observed outcomes.

The supplemental [parent-KL checkpoint](assets/handoff-rescue-opd/parent-preservation/README.md) learns three new TRAIN cases and provides [three before/after demos](assets/handoff-rescue-opd/parent-preservation/demos/README.md). Overall success changes from 3/8 to 4/8 with two old successes lost. It fails the preservation gate and must be treated as an evaluation candidate, not a promoted autonomous policy. The [protected-output comparison](assets/handoff-rescue-opd/protected-outputs/README.md) further shows that nearly unchanged predictions on archived observations do not guarantee stable closed-loop behavior. All runs are closed and the GPU is idle.

## Three paired Object1 checks — December 2

The new [paired handoff package](assets/simple-handoff/object1-paired-20261202/README.md) uses the original 3/10 500M MSE warmstart on TRAIN1/2/3. Student-only and adaptive handoff both scored **0/3**, all at the complete 280-step horizon. Adaptive episodes executed twelve, twelve and seven PEAR actions; all 31 responses passed the reasoning-quality check. The controller triggered automatically, but produced no rescue gain. Per-step telemetry and all six native videos are included. No training occurred.

The added [no-thinking Object0 diagnostic](assets/simple-opd/no-think-ablation.json) produced seventeen completed zero-reasoning requests at 3.15 seconds median, reaching step 208 before its three-minute limit. It is a censored attempt, not a completed task failure. Existing low/xhigh runs differ in task/context or validator; they do not form a controlled four-way competence comparison.

## Earlier bounded Object0 live check

`live-rescue-02` completed Object0 TRAIN1 with the preserved `demo18-mse-executed.pt` parent. The [per-step telemetry](assets/simple-handoff/adaptive-object0-train1.json) and [recorded video](assets/simple-handoff/adaptive-object0-train1.mp4) show:

- Five student actions, then automatic empty-grasp detection at native step 52.
- Ten PEAR actions, all passing response validation without thinking-cap hits.
- Control returned to the student at step 179 when the teacher-call budget was exhausted.
- Thirteen student actions and ten teacher actions in total; completed native failure at step 280. The same parent's student-only TRAIN1 run also failed at 280.

This establishes working automatic dispatch, bounded recovery attempts, and budget return. **It does not establish a rescue success gain.** PEAR used T=0.3, medium reasoning, twelve measured transitions, a 512-token prior-reasoning excerpt, and one sample per operational request. The punctuation fix was active.

The entire run, including server startup and cleanup, took **624.67 seconds (10 min 25 s)**, inside the 900-second cap. [Closeout receipt](assets/simple-handoff/run-closeout.json). The teacher server stopped, the GPU had no remaining compute processes, and all owned experiment jobs exited. The 14.05-second video contains all 281 native frames at 20 fps and omits wall-clock inference waits.

## Earlier live check

Saved telemetry is in [assets/simple-handoff](assets/simple-handoff/manifest.json):

| Start | Mode | Native steps | Student / teacher macros | Outcome |
|---|---|---:|---:|---|
| Object1 TRAIN1 | Adaptive | 67 | 4 / 1 | Incomplete: old punctuation-only validator rejected an uncapped response |
| Object1 TRAIN2 | Student only | 280 | 27 / 0 | Completed failure |
| Object1 TRAIN2 | Adaptive | 280 | 15 / 6 | Completed failure |

These logs establish that two-way dispatch and the call budget work. They do **not** establish a native-success benefit. Teacher timings include contention with a concurrent diagnostic. The punctuation issue is fixed for subsequent runs.

The separate manually selected PEAR continuation succeeded at native step170, but three teacher turns exhausted their reasoning budget. It is rescue evidence, not a clean training trajectory or an automatic-handoff success.

## Completed collection and correction package

The local `medium-01` run produced one clean full Object0 demonstration, succeeding at native step 125. Object6 and the legacy Object1 recovery timed out and were excluded from full-success fitting. The [student package](assets/simple-opd/README.md) contains the two working demonstration-trained student videos, matched label budgets, and completed own-policy correction/replay-control results. Neither correction arm improved success in the final two-start check.

Large evaluations and the compute scheduler belong to the other teammates. No statistical significance is claimed from this smoke check.

## Concurrent on-device profile — December 2

[Full timing distributions and per-boundary telemetry](assets/simple-handoff/concurrent-scheduler-profile.json). The local PEAR server was stopped. Both frozen VLMs ran on the RTX 4090 while a separate GPU shadow head trained and published complete checkpoints. Ten recorded teacher-service delays were replayed at real time; this is archived-camera replay, not a live robot or network benchmark.

| Model | Baseline inference p50 / p95 / p99 ms | Concurrent inference p50 / p95 / p99 ms | Peak allocation GiB |
|---|---|---|---:|
| 500m | 50.01 / 50.98 / 51.70 | 59.64 / 68.70 / 70.08 | 1.065 |
| 22b | 74.41 / 76.08 / 76.68 | 74.55 / 90.53 / 91.69 | 4.307 |

| Model | CPU head step p50 / p95 / p99 ms | GPU head step p50 / p95 / p99 ms | CPU batch preparation p50 / p95 / p99 ms | Atomic swap p50 / p95 / p99 ms |
|---|---|---|---|---|
| 500m | 1.85 / 1.89 / 1.93 | 1.26 / 1.29 / 1.31 | 0.05 / 0.36 / 0.48 | 18.17 / 24.52 / 24.60 |
| 22b | 2.51 / 2.68 / 2.81 | 1.25 / 1.45 / 1.47 | 0.06 / 0.28 / 0.32 | 8.98 / 21.58 / 21.96 |

Each model completed ten ordered atomic swaps and 500 shadow MSE updates. The active head was replaced only at replay macro boundaries. The JSON also reports inference specifically while an update was pending, since rare bursts can be hidden by aggregate percentiles. These measurements use MSE heads; NLL update cost is not measured. Single-gradient timings use a resident batch; train-and-publish includes transfer and checkpoint I/O. They quantify compute costs for the scheduler teammate, not policy quality or safe handoff. PyTorch memory excludes driver/renderer allocations. Profiling checkpoints are not deployment policies.
