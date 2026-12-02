# Three paired automatic handoff checks

The preserved 3/10 SmolVLM2-500M MSE warmstart was tested on Object1 TRAIN1/2/3, first alone and then with automatic PEAR handoff. Both modes scored **0/3**. Every episode completed at the official 280-step horizon; there were no timeouts or rejected responses. These are three development starts, not a statistical qualification.

| Start | Student-only student / teacher actions | Adaptive student / teacher actions | Native outcome in both modes |
|---|---:|---:|---|
| TRAIN1 | 25 / 0 | 10 / 12 | Failure, 280 |
| TRAIN2 | 27 / 0 | 7 / 12 | Failure, 280 |
| TRAIN3 | 27 / 0 | 13 / 7 | Failure, 280 |

All 31 executed teacher responses passed the reasoning-budget screen. This does not guarantee their actions were correct. PEAR used T=0.3, medium reasoning, a twelve-transition ledger, up to 512 tokens of applicable previous teacher reasoning, one sample per operational request and a maximum of twelve teacher calls per episode. The student used its original CPU encoder/calibration while PEAR occupied the local 4090; no training occurred.

[Complete results and per-step telemetry](results.json) · [Exact run plan](plan.json) · [Lease closeout](closeout.json)

| Start | Student video | Adaptive video |
|---|---|---|
| TRAIN1 | [Student](student_only-object1-train1.mp4) | [Adaptive](adaptive-object1-train1.mp4) |
| TRAIN2 | [Student](student_only-object1-train2.mp4) | [Adaptive](adaptive-object1-train2.mp4) |
| TRAIN3 | [Student](student_only-object1-train3.mp4) | [Adaptive](adaptive-object1-train3.mp4) |

Each video contains the native camera frames at 20 fps; inference pauses are omitted. Each corresponding `.json` file contains actor, trigger, uncertainty, feature-distance ratio, student/teacher latency and cumulative teacher-call telemetry.

The teacher lease ended after 1,780.76 seconds, including the separate serial no-thinking probe, and released the GPU. There was no Modal use. The manually selected historical TRAIN1 recovery at 170 steps used a different intervention boundary/protocol; its success did not transfer to this automatic controller.
