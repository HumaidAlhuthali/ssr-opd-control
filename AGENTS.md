# Running the team evaluation

Use `evaluation/` to measure a policy in LIBERO, compare checkpoints on matched starts, and measure how online updates affect inference. Suraj’s code supplies the action head and handoff. Shaurya’s scheduler decides when to train and which examples to use. The evaluator owns the simulator, the observation-to-command clock, and the report.

## Pick the right entry point

| Goal | Entry point |
| --- | --- |
| Verify the runner on a CPU | Follow the [evaluation quickstart](evaluation/README.md). The fixture has known answers. The no-op exercises native simulation. |
| Reproduce a published Object1 result | Start with the [Phase 5 package](docs/assets/handoff-rescue-opd/README.md) and its saved plan, start IDs, checkpoint and feature files. The [handoff guide](docs/simple-opd-handoff.md) explains the trained heads. |
| Evaluate new team checkpoints or scheduler policies | Copy the evaluation protocol, supply the adapters below, and follow the [team experiment runbook](docs/agent-runbook.md) for splits, selection and final confirmation. |

## Connect Suraj’s OPD and handoff

The 500M and 2.2B students use a frozen vision-language encoder and a learned action head. For a team checkpoint, use the loading and inference path in `scripts/simple_live_handoff.py` and `scripts/simple_opd_train.py`. Preserve its encoder, normalizer, camera order, previous executed transition and waypoint decoder. The `served_policy:make` adapter is for a PEAR-format model behind a Chat Completions endpoint. A portable student head needs a Python adapter around the team loader.

Expose that adapter as `factory(instruction, **args)`. Each observation must produce an `eval_runner.Decision` containing the CPU-ready command, the actor that chose it, the policies invoked, and whether a teacher label was requested. For adaptive runs, use `SimpleAdaptiveHandoff.choose_actor` and preserve `record_step` after confirmed execution, as in the live handoff script. At the integration boundary, use one simulator loop. The low-level `run_episode(reset, decide, step, ...)` also accepts the team's existing simulator callbacks. A label-only call leaves the student as the executed actor. Record requests separately from model draws, unique labeled states, and executed takeovers.

Pair offline and OPD students at matched cumulative distinct-label budgets. Verify those budgets and label sources against the training manifest. Score the frozen student independently, with teacher queries and training disabled. Keep teacher-controlled rescue continuations identifiable in the data.

## Connect Shaurya’s scheduler

Use `edge_scheduler.runner.SchedulerRuntime` and the live interfaces in `edge_scheduler/adapters.py`. The [scheduler guide](docs/edge_scheduler.md#integrating-the-real-system) describes `LiveDriver`, synchronized GPU execution and the profile inputs. The adapter must return the command actually dispatched by the handoff and expose these hooks.

| Hook | What it supplies |
| --- | --- |
| `configure_evaluation(interval_ms, handoff_threshold, limits)` | Apply the frozen deadline, threshold and shared teacher-query / training-GPU budget across the whole learning stream. |
| `accounting()` | Return cumulative actual `teacher_queries` and `training_gpu_seconds`. Synchronize outstanding work. Inference latency, host update spans and predicted training costs have different meanings. |
| `attach_update_timer(measure)` | Optional. Wrap a training update in `with measure():` to record host start and finish on the runner’s clock. |
| `export_student(directory)` and `frozen_policy(instruction, snapshot_dir=..., **args)` | Save the final student and preprocessing state, then reload it for independent validation and test episodes. Keep caches outside the hashed snapshot. |
| `configure_replay(training_enabled, promote_updates=False)` | Enable the same captured observations to be replayed with updates off and on, while keeping the acting weights fixed. |

Compare fixed-interval uniform training, adaptive timing with uniform sampling, and the full adaptive scheduler from the same parent. Keep the handoff threshold, query budget, GPU-time budget and inference hardware fixed. Report assisted success during the stream separately from the exported student’s unassisted success. For S3b and S4, the team runbook’s deployed-system success also includes takeovers and halts. Use the team’s deployed-system evaluator for that endpoint, since the generic runner has no dedicated halt outcome.

## Before using results in the report

- Record the code revision, checkpoint, task, start IDs, native-step and waypoint caps, device, precision, decoding settings, teacher link and training-label manifest. Run outputs under `runs/`.
- The local no-op uses Object0. The team’s cream-cheese benchmark is Object1. The example protocol’s splits and label counts are illustrative. Apply the team’s recorded TRAIN0–9 and selection VAL10–29 conventions on Object1 and check prior use of starts 30–49 before calling any result held out. For continual training the runner requires separate training, stream, validation and test IDs. Allocate stream starts from eligible training-pool states and check every checkpoint’s history first.
- Freeze the protocol on validation before final testing. Reuse the run directory for retries. The runner preserves the exported student and verifies its hash before reuse.
- A scheduler result needs actual budget counters for the matched-budget statistical test. Unknown counters stay unknown. Report mock runs, no-op episodes and synthetic fixtures as engineering checks. Historical handoff summaries and stock PEAR scores cannot supply missing observation-to-command timestamps.
