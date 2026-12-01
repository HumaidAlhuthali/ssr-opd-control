# Interface for the compute-scheduler owner

The project has two implementation owners. This repository's OPD/handoff work
owns learning correctness, robot action authority and promotion evidence. The
separate scheduler owner chooses when to request labels, which training examples
to use, and when an update fits alongside inference. Excluding scheduler
implementation from the OPD work does **not** exclude integration support.

No compute scheduler is implemented. The experiment runner deliberately uses fixed collection budgets and fixed training update counts. It does not score samples, predict GPU completion times, prioritize a queue, or enforce inference deadlines. The async label queue is transport backpressure only.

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
| Replay records with observation ID, collection policy version, behavior and target distribution | Implemented in `Example` / `ReplayBuffer`. A run-level unique-label ledger must also count any shared PEAR demonstration initialization once in each comparison arm; inherited-label comparison accounting is unfinished. |
| Frozen checkpoint publication and handoff validation contract | Version-bound controller and validation interfaces implemented. Concurrent inference/learner snapshot publication still needs an integrated example and verification. |
| A qualified PEAR vision checkpoint and exact evaluation configuration | Not available yet. Numerical/state checkpoints and training-row fitting scores are not substitutes. |
| Device timing and memory profile | Full scheduler-ready profiling is unfinished. Provide encoder + head inference, one update, batch preparation, teacher round trip, dispatch, and peak GPU memory on the actual device. |
| Runnable fixed-schedule integration baseline | Collect-then-update runner exists. Deadline-aware concurrent robotics integration and an end-to-end scheduler integration example remain unfinished. |
| Evaluation contract | Compare fixed and adaptive scheduling at matched teacher-label and training-compute budgets, with handoff thresholds fixed and final test starts untouched. |

The device profile should report warmup procedure, sample counts, hardware and
software versions, batch sizes, p50/p95/p99 durations and peak memory. GPU timings
must account for asynchronous execution; CPU enqueue time alone is insufficient.
Profile the deployed encoder and head together, and profile inference both alone
and while updates contend for resources. Timing the current CPU diagnostic does
not establish 4090 or edge-device scheduling feasibility.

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
