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
| Replay records with observation ID, collection policy version, behavior and target distribution | Implemented in `Example` / `ReplayBuffer`. The bounded `bootstrap_pear_opd.py` runner already counts its eight inherited PEAR demonstration states once, with cumulative labels = 8 + new unique states. A matched teacher-visited versus student-visited comparison with shared initialization and a verified ledger for both arms remains unfinished. |
| Frozen checkpoint publication and handoff validation contract | Version-bound controller and validation interfaces implemented. `scripts/scheduler_integration_example.py` demonstrates private learner/inference copies, atomic publication at a control boundary, and fresh evidence binding, with synthetic CPU concurrency tests. Actual-device concurrent deployment is not validated by this example. |
| A qualified PEAR vision checkpoint and exact evaluation configuration | Not available yet. Numerical/state checkpoints and training-row fitting scores are not substitutes. |
| Device timing and memory profile | Full scheduler-ready profiling is unfinished. Provide encoder + head inference, one update, batch preparation, teacher round trip, dispatch, and peak GPU memory on the actual device. |
| Runnable fixed-schedule integration baseline | Collect-then-update runner exists. Deadline-aware concurrent robotics integration and an end-to-end scheduler integration example remain unfinished. |
| Evaluation contract | Compare fixed and adaptive scheduling at matched teacher-label and training-compute budgets, with handoff thresholds fixed and final test starts untouched. |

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
