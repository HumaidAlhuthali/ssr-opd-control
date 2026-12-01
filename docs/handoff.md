# Teacher/student handoff contract

This module decides control authority for **separate handoff evaluation**. Pure OPD collection
remains student-controlled throughout its collection phase. Teacher-intervened training is a separately
named experiment. This work does not change the loss, encoder/head, replay, update schedule,
PEAR service, simulator infrastructure or GPU setup. The project skips the DAgger-first stage;
compute scheduling belongs to its separate owner.

The project PDF provides the startup/trial/primary outline and a shared PEAR demonstration
initialization for the main comparison. That initialization can use the distributional objective
directly: both students start from the same checkpoint, then learn from teacher-visited or
student-visited states at matched cumulative unique-label budgets, including demonstrations.
Replay does not add labels. The complete shared-initialization comparison and its cumulative
accounting remain unfinished; the historical pure-OPD probes retain their original setup.
The handoff controller does not implement demonstration collection or student initialization.
It extends `src/ssr_opd/handoff.py` and does not depend on NumPy, Torch, PEAR or MuJoCo.
No PEAR-supervised vision student or useful PEAR/vision handoff has qualified.

## Interface for the OPD owner

| API | Contract |
| --- | --- |
| `HandoffController(config, teacher_success)` | Teacher-only baseline in [0, 1], measured on the matched validation protocol. Defaults are provisional. |
| `activate_policy(version)` | Nonnegative, monotonically increasing integer identifying an immutable checkpoint, including encoder, preprocessing, head and normalization. New versions revoke all prior promotion evidence. A rollback gets a new version. |
| `observe_validation_result(ValidationResult(...))` | Exact active version; unique batch ID and unique held-out start/condition IDs; integer success count; `student_only=True`, `teacher_steps=hold_steps=0`, `split="validation"`, `completed=True`. Rejects overlaps for this version, insufficient batches and stale versions. |
| `decide(ControlInput(...), response=None)` | Nonblocking single-owner arbitration. Returns exactly one student action, teacher action, or environment hold/stop request. Call on a serialized control loop. |
| `observe_episode(success, policy_version=..., episode_id=..., teacher_assisted=..., completed=...)` | Report every deployed episode, including aborts. Outcomes demote only; they never promote. Explicit `False` cannot override internally recorded assistance. |
| `state_dict()/from_state_dict()` | Versioned, detached JSON-compatible controller snapshot. No optimizer/replay/model/transport dependencies. |
| `save(path)/load(path)` | Atomic JSON replacement and restoration. These are independent of the training checkpoint. |

`ControlInput` contains `episode_id`, monotonically increasing `observation_id`, `policy_version`,
local monotonic `now` in seconds, scalar `uncertainty`, Boolean `unfamiliar`, Boolean
`teacher_available`, Boolean `supports_pause`, and optional `student_action`.

An `ActionCandidate` contains owner (`student` or `teacher`), episode/observation/version IDs,
local monotonic `generated_at`, immutable `action` (nonnegative categorical integer or nonempty
finite tuple of floats), and explicit `accepted=True`. Acceptance defaults to **False**.
The adapter must check action dimensions, normalization, bounds and command semantics before
setting it. Convert NumPy arrays with `tuple(float(x) for x in action)`. This module cannot
infer which command is acceptable for a particular robot. Its timestamps are local, not server
wall clocks: stamp client inference/completion time and bind to the original request context.
The teacher round-trip deadline separately bounds time spent requesting the action.

A `TeacherRequest` supplies a fresh request ID, episode/observation/version, request time and
deadline. Send it exactly once with an immutable copy of that observation. A `TeacherResponse`
echoes the request ID and includes a candidate or an error string. The teacher candidate's
policy version is the **student version at the request**, not a PEAR model version. Keep PEAR's
own model manifest in the experiment metadata. Training-label responses are never control actions.

## Authority rules

- **Startup:** teacher control until enough qualifying batches exist and the latest student's
  95% Wilson lower success bound reaches `demote_success`. Poor validation does not open trials.
- **Trial:** student intent once every `trial_every` new observations, subject to signal/action
  gates. All other steps request the teacher. This cadence is an evaluation exposure policy,
  not a claim that a segment is low risk.
- **Primary:** student intent except uncertainty/unfamiliarity, unacceptable student actions,
  and a teacher action every `audit_every` new observations. These audits are interventions,
  not independent student validation.
- **Recovery:** teacher control after a qualifying batch falls below `demote_success`, or after
  `failure_limit` completed failures without an intervening independent success. Assisted
  success does not clear this count; aborted episodes do not increment it.

Trial promotion requires `promotion_patience` consecutive qualifying batches; recovery requires
`recovery_patience`. Each batch's Wilson lower bound must be at least
`max(promote_success, teacher_success - teacher_margin)`. A batch in the gap breaks the promotion
streak but does not demote primary control. Startup's batch does not also count toward trial
promotion. Demotion uses the observed rate, with a lower threshold than promotion.

Evidence belongs to **one frozen policy version**. Repeated deterministic starts under different
run IDs cannot satisfy patience: supply stable start/condition IDs and disjoint batches. Distinct
IDs are a caller attestation, not proof of independence. Report statistical limitations of
correlated starts/tasks and repeated validation; Wilson bounds here are a gating heuristic,
not a sequential confidence guarantee. Held-out final test results must never enter this API.

A transient high/invalid uncertainty or unfamiliar state latches teacher intent without changing
the competence phase. Return requires `return_patience` consecutive **new** observations at or
below `uncertainty_return_threshold`, no unfamiliarity, and an eligible trial/primary phase.
A value between the return and takeover thresholds resets that streak. Polling a paused
observation cannot advance either cadence or hysteresis. A worsening signal during polling can
revoke student intent. Revalidation can restore primary eligibility while this latch still
requires low-signal observations before student actions resume.

## Failure handling and environment adapter

`Decision.owner` is exactly `student`, `teacher` or `hold`. Only its `action` may be executed.
A teacher request is intent, not an executable teacher action: ownership remains `hold` while
waiting. Never execute both the student's proposal and a later teacher response.

The module rejects mismatched request/context IDs, expired requests, future/old action timestamps,
actions predating the request, unacceptable payloads and duplicate dispatch for an observation.
At the deadline (`now >= deadline`) the request expires, even if a response arrives on that poll.
Wrong request IDs do not consume a valid current request. Observation/version changes cancel the
old request. Response errors/timeouts/unavailability do not fall back to a rejected student action.
An eligible acceptable student action can execute when the teacher is unavailable.

A hold has explicit environment semantics:

- `HoldRequest(kind="pause", ...)`: only when the adapter guarantees that simulation and action
  execution do not advance while waiting. Poll with advancing local time. Never call `env.step`
  with a zero vector or repeat an old action as a substitute for pause.
- `HoldRequest(kind="stop", ...)`: abort the rollout through an environment-supported stop/reset
  path. With no pause support, a teacher wait emits stop without launching a request. If pause
  support disappears, any pending request is discarded.

`handoff_runtime.resolve_robot_handoff` implements this contract for the synchronous LIBERO
worker: it takes a private observation snapshot and makes the teacher call while the caller
is blocked, without issuing a simulator step. A failed or late response returns a hold with
no action; the evaluation adapter records an abort and resets the episode. This capability
depends on this stepped simulator and its single caller. It does not establish a pause or
emergency-stop capability for a physical robot or an independently advancing environment.

Timeouts, errors, invalid teacher actions, loss of availability and duplicate-dispatch holds are
terminal for that observation. Record an abort (`completed=False`) and reset the rollout; do not
invent a new observation ID to retry against the unchanged scene. A pending hold is retryable
only by polling its same observation. A rejected unrelated response may be followed by the real
response before the deadline. Adapter exceptions must abort/hold the rollout, never bypass the
controller. Bound transport calls too; this controller cannot interrupt a blocking `teacher.act`.
If an environment step fails after dispatch, abort; never blindly retry the dispatched action.

There is **no formal safety guarantee**, calibrated failure probability, or real-time guarantee.
One-owner dispatch depends on a single serialized environment writer that obeys these decisions
and completes an action chunk before accepting another one.

## Integration and evidence boundaries

`experiment.evaluate` uses the runtime adapter for robotics handoff. Teacher control uses one
action sample through `teacher.act`; distributional training labels still use K≥2 samples.
The controller rejects stale or repeated contexts, and the runtime preserves malformed
uncertainty values for conservative arbitration instead of coercing them to low risk.
Training `AsyncLabeler` requests remain separate from action authority. Pure OPD collection
is student-controlled. The robot collector rejects the older mixed-policy collection path;
its legacy arbitration is not a substitute for this runtime. Mixed-policy collection remains
available only for toy diagnostics.

`qualify_validation` submits explicit student-only `ValidationResult` batches. Validation IDs
identify stable starts; runtime episode IDs identify individual attempts. Installing new weights
requires a new policy version and fresh evidence. Allocate enough disjoint held-out conditions:
ten validation starts cannot justify a 20-episode minimum, much less repeated promotion. Do not
lower thresholds to force a transition or recycle final-test starts.

Persist controller JSON alongside the exact checkpoint reference. Begin each matched benchmark
comparison from a fresh copy of the same validated controller state; within a handoff run,
completed deployment failures may demote it. Report this adaptation, preserve the training RNG,
and never submit final-test outcomes as promotion validation. The long-run preflight hashes the
handoff controller, runtime adapter, label/replay implementation and native environment/action
protocol as well as model code: changing them invalidates earlier qualifying evidence.

Before comparing latency, document the observation boundary and measure through command dispatch,
including preprocessing/encoder/inference, arbitration and any required teacher wait. The current
evaluation adds encoder time but stops its `latency_ms` timer before `execute_action` and simulator
RPC dispatch. Its `all` summary also includes holds with no executed command. It therefore does
not yet provide the complete observation-to-issued-command measurement in the proposal. Report
late-command fractions over executed commands by owner, holds/aborts separately, and simulation
and episode wall time separately. These measurement gaps do not change the controller's
qualification requirements or establish a real-time guarantee.

Pseudocode for the adapter (no change to shared files is bundled):

```python
signal = ControlInput(episode_id, observation_id, version, time.monotonic(),
                      uncertainty, unfamiliar, teacher_available, supports_pause,
                      checked_student_candidate)
decision = controller.decide(signal, completed_teacher_response_or_none)
if decision.owner == "hold":
    environment_adapter.apply_hold(decision.hold)  # explicit pause or abort
    if decision.teacher_request:
        transport.submit(decision.teacher_request, immutable_observation)
    # Poll the same observation if pending; abort/reset for terminal conditions.
else:
    observation, done, success = env.step(decision.action)  # the only control writer
    observation_id += 1
# At episode end, including an aborted timeout:
controller.observe_episode(success, episode_id=episode_id, policy_version=version,
                           teacher_assisted=actual_teacher_steps > 0, completed=completed)
```

Compatibility: `choose(uncertainty, unfamiliar) -> (actor, reason)`,
`observe_validation(successes, count, policy_version)`, `observe_episode(success)` and snapshot
entry points remain available. `choose` is **intent only**: it cannot enforce availability,
timeouts or payload freshness and does not emit dispatch telemetry. Aggregate validation retains
its historical caller assertion of student-only provenance and one batch per increasing version;
it now resets evidence on version changes, so it cannot accumulate primary promotion across
checkpoints. Deployments must migrate to the explicit interface. Old unversioned controller
snapshots migrate conservatively to startup and require fresh evidence.

## Calibration and eventual LIBERO evaluation

`scripts/bootstrap_pear_handoff.py --natural-risk-inputs` explicitly opts into two
observed risk inputs. The default diagnostic retains its prior behavior. The
optional adapter fits the existing `SupportMonitor` only on the selected,
verified checkpoint's unique TRAIN feature rows; demonstrations count once and
each K2 observation counts once. It does not fit the student's normalizer or use
validation/test features. A separate empty-close cue requires an immediately
preceding confirmed raw CLOSE (`width < 0`), measured native command `-1`, and a
current gripper gap of at most **0.5 cm**. The previous-transition binding and
confirmed execution ledger must agree with the current observation. Invalid or
stale context aborts before a teacher request or robot action.

Support, empty-close and injected-fixture flags are logged separately and combined
only into the existing `unfamiliar` input. Admission, return patience, hysteresis,
teacher query limits and single-owner dispatch are unchanged. The empty-close
event is immediate, not an additional persistent latch; later HOLD actions do not
re-emit it. PEAR still chooses any recovery action.

An [archived-data regression](assets/pear-empty-close-risk-regression-summary.json)
on all 55 frozen500 TRAIN0/1/3 observations reproduced the prior 20 support flags
exactly. The sole additional cue occurred before TRAIN1 turn6/native step64,
after a confirmed CLOSE left a 0.4 cm gap: nine decisions before its first support
flag. Neither contact-sized grasp produced that cue. This was offline analysis,
with no live handoff, new rollout, teacher query or optimizer update. A thin
object or intentional empty closure can trigger it, and a large gap can reflect
an obstruction rather than a secure grasp. It is not an object-possession
classifier, qualification evidence or demonstrated teacher recovery.

The existing `Student.act` reports normalized categorical entropy or clipped mixture action
standard deviation. Neither is calibrated epistemic uncertainty. `SupportMonitor` is a feature
range heuristic, not a validated OOD detector. The frozen SmolVLM encoder does not change these
limitations. This controller treats these as heuristic signals, rejects nonfinite/out-of-range
values, and makes all thresholds configurable.

Provisional defaults: takeover >0.75, return <=0.5 for 3 new observations, 5-second teacher timeout,
1-second action age, 20 episodes per batch, promotion lower bound >=0.8 and within 0.15 of the
teacher baseline, demotion rate <0.6, two good batches for promotion/recovery. These are **not
calibrated robotics settings**. A slow PEAR configuration may time out at the provisional deadline.

Calibration must use real frozen checkpoints and matched task conditions: collect student-only
trajectories, uncertainty/OOD flags and actual task outcomes; predefine a failure horizon; inspect
failure frequency by signal bins and uncertainty coverage; assess candidate takeover/return
thresholds and patience on separate calibration/validation starts. Include low-signal failures,
high-signal successes, action validity, teacher availability and latency distributions. A
single uncertainty scale may not transfer between tasks, encoder revisions or action heads.
Choose teacher deadlines/action ages against measured response tails and the environment's ability
to pause. Freeze settings before final tests. Measure the teacher baseline with uncertainty too;
the gating code currently uses its point estimate. Correlation alone does not establish that an
intervention would prevent a failure; test that in matched handoff runs.

Compare **student-only**, **teacher-only**, and **handoff** on the same untouched task/start sets,
checkpoints, action bounds, horizons and simulator budgets. Report, per task and aggregated:

- Task success/attempts with uncertainty intervals; aborts and causes separately (do not silently
  exclude timed-out attempts from success denominators).
- Teacher requests, teacher-executed actions / all executed actions, and episodes with at least
  one executed teacher action / all attempts. Startup teacher control is distinguishable from a
  student-to-teacher intervention; report periodic audits separately by decision reason.
- Student/teacher switches per episode, pause/stop counts, recovery phase episodes, interventions
  followed by student return, and terminal successes/failures/aborts after interventions. These
  terminal outcomes do not establish causal recovery and never qualify as student-only evidence.
- End-to-end and teacher round-trip p50/p95/p99 latency, timeout/error/stale-response counts,
  configured deadline misses, and episode wall time, separated by control owner.

`metrics` holds cumulative counts; `events` is bounded by `event_history_limit` (default 1000).
Drain/export events using their monotonic `sequence` each tick; do not rely on the bounded ring
for full latency quantiles. `transitions` retains phase history including version and reason.
`control_switches` counts changes between **executed** student/teacher owners within an episode,
ignoring intervening holds. `intervention_started` means executed teacher action after student
control, including audits; `intervention_returned` means student execution resumed. Episode events
record intervention counts and whether the last intervention remained unreturned. Assisted
provenance is deliberately broader than actual teacher execution (teacher intent or hold also
excludes an episode from independent success evidence); use `teacher_executed_episodes` for the
actual intervention-rate denominator. Counts describe dispatches; the adapter must log execution
acknowledgments/failures and robot outcomes too.

Snapshots retain evidence, phase, counters, latch, metrics and episode provenance, but never
in-flight requests/actions, ownership, or the old clock origin. Restore begins with owner `hold`.
If saved mid-episode, report that attempt as aborted and reset the environment before proceeding;
resuming or reporting that episode as completed is rejected. This is not simulator-state restore.
Only load trusted local snapshots; schema checks do not authenticate their provenance.

## Independent validation commands

From the repository root:

```sh
PYTHONPATH=src .venv/bin/python -m pytest tests/test_handoff.py -q
PYTHONPATH=src .venv/bin/python examples/handoff_harness.py --output /tmp/handoff-controller-tests.json
.venv/bin/ruff check src/ssr_opd/handoff.py tests/test_handoff.py examples/handoff_harness.py
```

The harness also accepts `--signals /path/to/signals.jsonl`. Each line has `kind` equal to
`activate` (activate_policy fields), `validation` (ValidationResult fields), `episode`
(observe_episode fields), or `tick` (ControlInput fields plus optional `response`). A tick can
name `request_alias`; later response `request_id` may reference that alias, making recorded
sequences independent of freshly generated request UUIDs. JSON action arrays become tuples.
All timestamps must already share a local monotonic timeline. This replays supplied signals;
it does not reconstruct environment dynamics or validate a trained policy.

The built-in scenario asserts startup/trial/primary/recovery transitions, hysteresis, delayed
teacher response, stale/duplicate rejection, stop on unavailability, timeout and independent
restoration. Its report explicitly says `kind="controller_tests"` and
`learned_robotics_performance=false`. Unit tests additionally cover validation provenance,
version changes, insufficient evidence, action validity, clock checks and state schema rejection.

## Verification record

### Separate simple LIBERO pilot

`simple_handoff_eval.evaluate_simple_handoff` evaluates the separately named numerical-teacher
experiment without changing the PEAR gate. Its default plan is fixed before results: training
starts 0–9, qualification starts 10–39 in three disjoint batches of ten, and matched final starts
40–49. It uses a frozen policy version and checks that the in-memory weights remain unchanged.
The modest pilot settings are `promote_success=0.70`, `teacher_margin=0.30`,
`demote_success=0.50`, and two promotion batches after startup. These are not the stronger
general defaults or a safety guarantee. The teacher baseline must complete all qualification
starts and meet the same 0.70 success threshold before any student batch can qualify.

Startup teacher control is recorded separately on training start 0. Final teacher-only,
student-only and handoff results use the same held-out starts. An optional harder-condition
factory must have a description declared before evaluation and is tested separately with all
three actors; its outcomes cannot promote the student. Recorded interventions and subsequent
successes are descriptive outcomes, not a causal recovery estimate.

Final nominal and challenge evaluation is skipped when qualification does not reach student
primary, preserving starts 40–49 while a failed candidate is being tuned. The report returns
`nominal=null`, `challenge=null` and `test_evaluation_performed=false`. An explicit
`evaluate_tests_when_unqualified=true` diagnostic opt-in consumes those starts and is recorded
as such; it must not be mistaken for an untouched final test set afterward.

Reports distinguish dispatches from confirmed executed actions. Invalid native counters,
simulation errors and incomplete macro-budget rollouts cannot qualify; attempted episodes
remain in the success denominator. Unit-test environments are explicitly marked `unit_test`
and cannot produce `native_robotics_evidence=true` through this evaluator's normal test path.
This module does not itself train a policy, qualify a PEAR long run, or claim a successful task.

The simple baseline's uncertainty value is a heuristic, not a learned failure/OOD score.
With one mixture component, fixed arm standard deviations
`[.01, .01, .01, .002, .002, .002]`, and gripper values in `{-1, 0, 1}`, its
`sqrt(mean marginal variance)` is at most about 0.378. The inherited 0.75 uncertainty
takeover threshold is therefore unreachable for this policy. Qualification, periodic audits,
explicit unfamiliarity flags and completed-failure demotion still operate. The separate
injected-risk demo exercises an explicitly supplied unfamiliarity flag, not learned uncertainty
or OOD detection. No frozen threshold is changed to manufacture an intervention; calibration
of a useful deployment risk signal requires a separate experiment.

Local CPU-only checks on 2026-11-29: **81 focused controller tests and 16 existing experiment,
robot-rollout and export tests pass (97 total)**. Ruff checks pass for the three Python files
owned by this work. The existing
regressions include student-only collection, validation that never queries the teacher, and
checkpoint/resume equivalence. The synthetic harness passes its assertions; its two control
switches and successful mock intervention are controller behavior, **not learned robot results**.

Subsequent CPU regression tests exercise the real runtime/controller with controlled teacher
responses, including deadlines, immutable snapshots, stale contexts, invalid uncertainty and
source-binding rejection. These are integration checks, not measured robotics performance.
Calibrated thresholds, learned LIBERO handoff success/recovery and hardware/real-time behavior
remain unverified. No robot training or teacher generation is required by these tests.
