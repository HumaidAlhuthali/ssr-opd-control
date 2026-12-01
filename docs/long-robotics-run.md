# Longer LIBERO OPD experiment

## Current rerun decision, November 30

**Do not start another long run.** The original process failed at 2:50:09 PM
Eastern in its deferred teacher baseline because a teacher generation did not
finish normally. It completed 1,200 updates and 384 labels, but no final
teacher/handoff evaluation.

The latest corrected offline candidate learns observation-dependent actions
(held-out conditioning gain 52.85, 95% interval [33.55, 70.30]), but has 5.84 cm
held-out translation RMSE. Both deterministic and sampled student-only checks
failed trial 0 at the full 220-native-step horizon. Zero teacher queries and
zero optimizer updates occurred in these evaluations. Evidence is under
`runs/diagnostic-20261130/fixed-candidate-oldfeatures-v1` and
`runs/diagnostic-20261130/fixed-candidate-robot-eval-v1`.

The replay has no teacher CLOSE targets from an open gripper. The next work is
to validate the teacher's actual closed-loop control, collect a small bounded
batch of fresh student-visited observations, and verify real manipulation
before any long rerun. Raw images and context must be preserved. A teacher-only
diagnostic was retrieved after access was restored: it approached/closed but
repeated CLOSE and reached its 12-action diagnostic cap without success.
A one-request comparison with actual execution history instead produced lift
actions, but its subsequent full-horizon rollout failed: 17 actions, 220 native
steps, zero successes, and no aborts. The teacher closed empty fingers and
mistakenly inferred that it held the bowl. Reasoning and action-clipping
diagnostics are isolating those failures before student collection. See
[robotics status](robotics-status.md) for the evidence. No passing preflight
report exists.

The later xhigh/history4/controller-contract teacher trial also failed. It
aborted on request five after four actions and 46 native steps: the first sample
completed a CLOSE in 1,074 tokens, but the unused second sample hit the 6,000-token
limit, so no action from that request executed. A paired medium-reasoning query
on the same observation returned two completed CLOSE actions. A separate native
diagnostic replayed the approach exactly, executed the recorded close, and added
a scripted +20 cm HOLD lift; **no object moved**. That physics check made zero
new teacher queries, labels, or student updates. The scripted lift does not count
as teacher control or task success. Evidence is retained under
`runs/diagnostic-20261130/teacher-xhigh-contract-01-remote`,
`teacher-medium-contract-turn004-01`, and `teacher-close-native-v1`.

Control-only requests now use `PearTeacher.act()` with `n=1`; baseline, handoff,
rollout, and teacher-control diagnostic paths use the same action distribution
without generating unused alternatives. Invalid or truncated responses still
fail without retry or filtering. Distributional `label()` requests remain
K >= 2 (`teacher_samples=2`), and pure OPD still labels student-visited states.
Teacher-owned training collection retains its existing full K-sample request
for both selected execution and replay. The change does not establish a
competent teacher or student. No corrected online student run, new student
optimizer updates, or new long run has been started by these latest diagnostics.

The frozen source passed **616 tests**, with three opt-in simulator tests
skipped, and Ruff passed across source, scripts, and tests. The verification
logs are `runs/diagnostic-20261130/full-test-n1-act.log` and
`runs/diagnostic-20261130/full-ruff-n1-act.log`. These checks validate code behavior;
the independent successful robotics pilots required for a long run are still
missing.

## Bounded diagnostic continuation

`scripts/diagnose_student_online.py --checkpoint CHECKPOINT` remains a weights-only
start with new replay, optimizer, and counters. Its separate, mutually exclusive
`--continue-from RUN_DIR` restores the verified learner state: weights, complete
replay, Adam moments and cumulative update count, calibration, and training RNG.
The simulator starts a new episode; this is not a physics-state resume.

Continuation requires a fresh output directory, unchanged configuration and
teacher sampling/history protocol, matching source hashes, and a completed
continuation-ready parent. Every ancestor checkpoint, trace, and raw replay
record is verified, including original camera and target blobs. Failed or
incomplete segments cannot continue, and old checkpoints lacking the required
bindings cannot be silently upgraded. Evaluation leaves the saved training RNG
unchanged; calibration is not refitted and covariance is not reheated.

Each explicit continuation is capped at **16 new labels and 1,600 new updates**;
the entire lineage is capped at **64 labels and 6,400 updates**. Reported segment
counts describe new work, while cumulative counts include verified ancestors.
The interface has passed local tests, including exact next-action/update and
Adam-state equivalence. No real robot continuation has been completed, and this
bounded mechanism neither generates a preflight pass nor replaces the long-run
gate below.

## Earlier verified state and blocked rerun, November 30

At **2:34:20 PM Eastern on November 30, 2026**, the original remote experiment
had completed **1,200 optimizer updates and 384 labeled states**. Its final-iteration
student validation completed all 30 episodes with zero successes, zero aborts,
zero teacher queries, and 540 student macro moves; mean episode duration was
72.10 seconds. The original process entered its deferred 30-episode teacher
baseline at 2:33:25 PM, without a completed teacher episode reported yet. The
downloaded diagnostic checkpoint is earlier: completed iteration 11, 1,100
updates, and 352 states. Final student/teacher/handoff test evaluations remain pending. No new
experiment has been launched, and local source fixes have not replaced the
running remote process.

Audit of that downloaded checkpoint identified an action-model mismatch:
PEAR treats negative gripper width as fully close, positive as fully open, and
exact zero as hold. Across 704 teacher samples, 3 request close, 577 hold, and
124 open. The old deterministic student instead closes for every one of the
352 replay observations, including all 264 observations with two hold labels.
Its XYZ commands are nearly constant, and 74.6% of first-layer Tanh activations
are saturated. The replay audit also confirmed that previous completed
validation episodes reached the full 220-native-step horizon; their zero-success
results are not explained by the old short smoke-test cap.

Corrected local source now uses a categorical close/hold/open gripper alongside
continuous arm actions, fitted observation-feature standardization, and an arm
standard-deviation floor of 0.001 in normalized action units. Training,
checkpoint loading, inference, and export share the same representation.
Three real native-simulator checks passed in 29.23 seconds, including measured
open/close gaps and exact hold command persistence.

The final source-bound offline candidate still does not establish useful robot control:
all 63 held-out observations select hold, and translation RMSE against the nearest
teacher sample is 4.23 cm. Its paired episode bootstrap 95% conditioning interval
is [-2.0214, 3.9225] NLL units across seven held-out episodes, so a positive
conditioning benefit is not established. The actual candidate validator rejected
it; source hashes matched before and after the diagnostic. The diagnostic archive
is `runs/diagnostic-20261130`; final evidence is in
`conditioning-final-v2/{report,conditioning,gate-result}.json`. No successful teacher or student
robot pilot has been demonstrated by this offline comparison.

New robotics runs are blocked by a mandatory preflight gate in both
`experiment.run` and the long-run launcher. It checks exact configuration, code,
and candidate checkpoint hashes, the corrected model and fitted normalization,
measured native controller behavior, and held-out conditioning evidence. It
also requires independent teacher and student pilots, each covering at least
three unique training trials with at least one success, no aborts, and the full
native horizon unless success terminates an episode early. Pilots cannot use
validation or test trials. No passing report has been fabricated; the corrected
candidate has not satisfied these requirements.

## Earlier verified progress, November 30 afternoon

At 1:55:52 PM Eastern on November 30, 2026, experiment PID 1067765 and the
sleep-inhibitor wrapper PID 1067763 were alive after 14 hours, 19 minutes, and
19 seconds. The latest progress record, updated at 1:54:41 PM, showed
`collection_started` in iteration 12: **1,100 completed optimizer updates and
382 labeled states**. The final training iteration had completed 30 of its 32
new labels, with one label request pending.

A subsequent independent inspection of
`runs/robot-opd-4090-long/checkpoint.pt` confirmed completed iteration 11,
1,100 updates, and 352 labeled states. Both the minimum and maximum optimizer
step counters were 1,100. Iteration-12 labels in the live progress record are
additional work beyond this saved checkpoint.

Iteration 11 student-only validation completed all 30 episodes with **0/30
successes**, zero aborts, zero teacher queries, and 524 student macro moves.
Mean episode time was 69.9087136 seconds. The full teacher baseline, handoff
qualification, and final student-only, teacher-only, and handoff evaluations
remain pending. No final evaluation JSON files existed at this check. These
observations establish continued OPD training, not task-learning success. This
status check did not change the running job.

## Morning progress, November 30

At 8:43:41 AM Eastern on November 30, 2026, the remote progress record, updated
at 8:43:00 AM, showed active OPD collection in iteration 8: **700 completed
optimizer updates and 255 labeled states**. That iteration had completed 31 of
32 new labels, with one label request pending. The recent log showed no errors.
The experiment PID 1067765 and sleep-inhibitor wrapper PID 1067763 were both
alive at the 8:42 AM check, after 9 hours, 5 minutes, and 58 seconds.

The saved `runs/robot-opd-4090-long/checkpoint.pt`, modified at 8:05 AM and
approximately 1.9 MB, contains completed iteration 7, 700 updates, and 224
labeled states. An independent checkpoint inspection confirmed that every
optimizer step counter was 700. The additional iteration-8 labels are live
progress beyond that saved checkpoint.

Iteration 7 collected 32 states using 32 student macro moves and zero teacher
moves, with 32 teacher label queries, in 2,571.434 seconds. Its student-only
validation completed all 30 episodes with **0 successes**, zero aborts, zero
teacher queries, and 501 student macro moves. Mean episode time was 67.05678
seconds. These results verify running distributional OPD and unassisted
validation, but do not establish task-learning success. The deferred teacher
baseline and final student-only, teacher-only, and handoff test evaluations were
still pending at that morning check. The check did not alter the running job.

## Launch milestones, November 29

The detached launcher started on the Ubuntu PC at approximately 11:36 PM Eastern
on November 29, 2026, with PID 1067763 recorded in its PID file. Runtime setup
and its checks completed. The experiment, PID 1067765, entered the 30-episode
untrained-student baseline at 11:40:17 PM Eastern. Its first progress record
reported zero training labels and zero optimizer updates. By 11:41:35 PM Eastern,
three of thirty baseline episodes had completed at the full 220-native-step
horizon, with zero successes, zero aborts, and zero teacher queries. Labels and
optimizer updates were still zero at that launch-stage check. The earlier
20-update integration run had already completed before this longer experiment
started.

The 206,592-byte source archive arrived through Magic Wormhole. Its SHA-256 was
verified on the PC before extraction, and the preceding source was backed up.
The pinned LIBERO/Mesa installer completed a real camera check with two
512-by-512 views. The teacher's `/v1/models` endpoint returned the expected
`pear-27b-nvfp4-550e58fc-low` model. The CPU learner check then confirmed finite
583-dimensional features, two real camera views, and actual robot motion. Its
one measured encoder call took 3.559 seconds; this is a setup measurement, not a
baseline runtime or task-performance result. `systemd-inhibit --list` confirmed
the OPD sleep block for PID 1067763. Tailscale was disabled without joining a
tailnet.

## Original experiment configuration

`configs/pear_libero_long.json` specifies one task: LIBERO Spatial task 0,
placing the black bowl between the plate and ramekin onto the plate.

- Twelve iterations, 32 newly labeled student-reached states each: 384 states.
- Two stochastic PEAR samples per state: 768 sampled supervision actions.
- One hundred action-head updates per iteration: 1,200 optimizer updates.
- Frozen SmolVLM-256M encoder; CPU learner and simulator, GPU PEAR teacher.
- Training starts 0–9; validation starts 10–39; final test starts 40–49.
- Up to 220 macro commands, with the simulator enforcing the native 220-step
  horizon. Short or no-op commands cannot truncate an episode at 30 macros.
- Pure student-on-policy collection from the first step, with no DAgger phase.

In the original experiment, the teacher validation baseline runs after training,
before handoff qualification and final evaluation. It does not delay the first
optimizer updates. Each saved checkpoint retains its student-only validation
records. Qualification uses three
disjoint batches of ten starts for that same checkpoint; a new checkpoint must
qualify again. The handoff thresholds are unchanged. Promotion is an observed
outcome, not a promised result.

Final student-only, teacher-only, and handoff evaluations each use the ten held-out
test starts. Native camera video is recorded during those evaluations, with no
additional teacher queries just to make demonstration videos. This is a full
episode evaluation of one task, not a benchmark over the whole LIBERO suite.

## Current gated launch interface

The updated launcher requires two explicit arguments:

```bash
bash scripts/start_robotics_long_4090.sh PREFLIGHT_REPORT OUTPUT_DIRECTORY
```

These are placeholders for an actual verified evidence manifest and a fresh
output directory. No passing manifest currently exists. The launcher starts from
the candidate checkpoint covered by the evidence, and checks that its exact
configuration and source still match. Code or checkpoint changes invalidate the
corresponding evidence. Do not launch another job while the original job is
active or bypass the failed candidate/pilot checks.

## Historical launch on the Ubuntu PC, November 29

The original project source was transferred to
the Ubuntu checkout (shown below as `/path/to/ssr-opd-control`), preserving the teacher environments and model
cache and backing up the previous source. The GPU teacher was serving
`pear-27b-nvfp4-550e58fc-low` at loopback port 8000. The following command records
that historical launch; **it is not the updated launch interface**:

```bash
cd /path/to/ssr-opd-control
nohup systemd-inhibit --what=sleep --who=OPD \
  --why='Long robotics OPD experiment' --mode=block \
  bash scripts/start_robotics_long_4090.sh \
  >> runs/robotics-4090-long.log 2>&1 < /dev/null &
printf '%s\n' "$!" > runs/robotics-4090-long.pid
```

This command was already issued on November 29. The updated script rejects its
missing preflight/output arguments; do not reuse it as current instructions.

The one-shot launcher installed project-isolated CPU learner and simulator
environments, checked actual robot motion and finite VLM features, then started
the experiment. It did not schedule GPU work or alter the teacher environment.
Its lock prevents duplicate launches. `systemd-inhibit` requests sleep inhibition
for the lifetime of the detached job, which does not require AnyDesk to remain
connected. After setup, the original run's untrained-student baseline preceded
OPD collection.
Completed optimizer updates must be verified in the experiment progress or
checkpoint, rather than inferred from the launcher PID.

At the integration run's approximate 80 seconds per labeled state, collection
alone would take about 8.5 hours. Setup, validation, and teacher/handoff
evaluation add time; model output length can change the total substantially.

## Evidence and recovery

`runs/robot-opd-4090-long/progress.json` reports actual stage, completed labels,
optimizer updates, and evaluation episode progress. The launcher log is separate
from the teacher server log. Teacher inference alone is not student training.

Each completed iteration writes an atomic checkpoint including optimizer, replay,
RNG, validation history, and baseline status. Final actor results are saved
separately under `evaluation/`; their camera videos are under actor subfolders.
The source archive and hashes, upstream revisions, runtime versions, model
manifest, and quantization-memory patch provenance are retained with the run.

The updated launcher also requires verified evidence for any resumed checkpoint.
A legacy checkpoint cannot bypass the corrected-model and pilot requirements.
The current resume interface is shown below with placeholder paths; it is not
authorization to resume the original checkpoint:

```bash
.venv-learner/bin/python scripts/run_robotics_long.py \
  --config CONFIG \
  --preflight PREFLIGHT_REPORT \
  --output OUTPUT_DIRECTORY \
  --resume CHECKPOINT
```

An interrupted collection restarts from the last completed iteration. A completed
teacher baseline is retained. Final evaluations rerun on resume. Failed or
truncated teacher samples are never replaced with scripted targets. During
handoff, physics is paused for a current-state teacher request; a failed or late
response aborts that episode with no substitute robot command. Results report
these aborts separately from completed episodes.
