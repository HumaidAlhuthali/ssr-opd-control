# Controlled LIBERO distributional OPD baseline

This experiment isolates action-distribution learning and teacher/student handoff in native LIBERO physics. A frozen numerical controller supplies an explicit action distribution; a small, freshly initialized MLP learns from states reached by its own actions. Both policies observe privileged simulator state. This establishes a simpler experimental baseline alongside the separate PEAR-to-vision-student project; success here does not establish PEAR transfer, visual perception, or deployment on a physical robot.

There is no demonstration dataset, behavioral-cloning/DAgger warm start, pretrained student policy, or compute scheduler. The numerical controller is hand-written rather than a learned expert. Its deterministic task competence is checked separately before training; those teacher rollouts never enter the training replay.

## Task and observation contract

The adapter is [simple_libero.py](../src/ssr_opd/simple_libero.py), backed by native LIBERO/MuJoCo and PEAR's motion controller. `cream_cheese` and `butter` use the original LIBERO object-task success predicates. `reach_cream_cheese` is a **custom reaching subtask**: move the end effector within 1.2 cm of a point 14 cm above the object. It is not a pick-and-place success. `plate_push` remains an unsuccessful teacher diagnostic and is not a qualified task.

The `privileged-libero-state-v2` schema has 33 fields: task identity; robot position, sine/cosine orientation, gripper width and native actuator command; object and goal positions; relative positions; initial object height; measured grasp contact; and object quaternion. Teacher and student receive the same relevant state information. The teacher checks that its context reproduces the student's feature vector exactly. No teacher action, hidden controller phase, outcome label, or remaining-horizon clock is appended to the student input.

Privileged object poses, goal geometry and contact measurements make this substantially easier than image-based robotics. The student uses neither camera pixels nor a VLM. The same fields would require an independently validated sensing system outside the simulator.

The current numerical teacher is identified as `smooth-approach-carry-v3`. It computes its next command from the current measured state. Approach height changes continuously with planar error. During carrying, horizontal transport starts after 4 cm of object lift and blends to full strength over the next 8 cm. Grasp and release remain discrete decisions. Teacher revisions change the learning target: V3 pilots start fresh, without mixing V2 labels or weights.

## Exact conditional objective

For each visited state `s`, the teacher specifies

```
p_T(a, g | s) = Normal(a; mu_T(s), diag(sigma_T²)) × Categorical(g; q_T(s))
```

Here `a` has six normalized arm coordinates and `g` is CLOSE, HOLD or OPEN. The student has the same single-Gaussian/product-categorical family. [gaussian_opd.py](../src/ssr_opd/gaussian_opd.py) computes the exact forward KL, summing the arm coordinates and gripper classes and then averaging over the supplied states:

```
KL(T || S) = sum_j [log(sigma_S,j / sigma_T,j)
                   + (sigma_T,j² + (mu_T,j - mu_S,j)²) / (2 sigma_S,j²) - 1/2]
            + sum_g q_T,g log(q_T,g / q_S,g)
```

The reference measure is six-dimensional Lebesgue measure times counting measure on the three gripper classes. Teacher parameters are supplied directly and detached; there is no sampled-teacher approximation, text-token likelihood, mixture-KL approximation, or gradient through the environment. The teacher's gripper probabilities are currently one-hot, so that term reduces to categorical cross-entropy.

This is exact KL for the **pre-clipping command distributions**. XYZ coordinates scale by 20 cm and RPY coordinates by π radians. The shared execution codec clips normalized commands to `[-1, 1]` and interprets the gripper class as close/hold/open. Hard clipping is not invertible; the implemented objective is not an analytic KL between the resulting clipped distributions or the robot's physical trajectories.

The pilot fixes teacher and student standard deviations to `[.01, .01, .01, .002, .002, .002]`: 2 mm per XYZ axis and approximately 0.36° per rotation axis. With equal fixed covariance, the Gaussian KL reduces to variance-weighted squared mean error. The policy learns conditional arm means and gripper probabilities; it does **not** learn state-dependent arm variance, multimodality, or epistemic uncertainty. Changing this covariance also changes the relative weighting of arm errors and gripper loss. Low reported action spread cannot establish competence or detect all unfamiliar states.

The optional `--separate-gripper-body` setting gives the categorical head its own two-layer MLP with the same inputs. It retains the single-Gaussian/product-categorical family, teacher parameters and exact joint KL. The arm and gripper have disjoint trainable parameters; each parameter group is clipped independently to gradient norm 5 before the shared Adam step, preventing a large arm gradient from rescaling the gripper update. This is an architecture/optimization change, not a label or loss-weight change. V4 uses this architecture; the qualified V2 reach checkpoint and its frozen source remain unchanged.

## Collection and replay

[run_simple_libero_opd.py](../scripts/run_simple_libero_opd.py) initializes a two-hidden-layer, 128-unit Tanh student with zero arm-mean outputs. Relative-position features are divided by 0.1 m and orientation sine features by 0.1; other fields retain their declared units. These scales are fixed in advance, not estimated from validation/test observations.

At each collection step, the frozen teacher labels the pre-action state with its distribution parameters. The student samples a command and executes it. The collector accepts the transition only after the simulator confirms native progress and student ownership. Thus the training states come from student behavior, even when the teacher would choose a different action. A label means one visited state with its full distribution parameters, not one sampled teacher command.

Each collection phase freezes the current student, gathers its batch, then performs a bounded number of Adam updates. Defaults use minibatches of 64: half sampled uniformly with replacement from the newest batch, half uniformly from earlier student-state replay. The first iteration uses only its new batch. Earlier replay is capped at 8,192 states with FIFO eviction. These are explicit recent/history weights, not uniform weighting over all collected states. They also mean the optimization state distribution includes earlier student policies; no importance correction makes it the exact current-policy occupancy distribution. The conditional KL remains exact at each supplied state.

Teacher-only diagnostics and handoff evaluations are separate from collection. Their actions and visited states are not inserted into replay. The run records per-transition task/trial/episode identities, student actions, policy-update counts and native counters, alongside batch arrays, model/Adam/replay/RNG checkpoint state and source hashes. The optional `--resume CHECKPOINT` continues a matching teacher/protocol/source with inherited optimizer, replay, counts and random state in a fresh output directory; `--iterations` then counts additional rounds. It begins new simulator episodes rather than restoring an in-flight physics state. Continuation must retain the teacher variant; changing it is a new experiment.

Resume checks the fixed normalization metadata against both its declared schema and saved tensor buffers, and requires the exact runner source hash by default. A reviewed, compatible runner-only migration can name the prior 64-digit digest with `--resume-from-runner-sha256`; the old and new runner hashes are then recorded explicitly, and all teacher, model, collection and normalization checks still apply. This option does not authorize arbitrary code changes. CPU tests compare two uninterrupted rounds with one round plus one resumed round, including model/Adam state, replay, Torch and NumPy generator states, episode indices and sampled collection actions. They do not establish cross-device or MuJoCo bitwise reproducibility.

## Reproduce a bounded pilot

Run from the repository root. First prepare the pinned simulator dependencies if they are not already installed:

```bash
uv sync --locked --python 3.11 --extra dev
uv run python scripts/setup_robotics.py
```

This downloads simulator/source dependencies, not a PEAR teacher model. The learner and numerical teacher run on CPU; no remote inference endpoint is needed. On macOS the simulator Python is `.venv-sim/bin/python`. On Linux, use `external/pear-work/envs/libero/bin/python`, or the exact `simulator_python` written to `runs/local-robotics.json`.

For a fresh, bounded full-task pilot on an already prepared macOS environment:

```bash
uv run python scripts/run_simple_libero_opd.py \
  --tasks cream_cheese \
  --output runs/simple-cream-cheese-new \
  --pear-root "$PWD/external/pear" \
  --simulator-python "$PWD/.venv-sim/bin/python" \
  --iterations 11 --labels-per-task 64 --updates-per-iteration 300 \
  --batch-size 64 --recent-fraction .5 --replay-capacity 8192 \
  --action-std .01 .01 .01 .002 .002 .002 --seed 7 \
  --separate-gripper-body
```

Choose a new empty output directory. This matches the cream-cheese experiment's 11 total training rounds (originally eight rounds plus a three-round continuation). Use `butter` for that separate experiment, or `reach_cream_cheese` for the explicitly named reaching subtask. A single-task run has a maximum of 704 new student-state labels and 3,300 updates with these settings. It first requires a 3/3 deterministic teacher diagnostic on training starts 0–2. Training stops early when the deterministic student also reaches 3/3 on those starts. This stopping rule is a learning diagnostic, not held-out qualification or a guarantee that a rerun will pass it.

Preserve the source tree used for a run and its `source_hashes.json`; the current teacher must not be substituted when reproducing older checkpoints. The separate evaluator verifies the training adapter/model source hashes before creating a simulator:

```bash
uv run python scripts/evaluate_simple_libero.py \
  --checkpoint runs/simple-cream-cheese-new/checkpoint.pt --task cream_cheese \
  --output runs/simple-cream-cheese-new-heldout --max-macros 280 --check-only

uv run python scripts/evaluate_simple_libero.py \
  --checkpoint runs/simple-cream-cheese-new/checkpoint.pt --task cream_cheese \
  --output runs/simple-cream-cheese-new-heldout --max-macros 280
```

Run these against the matching frozen training source. `--check-only` performs CPU validation without simulator steps or an output directory. The evaluation command makes no labels or optimizer updates. Its 280-macro cap allows the native 280-step object-task horizon to finish even for tiny commands; native simulator limits remain authoritative. The training runner's optional `--evaluate-handoff` uses the module's 220-macro default instead, so record that difference rather than pooling the two protocols.

Fast software checks, independent of a real simulator rollout:

```bash
uv run pytest -q tests/test_gaussian_opd.py tests/test_simple_libero.py \
  tests/test_simple_handoff_eval.py tests/test_evaluate_simple_libero.py
```

## Disjoint evaluation and handoff

Training uses starts 0–9. Validation uses 10–39, partitioned into three disjoint batches of ten; final tests use 40–49. The frozen student's weights, specification and checkpoint identity are bound to the evaluation. Training-start checks and the teacher-owned startup demonstration on start 0 cannot qualify it.

The numerical teacher first runs all 30 validation starts. All must complete, and its observed success rate must be at least 0.70. Student validation is then completely unassisted: no teacher actions or holds. Aborted/truncated episodes cannot be submitted as completed qualification evidence, and repeated episode IDs cannot manufacture additional evidence.

The pilot handoff settings are declared before outcomes: promotion threshold `max(0.70, teacher_success_rate - 0.30)`, demotion threshold 0.50, and two consecutive qualifying validation batches for promotion. Qualification compares the promotion threshold with the Wilson lower bound using `z = 1.96`, not raw success rate; 10/10 has a lower bound of approximately 0.722, while 9/10 is approximately 0.596. A sufficient first batch leaves teacher startup for assisted trials; consecutive passing evidence can then authorize student-primary control. Deployment outcomes can demote but cannot promote a policy or replace held-out validation. These finite-start pilot criteria do not establish reliability outside the task's sampled reset distribution.

By default, failed qualification leaves the final test starts untouched. A qualified checkpoint is evaluated as teacher-only, deterministic student-only and handoff on matched test starts. The report separates actual control owners, teacher calls, holds, successes, native counts, truncations and failures. Handoff success with teacher assistance is not student-only success. A nominal evaluation without a declared recovery challenge does not demonstrate recovery from perturbations; intervention outcomes are descriptive rather than causal estimates. This pilot gate is separate from the blocked PEAR long-run gate.

## Evidence snapshot: 2026-11-30

| Experiment | Measured outcome | Interpretation |
| --- | --- | --- |
| Frozen V2 `reach_cream_cheese` | 3/3 training starts after 600 updates/128 labels; 30/30 unassisted validation starts; 10/10 final student-only test starts with zero teacher queries | Qualified custom reaching behavior with privileged state; not full pick-and-place |
| Frozen V2 `butter` | 0/3 training starts after 2,400 updates and 512 labels | Full native task not solved |
| Fresh V3 butter pilot | 0/3 training starts after 2,400 updates and 512 labels | Full native task not solved; failure diagnosis continues |
| Fresh V3 cream-cheese pilot | 0/3 training starts after 2,400 updates/512 labels | Full native task not solved by this older architecture |
| V4 cream cheese, independent gripper network | 3/3 training starts; 30/30 unassisted validation; 10/10 final student-only tests after 3,300 updates/704 labels | Qualified native pick-and-place policy; privileged numerical teacher, not PEAR |
| V4 butter, independent gripper network | 10/10 training starts; 30/30 unassisted validation; 10/10 final student-only tests at 4,800 updates/1,024 labels | Qualified native pick-and-place policy; earlier candidates were rejected before final testing |

The reach evidence is in [its learning curve](../runs/tonight-20261130/simple-reach-pilot-v2/learning_curve.json) and [counts](../runs/tonight-20261130/simple-reach-pilot-v2/progress.json), using [the frozen V2 source](../runs/tonight-20261130/simple-pilot-source-v2).

The [frozen reach evaluation](../runs/tonight-20261130/reach-heldout-v2/evaluation.json) promoted the student to PRIMARY. Teacher-only, student-only and handoff each achieved 10/10 on matched final test starts. Handoff executed 19 student moves and one teacher move; student-only evaluation made zero teacher queries. This validates the named numerical-state reaching subtask and nominal handoff. No recovery challenge was run, so recovery remains unproven.

The [V2 butter control audit](../runs/tonight-20261130/butter-v2-control-audit/diagnosis.json) recorded an actual grasp, a maximum 15.39 cm object lift and partial transport, followed by a stall 7.71 cm from the goal at the full 280-native-step horizon. Two held-object states only 0.786 mm apart received teacher XY targets of `[0, 0]` versus approximately `[-5.67, +6.30]` cm across a hard height switch. Only 18 of the 123 HOLD-labeled training states requested transport. The [learning audit](../runs/tonight-20261130/butter-v2-control-audit/learning-causal-summary.json) also found a final student Z command below the motion controller's tolerance, while uncertainty remained low. These observations motivated the identified V3 smooth-carry teacher and fresh labels; they do not prove the revision solves pick-and-place.

The [cream-cheese evaluation](assets/simple-cream-cheese-v4-evaluation-summary.json)
uses native LIBERO success: teacher validation was 29/30; student validation was
30/30. Teacher-only, student-only and handoff each passed 10/10 final starts.
Student-only used 119 student actions and zero teacher queries; handoff used
104 student actions and nine teacher audit actions. The policy has 43,792
parameters, includes its fixed input normalization, and consumes simulator state.
[Watch the learned student](assets/simple-cream-cheese-student.mp4).

The [final butter evaluation](assets/simple-butter-v4-evaluation-summary.json)
also achieved 30/30 unassisted validation and 10/10 final student tests with
zero teacher calls. Teacher-only and handoff passed 10/10. Handoff executed
113 student moves and ten teacher audit moves. Earlier 3,900- and 4,200-update
candidates scored 18/30 and 27/30 on validation and were rejected. The same
validation split was reused for model selection; final starts 40–49 were
untouched until the 4,800-update checkpoint qualified. These are separate
task-specific policies, not one jointly trained multitask policy.

[Watch the butter student](assets/simple-butter-student.mp4).

A separate [injected-risk handoff drill](assets/simple-cream-cheese-risk-handoff.json)
on training start 0 executed student actions at commands 0–1, teacher actions
at 2–4, and student actions at 5–7, ending in native task success. The risk flag
was explicitly injected at command 2; no failure, hazard detection or calibrated
uncertainty was inferred. The original thresholds and three-observation return
hysteresis were preserved. This is an observed control-switching mechanism,
not evidence of recovery from a physical perturbation or a causal safety gain.

The [butter drill](assets/simple-butter-risk-handoff.json) likewise completed
native placement after student commands 0–1, teacher commands 2–4, and student
commands 5–10. It used the same explicitly injected signal and unchanged
return hysteresis. Neither drill contributes qualification evidence.

Qualified numerical-teacher cream-cheese and butter inference graphs are retained
locally with
checkpoint-bound metadata and native integration records. Each graph is
229,371 bytes and includes normalization. Reloaded graphs matched checked
replay inputs exactly and each completed one training-start native episode
without teacher calls. These are integration checks, not extra held-out scores
or evidence of microcontroller deployment.

Plate pushing remains experimental. Its isolated smooth teacher passed 3/3
training starts; the learned policy reached 2/3 at 3,600 updates/768 labels,
then regressed to 0/3 at the final bound of 4,200 updates/896 labels. The earlier
checkpoint and the failed continuation are both preserved. No plate validation
or final tests were consumed, and the experimental teacher variants were not
substituted into the qualified pick-and-place source bundles.

The [V3 offline capacity diagnostic](../runs/tonight-20261130/butter-v3-gripper-capacity/report.json) motivated the independent categorical branch. On the same 512 existing student-state labels, 1,000 categorical-only updates to a frozen-body head still misclassified every one of 215 CLOSE states in the recorded training-start trace. An independently trainable copy of the categorical body/head fit all 42 replay CLOSE labels and classified all 215 recorded CLOSE states correctly, while leaving the original arm weights unchanged. Those are fitting and recorded-state checks, not new closed-loop success evidence; the replay still contained no release-state labels.
