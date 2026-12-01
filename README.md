# SSR OPD Control — PEAR-to-vision robot distillation

The requested project is **real PEAR teacher → vision student distributional on-policy distillation and handoff in LIBERO + MuJoCo**. It is **unfinished**: no PEAR-supervised vision student has passed native task qualification, and another long run remains blocked. Start with the distributional objective, skip the DAgger-first stage, and leave the compute scheduler to its separate owner.

The planned main comparison initializes both students from the same PEAR
demonstrations using that distributional objective, as proposed on page 4 of the
project plan. One then learns from teacher-visited states and the other from its
own states. Count the shared demonstration labels in both cumulative label
budgets. This shared initialization and matched PEAR comparison are **not yet
implemented end to end or evaluated**; the completed pure-OPD probes below retain
their original setup and results. Useful PEAR/vision handoff also remains unproven.

## Current PEAR/vision status

The subsequent exact one-transition teacher pilot issued **24 PEAR actions** and
reached **97/280 native steps** without success before its diagnostic request cap.
This was a truncated pilot, not a completed full-horizon failure. The planned
student continuation was withheld: the repaired student remains at **400 updates**.
All five task GPU sessions were confirmed closed; provider-reported usage was
**$6.33** at closeout (not a final invoice), against **$18.95** of conservative
reservations. [Pilot outcome](docs/assets/pear-one-transition-pilot-summary.json).

The completed four-state repair test used **4 student-visited states, 8 actual
BF16 PEAR samples, and 400 updates**. Mean per-axis translation error against all
eight samples fell from **3.69 cm to 0.73 cm on those training states**. The
initial and trained students each failed a separate, complete 280-step LIBERO
trial with zero teacher calls. Fitting works on this tiny batch; learned task
competence and visual generalization remain unproven. No long run started.

The original 1,200-update / 384-state experiment remains at **0/30 validation
successes**. That score belongs to the old model, not the repaired four-state
diagnostic. The latest teacher reference also failed its medium-reasoning trial;
an earlier xhigh reference solved one start, which does not qualify either
protocol or the student.

[Measured fitting result](docs/assets/pear-v5-400-fit.png) ·
[Actual failed student rollout](docs/assets/pear-v5-400-student-failed.mp4) ·
[Detailed short-test evidence](docs/robotics-status.md#latest-bounded-pear-repair-test)

- **Simulator integration available:** real LIBERO Franka physics, two robot cameras, PEAR motion commands, and video recording. A scripted bowl grasp/lift/place check triggers LIBERO's success condition. This is simulator validation, **not learned-policy success**.
- **Implemented:** frozen SmolVLM-256M semantic features, spatial RGB features, continuous proprioception and a confirmed previous transition feed a hybrid Gaussian-arm/categorical-gripper distribution. Exact close/hold/open semantics, upstream macro-action execution, physical feature scaling, raw HTTP provenance, and checkpoint binding are tested. PEAR-to-vision-student task learning remains unproven.
- **Earlier integration check:** real PEAR supervision of four student-reached LIBERO states, two sampled actions per state, and 20 student action-head optimizer updates. Checkpoint saving, evaluation, and robot-camera playback completed. This older, two-step episode check did not solve the task and is separate from the latest 400-update test.

[Actual robotics evidence](docs/robotics-status.md) · [Robot camera video](docs/assets/libero-scripted-check.mp4)

## Separate numerical-teacher diagnostics

The following results use a numerical teacher and privileged simulator state.
They test the learning, handoff, and export infrastructure; **they do not establish
PEAR distillation, vision-based learning, or completion of the requested project**.
Their checkpoints, scores, videos, and exports cannot qualify the PEAR long run.

Two controlled diagnostic policies solve native pick-and-place tasks. Each task-specific
43,792-parameter policy uses measured simulator state and a numerical teacher:

| Native task | Updates / student-state labels | Unassisted validation | Final student tests | Final handoff tests |
| --- | --- | --- | --- | --- |
| Cream cheese → basket | 3,300 / 704 | 30/30 | 10/10 | 10/10 |
| Butter → basket | 4,800 / 1,024 | 30/30 | 10/10 | 10/10 |

Student-only tests made zero teacher calls. Handoff used nine teacher audit
actions for cream cheese and ten for butter across their ten test episodes.
Separate injected-risk drills on both tasks verified student → teacher → student
control and successful placement. These demonstrate switching, not automatic hazard detection.

[Learned pick-and-place video](docs/assets/simple-cream-cheese-student.mp4) ·
[Frozen evaluation](docs/assets/simple-cream-cheese-v4-evaluation-summary.json) ·
[Handoff drill](docs/assets/simple-cream-cheese-risk-handoff.json)

[Butter student video](docs/assets/simple-butter-student.mp4) ·
[Butter evaluation and selection history](docs/assets/simple-butter-v4-evaluation-summary.json) ·
[Butter handoff drill](docs/assets/simple-butter-risk-handoff.json)

Inference exports for these numerical-teacher diagnostics, including the
224 KiB cream-cheese artifact, are retained as local-only evidence and are not
included in the published repository.

Both exported graphs also completed one native training-start integration check
with zero teacher calls. Plate pushing remains experimental: its best pilot
reached 2/3 training starts, and its final bounded continuation regressed to 0/3.
No plate qualification or final test was run.

### Other controlled diagnostic results

A separate experiment uses native LIBERO physics, measured simulator state, a
numerical teacher, and a small MLP student. It optimizes analytic Gaussian-arm
plus categorical-gripper KL on student-visited states. Training executes only
student actions; teacher trajectories do not initialize the policy.

The corrected reaching student passed 30/30 held-out validation starts and
10/10 final test starts after 600 updates and 128 labeled student states. Student
test episodes used zero teacher calls. Qualification promoted the checkpoint to
student-primary control; handoff also passed 10/10, executing 19 student actions
and one teacher audit action. This is a named reaching subtask, separate from
the full placement results above. Butter's earlier 18/30 and 27/30 validation
candidates were rejected, preserving final test starts until the selected
checkpoint qualified. Physical perturbation recovery and PEAR/vision transfer
remain unproven. The original PEAR long-run gate remains blocked.

[Controlled experiment protocol](docs/simple-libero-baseline.md) ·
[Frozen evaluation summary](docs/assets/simple-reach-v2-evaluation-summary.json) ·
[Learned student video](docs/assets/simple-reach-student.mp4)

## Set up robotics

```bash
uv sync --locked --python 3.11 --extra dev --extra vlm
uv run --extra vlm python scripts/setup_robotics.py
```

Setup pins PEAR and LIBERO source revisions, isolates simulator dependencies, and writes `runs/local-robotics.json`. macOS uses native OpenGL; Linux uses PEAR's LIBERO/Mesa installer. External sources and model weights stay under ignored `external/`. Setup does not provision compute or download the PEAR 27B teacher.

Set `teacher_url` and `teacher_model` in the generated configuration to the actual serving endpoint, then:

```bash
uv run --extra vlm ssr-opd train --config runs/local-robotics.json --output runs/robot-opd
```

Robotics training requires a passing, source-bound preflight report. No current
candidate has passed it; use the bounded diagnostics described in
[the rerun decision](docs/long-robotics-run.md) to investigate failures first.

The robotics configuration uses pretrained image-and-language features. Each experiment trains one LIBERO task with disjoint train/validation/test trial IDs. OPD uses sampled forward cross-entropy, recent/history replay, and fixed update counts. Teacher errors stop collection; they never silently substitute a scripted controller.

Use `mode: opd` for student-controlled robotics collection and evaluate handoff separately. The robot collector rejects the older mixed-policy `handoff` collection path; that mode remains available for toy diagnostics only. Resource-aware compute scheduling remains with the separate owner.

## Record a trained robot checkpoint

After PEAR-supervised training:

```bash
uv run --extra vlm ssr-opd robot-rollout --checkpoint runs/robot-opd/checkpoint.pt --output runs/robot-video --trial 40 --actor handoff
```

This records native agentview/wrist video and the actual actions, control owner, handoff reasons, and success. It rejects toy checkpoints. `--actor student` evaluates without PEAR queries; `--device mps` overrides the learner device for local playback. The simulator and pretrained encoder must be installed on that host.

## Verify the simulator independently

On the prepared macOS environment:

```bash
PYTHONPATH="$PWD/src:$PWD/external/pear" LIBERO_CONFIG_PATH="$PWD/.venv-sim/etc/libero" .venv-sim/bin/python examples/check_robotics.py --output runs/robotics-check
SSR_RUN_ROBOTICS=1 uv run --extra vlm pytest -q tests/test_robotics_integration.py
uv run --extra vlm pytest -q
```

The scripted check uses simulator object poses only to test mechanics. Those privileged poses are **not** inputs to the VLM or OPD supervision. On Linux, use the simulator Python/config paths under `external/pear-work/envs/libero` generated by setup.

## Checkpoints and results

Training writes configuration, encoder metadata, per-iteration metrics, validation curves, model/optimizer/replay/RNG checkpoints, and final evaluations. Resume uses the same settings with a larger iteration count; use a fresh output directory for an older checkpoint. Exact numerical resume is tested on CPU diagnostics, not across devices or remote stochastic teacher runs.

`ssr-opd export` exports the action head to `torch.export`. VLM metadata identifies the required frozen encoder and revision; the head artifact is **not the complete VLM**.

## Documentation and code

- [PEAR integration](docs/pear-integration.md)
- [Experimental RTX 4090 teacher setup](docs/teacher-4090.md)
- [Methodology and evaluation](docs/methodology.md)
- [Compute-scheduler interface](docs/scheduler-interface.md)
- [Earlier toy diagnostics](docs/results.md): software tests, not robotics results

`robot_sim.py` runs robot physics, `pear.py` supplies remote supervision, `vlm.py` encodes images and language, `policy.py`/`losses.py` define action distributions and the objective, `experiment.py` runs OPD, and `handoff.py` owns control authority. `robot_rollout.py` records robot-camera video.

The grid/reach environments remain fast regression diagnostics. They are not the project demonstration or a substitute for LIBERO evaluation.
