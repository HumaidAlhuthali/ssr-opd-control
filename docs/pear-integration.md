# PEAR / LIBERO integration

## Robot simulator verified; learned task success pending

The adapter follows upstream PEAR commit `31fd1cf2052c6fc989579ee77c8046d47fc0a5eb`. Real LIBERO/MuJoCo runs on this macOS/ARM workspace through an isolated process and native OpenGL, and on the Ubuntu RTX 4090 host. A scripted bowl grasp/lift/place check succeeds, and an integration test confirms persistent-scene and upstream replay commands agree. The official PEAR 27B NVFP4 teacher has produced real labels on the 4090, but the trained student has not demonstrated task success. See [current robotics evidence](robotics-status.md). Simulator/controller success is not evidence of a learned policy.

PEAR source reference: [repository](https://github.com/mit-han-lab/pear). Checkpoint reference: [model collection](https://huggingface.co/collections/mit-han-lab/pear). The collection's DFlash2 model is a speculative draft, not the small student trained by this project.

The project starts directly with distributional supervision and omits the
DAgger-first stage. A shared PEAR demonstration initialization is compatible with
that scope: the planned comparison starts both vision students from the same
checkpoint, then compares teacher-state and student-state collection at matching
cumulative unique-label budgets, including the initial demonstrations. Replay
does not add labels. That complete PEAR comparison and inherited-label accounting
are not yet implemented or evaluated; existing pure-OPD diagnostics keep their
original provenance and scores. Handoff is in scope and remains unqualified for
PEAR/vision; compute scheduling belongs to the separate owner. See the
[planned comparison](robotics-status.md#planned-pear-comparison).

## Prepare the GPU host

Follow the upstream [installation](https://github.com/mit-han-lab/pear/blob/main/docs/getting_started/installation.md) and [serving recipe](https://github.com/mit-han-lab/pear/blob/main/examples/models/qwen3_8_27b_pear/deploy/README.md). The exact model variant and draft must match the selected hardware. Use the provided teacher checkpoints; the adapter does not download model weights implicitly.

Install the upstream LIBERO simulator and model server in PEAR's environments. The upstream recipe uses `WORK_DIR`, with the simulator at `$WORK_DIR/envs/libero/bin/python`, its config under `etc/libero`, and Mesa under `$WORK_DIR/envs/mesa`. The adapter derives these defaults from the simulator Python path; `LIBERO_CONFIG_PATH` and `LIBERO_MESA_DIR` can override them. The simulator uses its own dependencies, avoiding LIBERO's NumPy/robosuite constraints in the learner environment.

The serving recipe exposes an OpenAI-compatible endpoint at `http://HOST:8000/v1`, with default served name `qwen3_8_27b`. The endpoint must support `n >= 2`, multimodal messages, positive-temperature sampling, and complete fenced JSON action responses. Set `PEAR_API_KEY` only if your server requires authorization; it is read from the environment and is not saved in configuration.

Copy `configs/pear_libero.json` and set:

- `pear_root`: absolute path to the PEAR checkout.
- `simulator_python`: absolute path to PEAR's LIBERO Python.
- `teacher_url` and `teacher_model`: the running server and its served model name.
- `device`: learner device (`cuda` on the GPU host).
- `suite`, `task_id`, and the three trial lists: one task and disjoint starting positions.

Then, from this project:

```bash
uv sync --locked --python 3.11 --extra dev --extra vlm
uv run --extra vlm ssr-opd train --config configs/my-pear-libero.json --output runs/pear-libero
```

Use your GPU host's supported PyTorch build if it needs a different CUDA wheel. The lockfile captures the local Python package resolution; CUDA runtime compatibility must match the deployment host.

## Observation/action contract

The teacher receives PEAR's upstream system and environment prompts, task instruction, measured arm/gripper state, and the rotated `agentview` and `wrist` camera images produced by upstream `LiberoEnv`. The original experiment used current-only prompts. The repair candidate explicitly uses `vlm_history_mode="one_transition"`: the prior images and measured state, the confirmed prior action, and the current observation. The vision student receives the same causal transition. A separate teacher-only reference preserves full upstream-style history, including assistant reasoning. These are distinct protocols; success under full history does not establish competence under one-transition conditioning.

The action must provide exactly:

```json
{
  "arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0},
  "gripper": {"width": 0}
}
```

Lengths are centimeter **changes** and angles are radian **changes**. These are not native seven-dimensional OSC offsets. The adapter divides by `[20, 20, 20, pi, pi, pi, 8]` for training. The legacy `robot_action_contract="bounded"` clips execution to normalized `[-1, 1]`; the repair candidate explicitly selects `"upstream"` and preserves raw teacher macro commands and unbounded student arm commands. For example, a −26.5 cm teacher displacement remains −26.5 cm, represented as −1.325 after normalization. Upstream `MotionController` converts the macro command into native actions and executes to completion, stall, success, or budget. Action-contract changes are provenance-bound and cannot silently resume a legacy checkpoint.

The gripper has a discontinuous contract: negative width means fully close, positive means fully open, and **exact zero holds the existing actuator command**. Magnitude does not specify a partial opening. The corrected robot action head models this coordinate categorically and emits exactly -1/0/+1; its joint likelihood maps raw teacher width changes by sign. Native integration tests measure both actual finger gap and actuator-command persistence across open/hold/close/hold. The old all-Gaussian head violated this contract and must not be reused for a new robotics training run.

The robotics configuration uses `HuggingFaceTB/SmolVLM-256M-Instruct`, pinned at `d039ab0d4b9311b617e8ffec1d06c8464364aeb3`. The repaired v5 candidate concatenates two 2,123-dimensional frames (576 semantic features, 1,536 spatial RGB features and 11 continuous proprioception features per frame), seven confirmed previous-action coordinates and a history-validity bit: 4,254 inputs total. Reset observations duplicate the current frame and set the action and mask to zero. Semantic standardization fits training observations only; camera and proprioception features retain fixed physical scales. The encoder has 256,484,928 frozen parameters; the candidate action head has 569,408 parameters. Encoder execution alone does not establish manipulation competence. Only explicitly bounded diagnostics can precede qualification; the main robotics launcher remains blocked until `robotics_preflight` verifies visual conditioning and native student performance.

## Failure behavior

- A missing/malformed action, truncated generation, wrong sample count, NaN, or HTTP failure fails the label request. There is no silent resampling or averaging into a hard label.
- Teacher samples retain raw normalized values for the loss; execution follows the explicitly selected and recorded action contract.
- HTTP requests disable persistent connection reuse. A failed POST is never automatically retried; a fresh attempt requires a new, explicit diagnostic invocation.
- Asynchronous labels keep their original observation and policy version. Current-state teacher control always uses a current-state query.
- Simulator RPC runs in a separate process with a timeout, redirected diagnostics, and explicit teardown. PEAR's CPU-rendering CUDA visibility changes stay in that process.
- Use a stopped or paused simulation after transport failure. No physical robot deployment is provided by this project.

Before reporting learned robotics results, run the PEAR-supervised experiment, inspect action units and clips, validate the trained student, and benchmark the endpoint/device. The simulator check establishes the robot/control/recording path only. Use `ssr-opd robot-rollout` for actual checkpoint videos.
