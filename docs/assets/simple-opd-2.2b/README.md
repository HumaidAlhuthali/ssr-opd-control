# 2.2B base-VLM demonstration results

[Before / after video](object0-before-after.mp4) · [Object0 success](student-object0-train0.mp4) · [Object1 success](student-object1-train0.mp4) · [Results figure](results.png) · [PDF figure](results.pdf)

The executed-action MSE student learned the demonstrated Object0 soup-can task: the eight-state baseline failed at 280 native steps, while the eighteen-state model succeeded at 131 with **zero teacher assistance**. It retained Object1 TRAIN0 success at 108 steps. Both TRAIN1 starts failed. The two-draw MSE and distributional NLL models did not acquire the Object0 success.

These are demonstration-distillation results on four development starts, **not a new OPD round, held-out generalization, or statistical significance**. Both successful starts appeared in the demonstrations. The earlier genuine student-state correction results remain in the [500M package](../simple-opd/README.md).

## All twenty native checks

Entries show official LIBERO success/failure and native step count; the horizon is 280. Teacher calls and evaluation updates are zero throughout.

| Checkpoint | States / targets | Object0 TRAIN0 | Object0 TRAIN1 | Object1 TRAIN0 | Object1 TRAIN1 | Successes |
|---|---:|---|---|---|---|---:|
| `baseline8-mse.pt` | 8 / 8 | Fail 280 | Fail 280 | Success 111 | Fail 280 | 1/4 |
| `baseline8-nll.pt` | 8 / 8 | Fail 280 | Fail 280 | Success 114 | Fail 280 | 1/4 |
| `demo18-mse-executed.pt` | 18 / 18 | **Success 131** | Fail 280 | **Success 108** | Fail 280 | **2/4** |
| `demo18-mse-two-draw.pt` | 18 / 28 | Fail 280 | Fail 280 | Success 110 | Fail 280 | 1/4 |
| `demo18-nll.pt` | 18 / 28 | Fail 280 | Fail 280 | Success 114 | Fail 280 | 1/4 |

[Full results and per-step measurements](results.json). All **344 recorded actions** reproduce from the packaged heads and cached evaluation features within `atol=1e-6, rtol=1e-5`; maximum normalized error is `7.16e-7`. See [artifact checks](artifact-audit.json).

## Model, data and fitting

The frozen backbone is `HuggingFaceTB/SmolVLM2-2.2B-Instruct`, revision `be92141c8d0ceb98596a923c308ac2bbb4a7c466`: **2,246,784,880 parameters**. The MSE head adds 1,880,225 parameters; NLL adds 1,891,835. This is a base VLM with a learned control head, not a robotics-pretrained VLA. Inputs include visual-language features, image thumbnails and proprioception/history.

We newly encoded the **same eighteen observations** used in the 500M package: eight original clean Object1 PEAR demonstration states and ten states from the clean `medium-01` Object0 demonstration. Source rows, all 28 teacher draws and validity masks match exactly ([data check](same-data-check.json)). There were **zero new teacher queries or model downloads**. The first, actually executed draw supplies eighteen point targets; two-draw variants use all 28. Missing second samples on the original eight states are masked, not duplicated.

All five heads were fitted independently from scratch for **400 CPU updates**, seed 7, fresh Adam at `3e-4`, with normalization fitted on their own training subsets. The full MSE head trunk remains trainable. Settings: `semantic_gain=0.3`, normalized NLL XYZ scale floor `0.05` (1 cm), normalized rotation std `0.1` (about 0.314 rad), canonical gripper history. Decoding selects the highest-weight mixture component. MSE uses point arm supervision plus gripper cross-entropy; NLL uses state-balanced teacher-sample likelihood. On these demonstration states, the latter is distributional imitation, not on-policy correction.

CUDA float16 encoding produced new 7,198-dimensional features; no 500M embeddings or incompatible heads were reused. The portable heads and normalization use CPU float32. Training traces are in the corresponding `*-training.json` files.

## Local inference cost

On the RTX 4090, median prediction latency across each arm's recorded macro decisions was:

| Model | Median ms |
|---|---:|
| Baseline MSE | 85.11 |
| Baseline NLL | 83.92 |
| Executed-action MSE | 85.40 |
| Two-draw MSE | 86.27 |
| Two-draw NLL | 82.77 |

Each arm peaked at **4.251 GiB PyTorch CUDA allocated / 4.465 GiB reserved**. Timing synchronizes CUDA around encoder + CPU head + decoding, excluding simulator, rendering and disk time. Memory excludes non-PyTorch renderer allocations and other processes. PEAR was stopped throughout; simultaneous 2.2B CUDA inference and PEAR handoff were not tested. The earlier 500M recordings used CPU and a different training schedule, so these runs do not isolate a model-size or speedup effect.

## Load or reproduce

The checkpoints contain the heads and calibration, not the backbone weights. Use `scripts` and `src` on `PYTHONPATH`:

```python
from pathlib import Path
from simple_opd_train import load_portable_checkpoint

head, checkpoint = load_portable_checkpoint(
    Path("docs/assets/simple-opd-2.2b/demo18-mse-executed.pt"))
```

For replay, use `features-executed.pt` for executed-action MSE and `features-two-draw.pt` for all other heads, selecting each checkpoint's `training_indices`. [The manifest](manifest.json) maps packaged files to their sources. Original absolute paths in checkpoint metadata document their training location.

To run native evaluation, copy [eval-plan.example.json](eval-plan.example.json), fill in the PEAR checkout and LIBERO interpreter paths, and use a fresh output directory:

```sh
PYTHONPATH=src .venv/bin/python scripts/simple_vlm_experiment.py evaluate \
  --plan /absolute/path/to/filled-eval-plan.json --output runs/my-2.2b-check
```

Use the pinned model revision, `device="cuda"` and `canonical_gripper_history=true`; `model.path` may point to its cached snapshot. No teacher server is needed.

The videos show real native camera frames at 20 fps and omit inference pauses. The before/after video crops the agent camera; its successful panel freezes after episode completion while the baseline continues to 280 steps. The full two-camera videos are also included.

The complete encode/fit/evaluation run took **867.14 seconds**, with no new Modal spending. [Closeout](closeout.json) records completion and an idle GPU. The existing [handoff package](../../simple-opd-handoff.md) remains available; larger evaluations and the compute scheduler belong to the teammates.
