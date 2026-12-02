# Working student demonstration and checkpoint handoff

[Before versus after PEAR teaching](object0-before-after.mp4) · [Student Object0](student-object0-train0.mp4) · [Student Object1](student-object1-train0.mp4) · [PEAR recording](pear-object0-train0.mp4)

On **LIBERO Object0 TRAIN0**, the initial MSE student failed at 280 native steps. After adding the executed actions from one clean PEAR soup-can demonstration, the student succeeded at 129 steps with **zero teacher calls**. PEAR completed its demonstration at 125. The same student also succeeded on Object1 TRAIN0 at 100 steps, while Object0 TRAIN1 and TRAIN2 failed at 280. Both successful starts appeared in demonstration training.

This establishes demonstration learning on demonstrated starts. It is **not an OPD gain, a held-out benchmark, or statistical significance**. The completed student-state correction comparison below did not improve success.

| File | Labeled states | Targets used | Meaning |
|---|---:|---:|---|
| `baseline8-mse.pt` | 8 | 8 | Original clean Object1 demonstration |
| `baseline8-nll.pt` | 8 | 8 | Same data, NLL loss |
| `demo18-mse-two-draw.pt` | 18 | 28 | Both samples from each new Object0 state |
| `demo18-nll.pt` | 18 | 28 | Same data, distributional NLL |
| `demo18-mse-executed.pt` | 18 | 18 | MSE on each demonstration's actually executed first sample; working Object0 TRAIN0 demo |

## Completed student-state correction round

`own-policy-02` queried six states visited by each exact frozen parent. All 12 pairs passed the reasoning-budget screen; all 24 new action draws are retained. Each correction and replay-control continuation received 200 updates with fresh Adam. MSE uses one first-draw point target; NLL uses both draws. Evaluation disabled PEAR and performed no training.

| Packaged checkpoint | Training states / targets | Object0 TRAIN0 | Object0 TRAIN1 |
|---|---:|---|---|
| `post-mse.pt` — DAgger-MSE | 24 / 24 | Failure, 280 | Failure, 280 |
| `replay-mse.pt` — replay control | 18 / 18 | Success, 136 | Failure, 280 |
| `post-nll.pt` — distributional OPD | 24 / 40 | Failure, 280 | Failure, 280 |
| `replay-nll.pt` — replay control | 18 / 28 | Failure, 280 | Failure, 280 |

**Neither correction arm showed a success gain.** The MSE parent succeeded TRAIN0 at 129 and failed TRAIN1; its corrected child lost that success. The NLL parent failed the checked TRAIN0; its TRAIN1 baseline was not measured in this round. Parents and source starts differ between losses, so this is a within-arm control comparison, not a controlled algorithm ranking. These are small TRAIN diagnostics.

[Complete training and evaluation results](post-opd-results.json) include the label-quality counts. [Artifact checks](artifact-audit.json) reproduce recorded student actions and report XYZ action drift versus each parent on the same observations; drift is not a success or recovery metric. Low fitting loss did not predict closed-loop success here. Keep `demo18-mse-executed.pt` for the two working demonstrations.

Use `post-mse-features.pt` for both new MSE checkpoints and `post-nll-features.pt` for both new NLL checkpoints. Select each checkpoint's `training_indices`; replay controls exclude the six new correction rows. `post-*-labels.json` records the exact source parent and accepted states, and `*-training.json` contains the loss traces. The [manifest](manifest.json) includes source paths and hashes.

The two-draw 18-state MSE and NLL students both failed the checked Object0 TRAIN0 and Object1 TRAIN1 episodes. One clean teacher pair differed by 22 cm in Z (alignment versus descent); the point-target variant avoids averaging those two commands. Both draws remain archived. 28 samples were collected for the 18-state dataset even though this variant uses 18.

The backbone is the frozen 507,482,304-parameter base VLM `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, revision `4cde9d208e19519c36917aa170fffc7e381aa0ad`. The MSE head has 1,323,169 parameters; the NLL head has 1,334,779. The student uses CPU inference in these recordings. This is a VLM plus a learned action head, not a pretrained VLA.

Load through `scripts/simple_opd_train.py`:

```python
from pathlib import Path
from simple_opd_train import load_portable_checkpoint

head, checkpoint = load_portable_checkpoint(
    Path("docs/assets/simple-opd/demo18-mse-executed.pt"))
```

Put `scripts` and `src` on `PYTHONPATH` when using that import. `scripts/simple_vlm_experiment.py evaluate` loads the matching frozen encoder and runs native LIBERO from a JSON plan. Keep `device="cpu"`, `canonical_gripper_history=true`, the pinned model revision, and the upstream macro-action contract for comparable checks. The head checkpoint does not contain the VLM backbone.

To reproduce the two working demonstrations, copy [eval-plan.example.json](eval-plan.example.json), fill in the PEAR checkout and LIBERO interpreter paths, and run from the repository root:

```sh
PYTHONPATH=src .venv/bin/python scripts/simple_vlm_experiment.py evaluate \
  --plan /absolute/path/to/filled-eval-plan.json --output runs/my-student-check
```

Use a new output directory. `model.path` can point to an existing pinned local snapshot; the example otherwise loads the specified Hugging Face revision. This evaluation needs the simulator and student dependencies, but no PEAR server.

Feature files are included for replay and the handoff's distance reference. Match the executed-action checkpoint to `demo18-executed-features.pt`, both two-draw checkpoints to `demo18-two-draw-features.pt`, and baseline checkpoints to `baseline8-features.pt`. The original absolute training paths remain in checkpoint metadata; the [manifest](manifest.json) maps the packaged copies to their sources and hashes.

The comparison video uses original camera frames at 20 fps. It omits wall-clock inference pauses; these CPU student runs averaged about 2 seconds per macro prediction, as recorded in [latency measurements](student-latency.json). The successful panel freezes after its episode ends while the initial panel continues to its horizon. No teacher actions are hidden in either student recording.

See [the simple handoff interface](../../simple-opd-handoff.md) and its actual telemetry. The scheduler remains the other teammate's responsibility.

The separate [no-thinking PEAR diagnostic](no-think-ablation.json) used Object0 TRAIN0, one sample per request and a three-minute wall limit. Seventeen completed requests reported zero reasoning tokens (median 3.15 seconds); the attempt stopped at step 208 without success. It is incomplete, not a completed 280-step failure. [Native diagnostic video](no-think-object0-train0.mp4). Historical reasoning-mode rows retain their different sample counts, contexts and old-validator limitations; no four-way competence ranking is claimed.
