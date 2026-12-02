# Working student demonstration and checkpoint handoff

[Before versus after PEAR teaching](object0-before-after.mp4) · [Student recording](student-object0-train0.mp4) · [PEAR recording](pear-object0-train0.mp4)

On **LIBERO Object0 TRAIN0**, the initial MSE student failed at280 native steps. After adding the executed actions from one clean PEAR soup-can demonstration, the student succeeded at129 steps with **zero teacher calls**. PEAR completed its demonstration at125. The student still failed Object0 TRAIN1 at280.

This establishes demonstration learning on a training start. It is **not yet an OPD gain, a held-out benchmark, or statistical significance**. Fresh student-state correction runs are separate.

| File | Labeled states | Targets used | Meaning |
|---|---:|---:|---|
| `baseline8-mse.pt` | 8 | 8 | Original clean Object1 demonstration |
| `baseline8-nll.pt` | 8 | 8 | Same data, NLL loss |
| `demo18-mse-two-draw.pt` | 18 | 28 | Both samples from each new Object0 state |
| `demo18-nll.pt` | 18 | 28 | Same data, distributional NLL |
| `demo18-mse-executed.pt` | 18 | 18 | MSE on each demonstration's actually executed first sample; working Object0 TRAIN0 demo |

The two-draw18-state MSE and NLL students both failed the checked Object0 TRAIN0 and Object1 TRAIN1 episodes. One clean teacher pair differed by22cm in Z (alignment versus descent); the point-target variant avoids averaging those two commands. Both draws remain archived.28 samples were collected for the18-state dataset even though this variant uses18.

The backbone is the frozen507,482,304-parameter base VLM `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, revision `4cde9d208e19519c36917aa170fffc7e381aa0ad`. The MSE head has1,323,169 parameters; the NLL head has1,334,779. The student uses CPU inference in these recordings. This is a VLM plus a learned action head, not a pretrained VLA.

Load through `scripts/simple_opd_train.py`:

```python
from pathlib import Path
from simple_opd_train import load_portable_checkpoint

head, checkpoint = load_portable_checkpoint(
    Path("docs/assets/simple-opd/demo18-mse-executed.pt"))
```

Put `scripts` and `src` on `PYTHONPATH` when using that import. `scripts/simple_vlm_experiment.py evaluate` loads the matching frozen encoder and runs native LIBERO from a JSON plan. Keep `device="cpu"`, `canonical_gripper_history=true`, the pinned model revision, and the upstream macro-action contract for comparable checks. The head checkpoint does not contain the VLM backbone.

Feature files are included for replay and the handoff's distance reference. Match the executed-action checkpoint to `demo18-executed-features.pt`, both two-draw checkpoints to `demo18-two-draw-features.pt`, and baseline checkpoints to `baseline8-features.pt`. The original absolute training paths remain in checkpoint metadata; the [manifest](manifest.json) maps the packaged copies to their sources and hashes.

The comparison video uses original camera frames at20fps. The successful panel freezes after its episode ends while the initial panel continues to its horizon. No teacher actions are hidden in either student recording.

See [the simple handoff interface](../../simple-opd-handoff.md) and its actual telemetry. The scheduler remains the other teammate's responsibility.
