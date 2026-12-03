# Running PEAR and the student on one GPU

The team's [poster study](../final-poster-for-shaurya/README.md) reached 17/20 on reporting starts with a remote teacher. We asked whether the student could still act while PEAR ran locally. On one L4, yielding between teacher layers reduced delays over 220 ms from 8/93 to 0/93. The best validation-qualified local student with corrections reached 14/20. These are separate LIBERO-Object task 1 experiments.

## Check the numbers on a laptop

From the root, with Python and NumPy, run

```sh
python research/deadline/local_results.py --live
python research/deadline/stream_results.py
python research/deadline/local_results.py
```

The summaries in [evidence](evidence) come from the compressed episode logs. The checks compare command sequences, teacher tokens, labels, outcome panels and recorded checkpoint hashes. This PR includes traces in place of model weights. Running a new campaign writes its own heads and verifies their bytes. Run `python -m pytest -q research/deadline/test_device.py` from the team's development environment to exercise the gates with a small CPU head.

## Rerun the simulation on Linux

We used a 24 GB L4, host RAM for PEAR's 2.37 GiB embedding and the active head, and GPU memory for both backbones and the training head. Loading peaked at 20.89 GiB of allocated GPU memory. The measurements predate the team's fresh-start changes. Use the original trial IDs. Timing and individual outcomes vary across sessions.

Install PEAR commit `31fd1cf2052c6fc989579ee77c8046d47fc0a5eb` and its LIBERO environment with `scripts/install/sim/libero/install.sh`. Set its `WORK_DIR` to the directory you will use for `TINYML_NATIVE`. Use a separate inference Python with Torch 2.13, torchvision 0.28 (CUDA 13), Transformers 5.22.2, bitsandbytes, Accelerate, num2words, sentencepiece, NumPy, Pillow, httpx, PyYAML and nvidia-ml-py. The team’s default VLM environment pins an earlier Transformers generation.

Download the two snapshots to local directories.

- HuggingFaceTB/SmolVLM2-2.2B-Instruct at `be92141c8d0ceb98596a923c308ac2bbb4a7c466`
- mit-han-lab/Qwen3.8-27B-PEAR at `65176e435e5fa80a059ebfafaf8215e6ad00a83e`

Use a checkout containing the team's `b2adc3a` commit. Preparation reads its existing heads and features, stages PEAR's prompts, and records calibration frames from the simulator. Start with unused output paths.

```sh
export TINYML_NATIVE=/path/to/native
export TINYML_PEAR=/path/to/pear
export TINYML_TEACHER=/path/to/teacher-snapshot
export TINYML_STUDENT=/path/to/student-snapshot
export TINYML_INPUT="$PWD/runs/inputs"
export LIBERO_CONFIG_PATH="$TINYML_NATIVE/envs/libero/etc/libero"
export LIBERO_MESA_DIR="$TINYML_NATIVE/envs/mesa"
export HF_HUB_OFFLINE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
python research/deadline/prepare.py "$TINYML_INPUT" "$TINYML_PEAR" --sim-python "$TINYML_NATIVE/envs/libero/bin/python"
python research/deadline/on_device.py learn --seed 23 --output runs/local-23
head_path=runs/local-23/mixed.pt
python research/deadline/on_device.py compare --trial 2 --checkpoint "$head_path" --output runs/pair.json
python research/deadline/on_device.py compare --strict --trial 2 --checkpoint "$head_path" --output runs/strict.json
python research/deadline/on_device.py stream --thermal-limit 85 --checkpoint "$head_path" --output runs/stream.json
python research/deadline/stream_results.py runs/stream.json --checkpoint "$head_path"
```

## How the three runs differ

- **Compare** issues student commands even on flagged moves. Each schedule requests one teacher label after the first move. Dispatch delay runs from the return of an observation to entry into the next simulator step. We allowed 80 ms for a teacher segment and 140 ms for student service. This is a soft response target. Repeat on starts 2–9.
- **Strict** reads the matching validation campaign, pauses until a current reply arrives and ends the episode at the teacher cap. We set the timeout to 60 s. The conservative teacher-success bound of 1 does not affect the startup gate. The tested head stayed in startup.
- **Stream** trains on each fresh label and replays demonstrations. The scheduler checks time, memory, temperature and learning budget. After eight updates, a passing loss screen freezes the candidate for paired validation outside the timed run. The runner publishes a portable checkpoint only for a gain of at least two starts.

For the learning comparison use seeds 7, 11 and 23. Train on practice starts 2–9, select on 10–29 and report on 30–49. Both evaluation panels were reused during development. Validation ties favor the demonstration refit, then the lower seed. The overall choice was the seed-7 refit. The scheduling studies used the best eligible mixed head, seed 23. The per-seed `deployed` field describes which mixed candidate qualified against its parent. Each policy runs separately for reporting.
