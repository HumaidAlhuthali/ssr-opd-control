PEAR -> SmolVLM2-500M: small distributional OPD demonstration

This is the exact 450-update checkpoint: 400 demonstration updates followed by
50 student-state teaching updates. Its three recorded student-only LIBERO Object1
TRAIN0/1/3 episodes all satisfy LIBERO's native success predicate. The respective
native step counts are 112, 174 and 111 (official horizon: 280). These are uncut
simulator videos. The native success predicate may fire while the gripper is
still near the object; no stricter release-and-retreat criterion is claimed.

The foundation model is the non-robotics-pretrained base VLM
HuggingFaceTB/SmolVLM2-500M-Video-Instruct at
4cde9d208e19519c36917aa170fffc7e381aa0ad (507,482,304 frozen parameters).
The conditional action head has 1,334,779 trainable parameters. The whole student
has 508,817,083 parameters. Foundation weights are obtained separately from that
pinned Hugging Face model; checkpoint.pt contains the head, fixed normalizer,
optimizer/RNG state, encoder contract and provenance, not foundation weights.

Inputs are the two camera images, task text, continuous robot proprioception,
and the previous confirmed observation/action. Features include VLM embeddings
and 16x16 camera RGB. There are no privileged object poses, task phase scripts,
teacher reasoning features or teacher actions during the student-only tests.

Training uses eight real K1 BF16 PEAR demonstration states and eight fresh K2
states labeled by the local NVFP4 PEAR teacher. Each of the four learners
contributes two of those student-visited states. Thus two states are this
learner's own on-policy data and six are shared same-round replay. The frozen
500M encoder re-encodes the raw observations; 256M embeddings are never reused.
The original eight demonstration states calibrate the normalizer once.

The objective is the mean over states of the mean teacher-sample NLL, with
p(action|observation) = p(gripper|observation) p(arm|gripper,observation).
The arm density has four diagonal-Gaussian components per gripper class.
Teacher-sample NLL estimates forward KL up to the teacher entropy. No teacher
likelihood, policy gradient, rollout gradient or PPO objective is used. The
student executes the mean of the highest-weight component conditional on its
most likely gripper class. This avoids averaging open and close commands.

The four-arm comparison is in warmstart-results.json and opd-results.json.
The 500M mixture also succeeded 3/3 before this OPD round: retaining that score
does not demonstrate improved success. The 256M mixture regressed 3/3 -> 1/3.
These development outcomes are not held-out generalization or handoff admission.

Minimal offline head load (from the repository root, dependencies installed):

  from pathlib import Path
  import torch
  from ssr_opd.vlm_comparison import ConditionalMacroHead, equal_state_objective
  root = Path('docs/assets/base-vlm-opd500-demo')
  state = torch.load(root / 'checkpoint.pt', map_location='cpu', weights_only=True)
  data = torch.load(root / 'training-features.pt', map_location='cpu', weights_only=True)
  head = ConditionalMacroHead(**state['spec'])
  head.load_state_dict(state['model'], strict=True)
  head.input_normalizer.calibration_metadata = state['input_calibration']
  head.eval()
  with torch.inference_mode():
      loss = equal_state_objective(head, data['features'], data['targets'], data['valid'])

Recorded offline NLL: -23.255905151367188. The Mac reload reproduced it exactly;
see portable-load-verification.json. All eight K1 rows have a masked padding
sample. Do not treat that padding as another teacher action. The cache contains
16 states, not16 rollouts. Absolute ancestral paths in checkpoint metadata are
provenance only and are not required for inference.

For camera-to-action inference, use FrozenVLMEncoder with spatial_side=16,
state_encoding='continuous', history_mode='one_transition',
action_contract='upstream', and the exact pinned model. Restore the canonical
model_id in its manifest if loading through a local snapshot path. Compare the
full manifest with state['encoder_manifest'] before loading the head; the
existing scripts/vlm_distillation_experiment.py load_head helper does this and
checks exact source hashes. Do not recalibrate the normalizer or substitute
another VLM checkpoint. Run encode(observation), then
head.deterministic_action_tensor(features[None]) and
ssr_opd.pear.encode_action(normalized_action, clip=False). Upstream translation
commands are deltas in centimeters, not absolute end-effector positions.

The measured robot runtime is Ubuntu/RTX4090, Python3.12.3, Torch2.13.0+cu130,
Transformers5.22.2; the native LIBERO worker uses its separate Python3.10.22 env.
The existing project's general uv environment is not an assertion of exact
GPU-runtime reproducibility. source.zip preserves the evaluated source kernel
and the teaching/handoff drivers. delivery.json pins the checkpoint, training
cache and model revision. Runtime source hashes must match before a robot run.

One-command student-only replay from the repository root in the prepared Ubuntu
environment (use a new output directory; this runs TRAIN0/1/3):

  PYTHONPATH=src .venv-smolvla/bin/python scripts/run_base_vlm_demo.py \
    --model-path external/smolvlm2-500m-video-4cde9d2 \
    --pear-root external/pear \
    --native-python external/pear-work/envs/libero/bin/python \
    --output runs/my-opd-demo

Adapt the local paths on another computer. PYTHONPATH selects this exact source
checkout for both inference and its child worker. The command performs no model
download, teacher query or training update, and rejects changed model assets or
checkpoint hashes. It does not require the27B teacher checkpoint to replay the
student. The GPU must be free before the bounded run starts.

scripts/vlm_distillation_experiment.py runs the bounded three-start evaluation
from an explicit plan containing local model, PEAR and native-worker paths.
scripts/vlm_opd_round.py separates teacher collection, model-specific encoding
and short fitting, preserving original observation identities and raw PEAR
response evidence. scripts/vlm_robot_evidence.py contains the separate extra-
task and controlled handoff experiments. See docs/scheduler-interface.md for
the concrete MacroActionHandoff API. The compute scheduler remains external.

Raw robot observations and raw PEAR response archives remain in the run
directory; published summaries and exact artifact hashes identify the evidence.
No new Modal resources or long training run were used for this demonstration.

Handoff evidence:
  handoff-1-results.json: macro 2 alignment boundary, successful authority switch,
  failed task at 280 native steps; 16 student actions and 1 actual PEAR action.
  handoff-2-results.json: macro 3 grasp boundary, successful task at 114 steps;
  7 student actions and 1 actual PEAR close-gripper action. Student returned to
  control immediately afterward. Teacher query latency was 8.53 seconds.
  Both corresponding CPU student-only controls succeeded at 114 native steps;
  these are repeats of one start, not two distinct validation starts.

The two audit JSON files independently reproduce every student action from its
saved feature and the exact checkpoint, compare each PEAR response with the
executed command, and check every confirmed native transition and owner switch.
No encoder re-run or new native action was made during those audits.
handoff-grasp-native.mp4 is the unmodified recording. The captioned version adds
an actor banner outside the camera image, preserving all 115 native frames at
20 fps. The video represents simulation time; it does not include the teacher's
wall-clock query pause. handoff-source-v2.tar.gz preserves the follow-up driver;
source.zip preserves the original experiment and first handoff driver.

The extra zero-shot drawer/stove checks scored 0/8. All data used to train this
student were from the cream-cheese task. Neither the 3/3 development result nor
one successful configured handoff establishes broad task generalization,
autonomous risk detection, real-time physical robot control or TinyML/MCU
deployment. The demonstration ran locally on the Ubuntu PC, on GPU and CPU.
