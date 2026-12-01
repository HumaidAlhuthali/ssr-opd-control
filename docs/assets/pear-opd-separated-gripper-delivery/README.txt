PEAR separated-gripper integration reference — unqualified

Measured result

Frozen student-only native evaluation: TRAIN0 success in 8 macros / 111 steps,
TRAIN1 success in 10 / 131, TRAIN3 failure in 23 / 280 (2/3).
Frozen VAL10–29: 5/20 successes (25%); 15 failures reached the 280-step horizon.
There were zero teacher actions, optimizer updates, aborts or truncations.
The 95% Wilson lower bound is 0.111860, below the unchanged 0.6 student-TRIAL
gate. The runtime-bound controller remains teacher_startup. No live autonomous
handoff, deployment qualification, multi-task breadth or project completion is
claimed. student-train1-success.mp4 is the actual unmodified TRAIN1 video.

What this artifact is

This separate sibling starts from OPD600, duplicates its learned body for an
independent gripper branch, freezes the inherited arm/body/mixture parameters
and runs 100 ordinary state-mean marginal-NLL updates on the same 31 unique TRAIN
observations: eight K1 demonstrations plus 23 K2 student states. It collects no
new teacher queries, labels or native actions. The head has 1,130,560 parameters.
Original OPD600 arm outputs and mixture logits stay bitwise unchanged on 31
training plus 43 recorded inputs; initial converted outputs also match the
parent exactly. Its inherited 600 OPD steps and 100 new gripper-only steps do not
mean every parameter was updated 700 times. The original 400 K1 warmstart steps
remain separate.

TRAIN3 still fails arm/release coordination: the learned OPEN arrives while
backing away at the basket rim, and the cream cheese falls outside. The 5/20 held-out
result shows limited generalization. Both successes and failures remain in the
outer delivery record; no held-out state was used as a training label.

Contents and loading

candidate/ and natural-risk-support/ are exact copies of the reviewed private
bundles. The new outer delivery.json adds the closed validation result and pins
its exact CUDA runtime. Immutable inner metadata still carries no qualification.
The previous public OPD600 artifact and private original are unchanged.

Use packaging/handoff runtime commit 89bcf6364a27111ac892dcec14bff1e142a1eb35,
or the publication checkout with the same verified runtime files:

    from scripts.package_pear_candidate import load_candidate
    from scripts.bootstrap_pear_handoff import NaturalRiskInputs
    student, metadata = load_candidate("docs/assets/pear-opd-separated-gripper-delivery/candidate")
    risk = NaturalRiskInputs.from_sidecar(
        "docs/assets/pear-opd-separated-gripper-delivery/natural-risk-support",
        "docs/assets/pear-opd-separated-gripper-delivery/candidate")

Supply raw 4,254-dimensional features from the exact separately obtained frozen
SmolVLM-256M encoder and camera/proprioception/previous-transition contract in
metadata.json. The fixed normalizer includes semantic gain 0.05; do not refit it.
CLOSE=-1, HOLD=0, OPEN=+1; upstream HOLD preserves the native actuator command.
Native evidence uses a dense float32 CUDA encoder and CPU head, math SDPA and
TF32 disabled. CPU evidence or another checkpoint/runtime cannot substitute.

The raw head is trainable after loading, but its payload intentionally excludes
optimizer state and the requires_grad policy. Reapply the declared frozen-arm
scope if continuing this particular experiment; loading is not automatic
ordinary-OPD resumption. The support sidecar restores only existing TRAIN feature
bounds and causal empty-close inputs; it neither authorizes actions nor changes
admission thresholds. No compute scheduler is included.

experimental-source.zip contains exact reviewed experiment.py, conversion.py
and focused tests, plus their hash manifest. Original private plans, ancestry
and training rows are omitted, so it is reviewable source rather than a
standalone training reproduction. The separate conditional-OPEN modular
candidate has no outcome attributed to this artifact. See delivery.json for
all measured pins.
