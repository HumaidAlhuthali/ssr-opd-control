PEAR OPD600 integration candidate — unqualified

This package contains the actual 600-update distributional OPD head after 8 archived
PEAR demonstration states and 21 student-owned K=2 correction states. The initial
shared demonstration warmstart used 400 updates; the 600 OPD updates are additional.
The 3 frozen TRAIN diagnostics scored 1/3: TRAIN0 succeeded 8 macros/111 native steps;
TRAIN1 and TRAIN3 failed at 280 native steps. There is no held-out qualification,
production approval or demonstrated autonomous handoff attached to this candidate.

Runtime and source identity

Use repository runtime commit f24006f772303508a8fa8ce215460abb264c07aa for the
packaging and handoff APIs. Training used the separate frozen source commit
ba75696370ee5e15b1c4b35e2e31376e8b153815. The older training commit alone lacks the
portable sidecar API. delivery.json pins both commits, source hashes, checkpoint,
artifacts and evaluation evidence. Do not replace the normalizer or refit its
statistics. Semantic gain 0.05 is already encoded in the saved buffers.

Contents

candidate/ is the unchanged strict four-file head bundle: head.pt, student.pt2,
metadata.json and integrity.json. It includes the raw trainable head and fixed
normalizer, not the external encoder or optimizer. natural-risk-support/ is a
separate three-file bundle with only per-feature low/high bounds and provenance.
No observations, labels, images, private ancestry paths or teacher credentials
are required to load either portable bundle. The compute scheduler is excluded.

Loading from the pinned repository runtime

    from scripts.package_pear_candidate import load_candidate
    from scripts.bootstrap_pear_handoff import NaturalRiskInputs
    student, metadata = load_candidate("path/to/delivery/candidate")
    risk = NaturalRiskInputs.from_sidecar(
        "path/to/delivery/natural-risk-support", "path/to/delivery/candidate")

The sidecar loader restores SupportMonitor bounds without fitting. It verifies
candidate identity, feature schema, kernel/source hashes and fixed rules. Use the
existing handoff controller's admission, hysteresis, freshness and action-authority
gates. These signal inputs do not select or generate robot actions and cannot
bypass controller admission.

The external frozen encoder is HuggingFaceTB/SmolVLM-256M-Instruct, revision
d039ab0d4b9311b617e8ffec1d06c8464364aeb3. Its exact camera preprocessing, causal
history, 4254-dimensional raw feature order and upstream macro units are recorded
in candidate/metadata.json. Provide original agentview/wrist images and confirmed
causal transition context; no privileged object state is part of this contract.
The action head selects the highest-weight mixture component and its categorical
gripper: CLOSE=-1, HOLD=0, OPEN=+1. Upstream HOLD preserves the actuator command.

Verification and limits

Both serialized head formats reproduce all 29 actual saved TRAIN states with
exact gripper and zero normalized arm error after relocation from Ubuntu to Mac.
The head/normalizer buffers and support bounds match exactly; neither loader
fits anything. Native 600 evaluation used CUDA float32 encoder/CPU head, math SDPA
and TF32 off; it is an explicit runtime override, not identical CPU execution.
The 55 recorded CPU/GPU parity cases use the same 600 head on both feature sets,
not the older 500 actor's recorded actions. No CUDA600 held-out validation exists.

The risk adapter combines an uncalibrated feature-range heuristic with an
immediate confirmed-close/near-zero-gap cue. It has not established an admitted,
autonomous risk handoff on this checkpoint. Future release-phase/R9 corrections
must be packaged separately; they must never overwrite this 600 artifact.
