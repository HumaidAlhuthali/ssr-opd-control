"""Check real student/transition provenance without a teacher or simulator."""

import base64
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from ssr_opd.pear import encode_action
from ssr_opd.transition_history import confirmed_transition, observation_binding
from ssr_opd.vlm_comparison import ConditionalMacroHead

SPEC = importlib.util.spec_from_file_location(
    "vlm_opd_round", Path(__file__).parents[1] / "scripts/vlm_opd_round.py",
)
round_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(round_module)


def make_context(native, index):
    buf = io.BytesIO()
    Image.new("RGB", (3, 3), (10, 20, 30)).save(buf, format="PNG")
    png = base64.b64encode(buf.getvalue()).decode()
    return dict(instruction="pick up the cream cheese and place it in the basket",
                images=[png, png], state=dict(arm=dict(x=40, y=0, z=20, roll=3.14,
                pitch=0, yaw=0), gripper=dict(width=7.7)), gripper_command=1.,
                native_steps=native, native_step_limit=280, robot_episode_id="unit-episode",
                robot_observation_id=index, previous_transition=None)


@pytest.fixture
def source(tmp_path):
    torch.manual_seed(7)
    head = ConditionalMacroHead(5, "mse", hidden=8)
    head.input_normalizer.configure_fixed(torch.zeros(5), torch.ones(5), feature_schema="unit")
    feature = torch.zeros(5)
    with torch.inference_mode():
        action = head.deterministic_action_tensor(feature[None])[0].tolist()
    raw = encode_action(action, clip=False)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(dict(model=head.state_dict(), spec=head.spec, updates=400,
                    encoder_manifest=dict(model_id="unit", revision="revision"),
                    source_sha256={"unit": "pin"}), checkpoint)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    reset, before, after = make_context(0, 0), make_context(20, 1), make_context(25, 2)
    before["previous_transition"] = confirmed_transition(
        reset, raw, before, "student", allow_unbounded_actions=True)
    after["previous_transition"] = confirmed_transition(
        before, raw, after, "student", allow_unbounded_actions=True)
    action_record = dict(actor="student", raw_macro=raw, normalized=action,
                         policy_checkpoint_sha256=sha(checkpoint))
    for name, value in (("before", before), ("after", after), ("action", action_record)):
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    torch.save(feature, tmp_path / "features.pt")
    row = dict(trial_id=1, turn_dir=str(tmp_path), checkpoint=str(checkpoint))
    return SimpleNamespace(sha=sha, source_hashes=lambda: {"unit": "pin"},
                           MODELS={"500m": ("unit", "revision")}), row


def edit(row, filename, mutate):
    p = Path(row["turn_dir"]) / filename
    value = json.loads(p.read_text())
    mutate(value)
    p.write_text(json.dumps(value))


def test_actual_student_action_reproduced_from_frozen_head(source):
    base, row = source
    uid, observation, after, action, checkpoint = round_module.verified_state(base, row)
    assert uid == "unit-episode:native-20"
    assert observation.context["native_steps"] == 20
    assert after["native_steps"] == 25 and action["actor"] == "student"
    assert checkpoint["updates"] == 400


def test_validation_state_cannot_enter_training(source):
    base, row = source
    row["trial_id"] = 10
    with pytest.raises(ValueError, match="TRAIN"):
        round_module.verified_state(base, row)


def test_teacher_owned_source_cannot_claim_student_data(source):
    base, row = source
    edit(row, "action.json", lambda a: a.update(actor="teacher"))
    with pytest.raises(ValueError, match="TRAIN"):
        round_module.verified_state(base, row)


def test_unexecuted_action_cannot_be_used_as_confirmation(source):
    base, row = source
    edit(row, "action.json", lambda a: a["raw_macro"]["arm"].update(x=5))
    with pytest.raises(ValueError, match="confirmed"):
        round_module.verified_state(base, row)


def test_observation_cannot_be_replaced_with_future_camera(source):
    base, row = source
    edit(row, "before.json", lambda a: a["state"]["arm"].update(x=99))
    with pytest.raises(ValueError):
        round_module.verified_state(base, row)


def test_wrong_feature_vector_cannot_claim_recorded_policy_action(source):
    base, row = source
    edit(row, "action.json", lambda a: a["normalized"].__setitem__(0, .6))
    with pytest.raises(ValueError, match="reproduce"):
        round_module.verified_state(base, row)


def test_no_teacher_request_for_unequal_comparison_budgets(tmp_path):
    rows = [dict(size="256m", objective="mse"), dict(size="500m", objective="mse")]
    rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError, match="Equal selected-state"):
        round_module.collect(dict(states=rows), tmp_path, 0, None)


@pytest.fixture
def handoff_source(source):
    base, row = source
    root = Path(row["turn_dir"])
    before = json.loads((root / "before.json").read_text())
    action = json.loads((root / "action.json").read_text())
    modern = dict(owner="student", policy_id=action["policy_checkpoint_sha256"],
                  raw_macro=action["raw_macro"], observation_sha256=observation_binding(before))
    (root / "action.json").write_text(json.dumps(modern))
    row.update(provenance_schema="macro-handoff-v1", suite="libero_object", task_id=6,
               trial_id=9, size="500m", objective="mse")
    summary = dict(suite="libero_object", task_id=6, trial_id=9, complete=True, success=False,
                   checkpoint_sha256=modern["policy_id"], teacher_macros=0, student_macros=10,
                   macros=10, native_step_limit=280, native_steps=280)
    (root.parent / "summary.json").write_text(json.dumps(summary))
    return base, row


def test_handoff_records_preserve_actual_task_and_reconstruct_action(handoff_source):
    base, row = handoff_source
    result = round_module.verified_state(base, row)
    assert result[3]["actor"] == "student"
    assert len(result[3]["normalized"]) == 7
    assert "normalized" not in json.loads((Path(row["turn_dir"]) / "action.json").read_text())


def test_handoff_record_cannot_relabel_a_validation_episode(handoff_source):
    base, row = handoff_source
    row["trial_id"] = 1
    with pytest.raises(ValueError, match="complete TRAIN task"):
        round_module.verified_state(base, row)


def test_handoff_record_rejects_wrong_observation_ticket(handoff_source):
    base, row = handoff_source
    edit(row, "action.json", lambda a: a.update(observation_sha256="wrong"))
    with pytest.raises(ValueError, match="different observation"):
        round_module.verified_state(base, row)


def test_corrections_cannot_claim_another_loss_family(handoff_source):
    base, row = handoff_source
    row["objective"] = "forward_kl"
    with pytest.raises(ValueError, match="actual parent"):
        round_module.verified_state(base, row)


def test_own_policy_subset_excludes_other_losses_models_and_parents():
    rows = [dict(origin="teacher_demonstration")]
    for size, objective, parent in [("500m", "mse", "parent"), ("500m", "forward_kl", "parent"),
                                  ("256m", "mse", "parent"), ("500m", "mse", "other")]:
        rows.append(dict(origin="current_on_policy_pool", selection=dict(
            size=size, objective=objective, checkpoint=parent)))
    data = dict(rows=rows, features=torch.arange(5)[:, None], targets=torch.arange(5)[:, None],
                valid=torch.ones(5, 1, dtype=torch.bool))
    selected = round_module.own_policy_subset(data, "500m", "mse", "parent")
    assert selected["features"].flatten().tolist() == [0, 1]
    assert selected["current_student_on_policy_states"] == 1
    assert len(data["rows"]) == 5
    with pytest.raises(ValueError, match="exact parent"):
        round_module.own_policy_subset(data, "500m", "mse", "missing")
