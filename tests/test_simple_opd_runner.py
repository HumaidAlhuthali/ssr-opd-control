"""Bounded runner tests: real learning, deterministic fake transitions, no LIBERO."""

import hashlib
import importlib.util
import json
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from ssr_opd.types import Observation

SCRIPT = Path(__file__).parents[1] / "scripts/run_simple_libero_opd.py"
SPEC = importlib.util.spec_from_file_location("simple_opd_runner_tests", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class FakeTeacher:
    """State-conditioned exact labels; physics and teacher quality are out of scope."""

    def __init__(self, arm_std):
        self.std = np.asarray(arm_std, dtype=np.float32)
        self.manifest = dict(kind="test_numerical_teacher", variant="v1",
                             arm_std=self.std.tolist())

    def distribution(self, observation):
        mean = observation.features[4:10] * np.float32(.2)
        gripper = np.array([.2, .3, .5], dtype=np.float32)
        return mean, self.std.copy(), gripper

    def act(self, observation):
        mean, _, _ = self.distribution(observation)
        return np.concatenate((mean, [1.])).astype(np.float32)


class FakeEnv:
    feature_dim = len(runner.FEATURE_FIELDS)
    instances = []

    def __init__(self, _pear_root, _simulator_python, *, task):
        self.task = task
        self.closed = False
        self.reset_trials = []
        self.instances.append(self)

    def _observation(self, actor=None):
        return Observation(self.features.copy(), dict(
            native_steps=self.steps, native_step_limit=3, executed_actor=actor,
        ))

    def reset(self, trial):
        self.reset_trials.append(trial)
        self.steps = 0
        self.features = np.zeros(self.feature_dim, dtype=np.float32)
        self.features[list(runner.TASKS).index(self.task)] = 1
        self.features[4:10] = np.arange(6, dtype=np.float32) * .01 + trial * .02
        return self._observation()

    def step_with_actor(self, action, *, actor):
        self.steps += 1
        # Preserve the dependence of subsequent visited states on the sampled
        # student action, so a restored model or RNG error changes the replay.
        self.features[4:10] += np.asarray(action[:6], dtype=np.float32) * .1
        self.features[13] = float(action[-1])
        # Synthetic teacher success allows the runner's teacher gate. Students
        # always finish unsuccessfully so the second learning round is exercised.
        success = actor == "teacher"
        return self._observation(actor), self.steps == 3 or success, success

    def close(self):
        self.closed = True


@pytest.fixture
def fake_runner(monkeypatch):
    FakeEnv.instances = []
    monkeypatch.setattr(runner, "SimpleLibero", FakeEnv)
    monkeypatch.setattr(runner, "SimpleTeacher", FakeTeacher)
    return runner


def arguments(output, **changes):
    settings = dict(
        output=str(output), resume=None, resume_from_runner_sha256=None,
        tasks=["cream_cheese", "butter"],
        pear_root="unused", simulator_python="unused", iterations=1,
        labels_per_task=5, updates_per_iteration=3, batch_size=7,
        recent_fraction=.5, replay_capacity=12, hidden=8, learning_rate=.001,
        separate_gripper_body=False,
        action_std=[.01, .01, .01, .002, .002, .002], seed=17,
        evaluate_handoff=False,
    )
    settings.update(changes)
    return Namespace(**settings)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def assert_exact(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        assert left.dtype == right.dtype and left.shape == right.shape
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_exact(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for first, second in zip(left, right, strict=True):
            assert_exact(first, second)
    else:
        assert left == right


@pytest.mark.parametrize("separate_gripper_body", [False, True])
def test_resume_matches_uninterrupted_learning_and_collection_exactly(
    fake_runner, tmp_path, separate_gripper_body,
):
    uninterrupted = tmp_path / "uninterrupted"
    first = tmp_path / "first"
    resumed = tmp_path / "resumed"
    model_args = dict(separate_gripper_body=separate_gripper_body)
    fake_runner.run(arguments(uninterrupted, iterations=2, **model_args))
    fake_runner.run(arguments(first, **model_args))
    inherited_path = first / "checkpoint.pt"
    inherited_bytes = inherited_path.read_bytes()
    inherited = load_checkpoint(inherited_path)
    # Ambient randomness must have no influence after restoring both generators.
    torch.manual_seed(9481)
    torch.randn(19)
    np.random.seed(413)
    fake_runner.run(arguments(resumed, resume=str(inherited_path), **model_args))
    expected = load_checkpoint(uninterrupted / "checkpoint.pt")
    actual = load_checkpoint(resumed / "checkpoint.pt")
    for key in (
        "kind", "model_spec", "model", "optimizer", "input_calibration", "replay",
        "updates", "labels", "iteration", "teacher_executed_training_moves",
        "student_executed_training_moves", "torch_rng", "numpy_rng", "episode_indices",
    ):
        assert_exact(actual[key], expected[key])
    assert actual["updates"] == 6 and actual["labels"] == 20 and actual["iteration"] == 2
    assert actual["teacher_executed_training_moves"] == 0
    assert actual["student_executed_training_moves"] == 20
    assert actual["episode_indices"] == {"cream_cheese": 4, "butter": 4}
    assert len(actual["replay"][0]) == 12  # Older student states survive capacity trimming.
    assert not torch.equal(inherited["torch_rng"], actual["torch_rng"])
    assert inherited["numpy_rng"] != actual["numpy_rng"]
    provenance = json.loads((resumed / "collection-002.json").read_text())
    assert provenance == json.loads((uninterrupted / "collection-002.json").read_text())
    assert {item["trial_id"] for item in provenance} == {2, 3}
    assert all(item["actor"] == "student" and item["policy_updates"] == 3
               for item in provenance)
    with np.load(resumed / "batch-002.npz") as left, np.load(
        uninterrupted / "batch-002.npz",
    ) as right:
        for name in left.files:
            np.testing.assert_array_equal(left[name], right[name])
    resume_info = actual["config"]["resume_provenance"]
    assert resume_info["checkpoint_sha256"] == hashlib.sha256(inherited_bytes).hexdigest()
    assert resume_info["inherited_updates"] == 3 and resume_info["inherited_labels"] == 10
    assert resume_info["inherited_iterations"] == 1
    assert resume_info["runner_source"]["previous_sha256"] == (
        resume_info["runner_source"]["current_sha256"]
    )
    assert resume_info["runner_source"]["explicit_migration"] is False
    assert inherited_path.read_bytes() == inherited_bytes
    assert (resumed / "resumed_student.json").exists()
    assert not (resumed / "untrained_student.json").exists()
    assert all(env.closed for env in FakeEnv.instances)

    metadata = actual["input_calibration"]
    assert metadata["kind"] == "declared-physical-scales-v1"
    assert metadata["feature_schema"] == fake_runner.FEATURE_SCHEMA
    assert metadata["estimated_from_data"] is False
    assert actual["model_spec"]["feature_normalization"] == "standardize"
    assert bool(actual["model"]["input_normalizer.fitted"])
    for field in ("mean", "scale"):
        torch.testing.assert_close(
            actual["model"][f"input_normalizer.{field}"],
            torch.tensor(metadata[field]), rtol=0, atol=0,
        )


@pytest.fixture
def initial_checkpoint(fake_runner, tmp_path):
    directory = tmp_path / "initial"
    fake_runner.run(arguments(directory))
    FakeEnv.instances.clear()
    return directory / "checkpoint.pt"


@pytest.mark.parametrize("changes", [
    {"tasks": ["butter", "cream_cheese"]}, {"hidden": 16}, {"learning_rate": .002},
    {"action_std": [.02, .01, .01, .002, .002, .002]}, {"seed": 18},
    {"batch_size": 8}, {"recent_fraction": .75}, {"replay_capacity": 14},
    {"labels_per_task": 6}, {"updates_per_iteration": 4},
    {"separate_gripper_body": True},
])
def test_resume_rejects_changed_training_protocol_before_environment_creation(
    fake_runner, initial_checkpoint, tmp_path, changes,
):
    with pytest.raises(ValueError, match="identical teacher and training protocol"):
        fake_runner.run(arguments(tmp_path / "rejected", resume=str(initial_checkpoint), **changes))
    assert FakeEnv.instances == []


def set_previous_runner_hash(checkpoint, digest):
    path = checkpoint.parent / "source_hashes.json"
    sources = json.loads(path.read_text())
    sources["scripts/run_simple_libero_opd.py"] = digest
    path.write_text(json.dumps(sources))


def test_resume_rejects_changed_runner_by_default(fake_runner, initial_checkpoint, tmp_path):
    set_previous_runner_hash(initial_checkpoint, "a" * 64)
    with pytest.raises(ValueError, match="Resume source changed: scripts/run_simple_libero_opd.py"):
        fake_runner.run(arguments(tmp_path / "rejected", resume=str(initial_checkpoint)))
    assert FakeEnv.instances == []


@pytest.mark.parametrize("digest", [None, "not-a-digest", "a" * 63, "A" * 64])
def test_resume_requires_canonical_recorded_runner_hash(
    fake_runner, initial_checkpoint, tmp_path, digest,
):
    set_previous_runner_hash(initial_checkpoint, digest)
    with pytest.raises(ValueError, match="valid runner SHA-256"):
        fake_runner.run(arguments(tmp_path / "rejected", resume=str(initial_checkpoint)))
    assert FakeEnv.instances == []


@pytest.mark.parametrize("digest", ["", "*", "a" * 63, "g" * 64, "b" * 64])
def test_legacy_migration_requires_exact_explicit_digest(
    fake_runner, initial_checkpoint, tmp_path, digest,
):
    set_previous_runner_hash(initial_checkpoint, "a" * 64)
    with pytest.raises(ValueError, match="Reviewed legacy runner SHA-256"):
        fake_runner.run(arguments(tmp_path / "rejected", resume=str(initial_checkpoint),
                                  resume_from_runner_sha256=digest))
    assert FakeEnv.instances == []


def test_explicit_runner_migration_records_both_sources(fake_runner, initial_checkpoint, tmp_path):
    old_digest = "a" * 64
    set_previous_runner_hash(initial_checkpoint, old_digest)
    output = tmp_path / "migrated"
    fake_runner.run(arguments(output, resume=str(initial_checkpoint),
                              resume_from_runner_sha256=old_digest))
    state = load_checkpoint(output / "checkpoint.pt")
    provenance = state["config"]["resume_provenance"]["runner_source"]
    assert provenance == dict(path="scripts/run_simple_libero_opd.py",
                              previous_sha256=old_digest,
                              current_sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
                              explicit_migration=True)
    assert state["updates"] == 6 and state["labels"] == 20


def test_runner_migration_does_not_allow_changed_teacher_source(
    fake_runner, initial_checkpoint, tmp_path,
):
    set_previous_runner_hash(initial_checkpoint, "a" * 64)
    path = initial_checkpoint.parent / "source_hashes.json"
    sources = json.loads(path.read_text())
    sources["src/ssr_opd/simple_libero.py"] = "b" * 64
    path.write_text(json.dumps(sources))
    with pytest.raises(ValueError, match="Resume source changed: src/ssr_opd/simple_libero.py"):
        fake_runner.run(arguments(tmp_path / "rejected", resume=str(initial_checkpoint),
                                  resume_from_runner_sha256="a" * 64))
    assert FakeEnv.instances == []


def test_runner_migration_without_resume_is_rejected(fake_runner, tmp_path):
    with pytest.raises(ValueError, match="requires --resume"):
        fake_runner.run(arguments(tmp_path / "rejected", resume_from_runner_sha256="a" * 64))
    assert FakeEnv.instances == []


def test_legacy_absent_gripper_body_flag_retains_shared_model(
    fake_runner, initial_checkpoint, tmp_path,
):
    state = load_checkpoint(initial_checkpoint)
    del state["config"]["separate_gripper_body"]
    torch.save(state, initial_checkpoint)
    output = tmp_path / "legacy-shared"
    fake_runner.run(arguments(output, resume=str(initial_checkpoint)))
    resumed = load_checkpoint(output / "checkpoint.pt")
    assert not resumed["model_spec"].get("separate_gripper_body", False)
    assert resumed["updates"] == 6


@pytest.mark.parametrize("change", ["teacher_manifest", "feature_schema", "task_contracts"])
def test_resume_rejects_changed_teacher_or_observation_contract(
    fake_runner, initial_checkpoint, tmp_path, change,
):
    state = load_checkpoint(initial_checkpoint)
    state["config"][change] = {"incompatible": True}
    torch.save(state, initial_checkpoint)
    with pytest.raises(ValueError, match="identical teacher and training protocol"):
        fake_runner.run(arguments(tmp_path / "rejected", resume=str(initial_checkpoint)))
    assert FakeEnv.instances == []


@pytest.mark.parametrize("name", [
    "simple_libero", "simple_libero_worker", "gaussian_opd", "policy",
    "feature_normalization", "hybrid_distribution", "losses", "pear",
])
def test_resume_rejects_changed_teacher_or_training_source(
    fake_runner, initial_checkpoint, tmp_path, name,
):
    path = initial_checkpoint.parent / "source_hashes.json"
    hashes = json.loads(path.read_text())
    hashes[f"src/ssr_opd/{name}.py"] = "0" * 64
    path.write_text(json.dumps(hashes))
    with pytest.raises(ValueError, match="Resume source changed"):
        fake_runner.run(arguments(tmp_path / "rejected", resume=str(initial_checkpoint)))
    assert FakeEnv.instances == []


@pytest.mark.parametrize("field,value", [
    ("teacher_executed_training_moves", 1), ("student_executed_training_moves", 9),
])
def test_resume_rejects_non_student_training_provenance(
    fake_runner, initial_checkpoint, tmp_path, field, value,
):
    state = load_checkpoint(initial_checkpoint)
    state[field] = value
    torch.save(state, initial_checkpoint)
    with pytest.raises(ValueError, match="exclusively student-executed"):
        fake_runner.run(arguments(tmp_path / "rejected", resume=str(initial_checkpoint)))
    assert FakeEnv.instances == []


@pytest.mark.parametrize("change", [
    "schema", "metadata_scale", "buffer_scale", "metadata_and_buffer", "unfitted",
])
def test_resume_rejects_inconsistent_normalization_provenance(
    fake_runner, initial_checkpoint, tmp_path, change,
):
    state = deepcopy(load_checkpoint(initial_checkpoint))
    if change == "schema":
        state["input_calibration"]["feature_schema"] = "different-schema"
    elif change == "metadata_scale":
        state["input_calibration"]["scale"][0] = 3.
    elif change == "metadata_and_buffer":
        state["input_calibration"]["scale"][0] = 3.
        state["model"]["input_normalizer.scale"][0] = 3.
    elif change == "unfitted":
        state["model"]["input_normalizer.fitted"].fill_(False)
    else:
        state["model"]["input_normalizer.scale"][0] = 3.
    torch.save(state, initial_checkpoint)
    with pytest.raises(ValueError, match="[Nn]ormalization|[Cc]alibration"):
        fake_runner.run(arguments(tmp_path / "rejected", resume=str(initial_checkpoint)))
    assert FakeEnv.instances == []
