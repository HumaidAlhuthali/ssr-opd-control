"""Production collection retains exact raw supervision without changing execution."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from ssr_opd import experiment
from ssr_opd.config import Config
from ssr_opd.observation_archive import load_labeled_observation
from ssr_opd.pear import image_to_base64
from ssr_opd.policy import Student
from ssr_opd.replay import ReplayBuffer
from ssr_opd.trainer import DistillationTrainer, SupportMonitor
from ssr_opd.types import Observation, TeacherTarget


def config(**changes):
    options = dict(
        environment="pear_libero", pear_root="unused", simulator_python="unused",
        student_encoder="smolvlm", labels_per_iteration=5, max_steps=2,
        teacher_samples=2, teacher_workers=2, max_pending=2, hidden=8,
        train_trials=[0, 1, 2], validation_trials=list(range(10, 40)),
        test_trials=list(range(40, 50)), handoff={"min_validation_episodes": 10},
    )
    options.update(changes)
    return Config(**options)


class CameraEnv:
    def __init__(self):
        self.originals, self.actions = {}, []
        self.encoder = SimpleNamespace(manifest={"feature_schema": "test-cameras-v1"})
        self.trial = self.step_number = 0
        self.current = None

    def observation(self):
        value = self.trial * 10 + self.step_number
        images = [image_to_base64(Image.new("RGB", (2, 2), color)) for color in (
            (value, 10, 20), (30, value, 40),
        )]
        context = dict(
            images=images, instruction="put bowl on plate",
            state=dict(arm=dict(x=float(value), y=0., z=20., roll=0., pitch=0., yaw=0.),
                       gripper={"width": 8.}),
            native_steps=self.step_number, native_step_limit=10, gripper_command=1.,
            motion_outcome="reached",
        )
        self.originals[value] = list(images)
        self.current = Observation(np.full(7, value, np.float32), context)
        return self.current

    def reset(self, trial):
        self.trial, self.step_number = trial, 0
        return self.observation()

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        # Emulate a simulator reusing mutable buffers for its previous result.
        self.current.features.fill(-999)
        self.current.context["state"]["arm"]["x"] = -999.
        self.current.context["images"][0] = "mutated-after-motion"
        self.step_number += 1
        return self.observation(), False, False


class RecordingTeacher:
    def __init__(self):
        self.seen = []

    def act(self, observation):
        raise AssertionError("Training collection must retain and reuse the full K-sample target")

    def label(self, observation):
        value = float(observation.features[0])
        assert value == observation.context["state"]["arm"]["x"]
        assert value >= 0
        self.seen.append(value)
        values = np.zeros((2, 7), np.float32)
        values[:, 0] = value + np.array([.1, -.1], np.float32)
        return TeacherTarget("samples", values)


class ActionStudent:
    def eval(self):
        return self

    def act(self, features):
        return np.array([2., 0., 0., 0., 0., 0., 0.], np.float32), 0.


def collect(config, root, *, iteration=1, episode_index=0, replay=None):
    env, teacher = CameraEnv(), RecordingTeacher()
    replay = replay if replay is not None else ReplayBuffer(100)
    next_episode, metrics = experiment.collect(
        env, teacher, ActionStudent(), replay, config, iteration, episode_index,
        np.random.default_rng(0), None, SupportMonitor(), observation_archive=root,
    )
    return env, teacher, replay, next_episode, metrics


def test_async_robot_collection_archives_immutable_originals_and_exact_targets(tmp_path):
    env, teacher, replay, _, metrics = collect(config(), tmp_path / "raw")
    assert metrics["teacher_executed_moves"] == 0
    assert metrics["student_executed_moves"] == replay.total_labels == 5
    assert len(teacher.seen) == len(env.actions) == 5
    descriptor = metrics["observation_archive"]
    assert descriptor["labels"] == 5
    assert experiment.restore_observation_archives([descriptor]) == [descriptor]
    index = json.loads((tmp_path / "raw/index.json").read_text())
    assert [row["uid"] for row in index["records"]] == [e.uid for e in replay.items]
    for example in replay.items:
        observation, target, metadata = load_labeled_observation(tmp_path / "raw", example.uid)
        value = int(example.features[0])
        assert observation.context["images"] == env.originals[value]
        assert observation.context["state"]["arm"]["x"] == value
        np.testing.assert_array_equal(observation.features, example.features)
        np.testing.assert_array_equal(target.values, example.target.values)
        assert metadata["behavior"] == "student"
        assert metadata["policy_version"] == 0
        assert metadata["executed_action"] == [1., 0., 0., 0., 0., 0., 0.]
        assert metadata["native_steps_after"] == observation.context["native_steps"] + 1
        assert metadata["encoder_spatial_side"] == 0
        assert metadata["feature_schema"] == "test-cameras-v1"
        assert metadata["trial_id"] in config().train_trials


def test_robot_collection_cannot_silently_skip_archive(tmp_path):
    with pytest.raises(ValueError, match="requires a raw observation archive"):
        experiment.collect(CameraEnv(), RecordingTeacher(), ActionStudent(), ReplayBuffer(5),
                           config(), 1, 0, np.random.default_rng(0), None, SupportMonitor())
    collect(config(labels_per_iteration=1), tmp_path / "raw")
    with pytest.raises(FileExistsError, match="fresh immutable archive"):
        collect(config(labels_per_iteration=1), tmp_path / "raw")


def test_mixed_robot_collection_cannot_bypass_handoff_arbitration(tmp_path):
    env, teacher, replay = CameraEnv(), RecordingTeacher(), ReplayBuffer(5)
    root = tmp_path / "unstarted"
    with pytest.raises(ValueError, match="separate handoff evaluation"):
        experiment.collect(env, teacher, ActionStudent(), replay, config(mode="handoff"),
                           1, 0, np.random.default_rng(0), None, SupportMonitor(),
                           observation_archive=root)
    assert env.actions == [] and teacher.seen == [] and replay.total_labels == 0
    assert not root.exists()


def test_failed_archive_write_never_adds_unarchived_supervision(monkeypatch, tmp_path):
    from ssr_opd import observation_archive

    replay = ReplayBuffer(5)

    def failure(*args, **kwargs):
        raise OSError("archive unavailable")

    monkeypatch.setattr(observation_archive, "save_labeled_observation", failure)
    with pytest.raises(OSError, match="archive unavailable"):
        collect(config(labels_per_iteration=1), tmp_path / "raw", replay=replay)
    assert replay.total_labels == 0
    assert not (tmp_path / "raw/index.json").exists()


def test_teacher_behavior_is_not_mislabeled_as_student_data(tmp_path):
    env, teacher, replay, _, metrics = collect(config(mode="off_policy", labels_per_iteration=2),
                                              tmp_path / "off-policy")
    assert metrics["teacher_executed_moves"] == 2
    assert metrics["student_executed_moves"] == 0
    assert metrics["teacher_queries"] == len(teacher.seen) == replay.total_labels == 2
    for action, example in zip(env.actions, replay.items, strict=True):
        assert example.target.values.shape == (2, 7)
        assert any(np.array_equal(action, sample) for sample in example.target.values)
        _, _, metadata = load_labeled_observation(tmp_path / "off-policy", example.uid)
        assert example.behavior == metadata["behavior"] == "teacher"


def test_archive_references_survive_checkpoint_resume_without_changing_rng(tmp_path):
    cfg = config(labels_per_iteration=2)
    _, _, replay, episode, metrics = collect(cfg, tmp_path / "source-raw")
    student = Student(7, 7, "samples", hidden=8, gripper_mode="categorical")
    trainer = DistillationTrainer(student, cfg.learning_rate)
    rng = np.random.default_rng(17)
    path = tmp_path / "checkpoint.pt"
    archives = [metrics["observation_archive"]]
    experiment.save_checkpoint(path, student, trainer, replay, None, cfg, 1, episode, rng, [],
                               observation_archives=archives)
    saved = torch.load(path, weights_only=True)
    restored_student = Student(**student.spec)
    restored_trainer = DistillationTrainer(restored_student, cfg.learning_rate)
    restored_replay = ReplayBuffer(100)
    restored_rng = np.random.default_rng(999)
    state = experiment.load_checkpoint(path, restored_student, restored_trainer, restored_replay,
                                       cfg, restored_rng)
    assert state["observation_archives"] == archives
    assert restored_rng.bit_generator.state == rng.bit_generator.state
    assert torch.equal(torch.get_rng_state(), saved["torch_rng"])
    for example in restored_replay.items:
        observation, target, _ = load_labeled_observation(archives[0]["root"], example.uid)
        np.testing.assert_array_equal(observation.features, example.features)
        np.testing.assert_array_equal(target.values, example.target.values)
    for name, value in restored_student.state_dict().items():
        torch.testing.assert_close(value, student.state_dict()[name], rtol=0, atol=0)
    index = tmp_path / "source-raw/index.json"
    index.write_text(index.read_text() + " ")
    with pytest.raises(ValueError, match="index changed"):
        experiment.restore_observation_archives(archives)
