import io

import pytest
import torch
from torch import nn

from ssr_opd.feature_normalization import FeatureStandardizer
from ssr_opd.vlm import encoder_preprocessing_manifest


def test_declared_physical_scales_are_fixed_and_checkpointed():
    transform = FeatureStandardizer(2).configure_fixed(
        [0., 0.], [.1, 1.], feature_schema="state-v2",
    )
    x = torch.tensor([[.02, 1.]])
    torch.testing.assert_close(transform(x), torch.tensor([[.2, 1.]]))
    assert transform.calibration_metadata["estimated_from_data"] is False
    restored = FeatureStandardizer(2)
    restored.load_state_dict(transform.state_dict())
    torch.testing.assert_close(restored(x), transform(x), rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="never refit"):
        transform.configure_fixed([0., 0.], [1., 1.], feature_schema="changed")
    for scale in ([0., 1.], [float("nan"), 1.], [1.]):
        with pytest.raises(ValueError, match="Fixed calibration"):
            FeatureStandardizer(2).configure_fixed([0., 0.], scale, feature_schema="state-v2")


def test_calibration_checkpoint_preserves_exact_training_transform():
    training = torch.tensor([[100.0, 7.0, -2.0], [102.0, 7.0, 2.0]])
    standardizer = FeatureStandardizer(3).fit(training)
    validation = torch.tensor([[110.0, 8.0, 6.0]])
    expected = standardizer(validation)
    assert torch.isfinite(expected).all()
    assert expected[0, 0] == 9  # Validation must not refit or clip the calibration range.
    buffer = io.BytesIO()
    torch.save(standardizer.state_dict(), buffer)
    buffer.seek(0)
    restored = FeatureStandardizer(3)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    assert bool(restored.fitted)
    assert torch.equal(restored(validation), expected)
    assert torch.equal(restored(training[0]), standardizer(training[0]))
    assert not list(restored.parameters())
    with pytest.raises(RuntimeError, match="already fitted"):
        restored.fit(validation.repeat(2, 1))


def test_calibration_is_required_and_rejects_invalid_observations():
    standardizer = FeatureStandardizer(2)
    with pytest.raises(RuntimeError, match="Fit feature"):
        standardizer(torch.ones(1, 2))
    for invalid in (torch.ones(1, 2), torch.ones(3, 3), torch.empty(0, 2),
                    torch.tensor([[0.0, 1.0], [float("nan"), 2.0]])):
        with pytest.raises(ValueError):
            standardizer.fit(invalid)
    standardizer.fit(torch.zeros(2, 2))
    assert torch.equal(standardizer(torch.zeros(2, 2)), torch.zeros(2, 2))
    with pytest.raises(ValueError):
        standardizer(torch.tensor([float("inf"), 0.0]))
    with pytest.raises(ValueError):
        standardizer(torch.ones(2, 2, 2))


def test_fitted_transform_exports_and_unfitted_transform_cannot_export():
    inputs = torch.tensor([[1000.1, -900.2], [999.8, -900.0]])
    standardizer = FeatureStandardizer(2).fit(inputs)
    exported = torch.export.export(standardizer, (inputs,)).module()
    assert torch.equal(exported(inputs), standardizer(inputs))
    with pytest.raises(RuntimeError, match="Fit feature"):
        torch.export.export(FeatureStandardizer(2), (inputs,))
    standardizer.load_state_dict(FeatureStandardizer(2).state_dict())
    with pytest.raises(RuntimeError, match="Fit feature"):
        standardizer(inputs)


def test_normalization_allows_conditional_learning_with_large_common_embedding():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    variation = torch.randn(64, 4) * 0.2
    observations = variation + torch.tensor([1000.0, -2000.0, 1500.0, 3000.0])
    targets = torch.stack((variation[:, 0] - variation[:, 1], variation[:, 2]), -1)
    transform = FeatureStandardizer(4).fit(observations)
    head = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
    optimizer = torch.optim.Adam(head.parameters(), lr=0.01)
    for _ in range(300):
        loss = (head(transform(observations)) - targets).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predictions = head(transform(observations))
        error = (predictions - targets).abs().mean()
        shuffled_error = (head(transform(observations.roll(1, 0))) - targets).abs().mean()
    assert error < 0.02
    assert shuffled_error > 5 * error


def continuous_calibration():
    manifest = encoder_preprocessing_manifest("synthetic", "fixture", 3, 2, "continuous")
    features = torch.zeros(4, manifest["feature_dim"])
    features[:, :3] = torch.tensor([
        [100., -500., 7.], [100.1, -499.9, 7.], [99.9, -500.2, 7.], [100.2, -499.8, 7.],
    ])
    features[:, 3:27] = 0.25
    features[:, 27:30] = torch.tensor([2.25, -0.05, 1.3])
    features[:, 33:36] = torch.tensor([-1., 1., 1.])
    features[:, 36] = 0.95
    features[:, 37] = 1.0
    return features, manifest


def test_continuous_physical_blocks_do_not_amplify_unseen_motion_from_reset_variance():
    training, manifest = continuous_calibration()
    normalizer = FeatureStandardizer(training.shape[1]).fit(training, manifest)
    legacy = FeatureStandardizer(training.shape[1]).fit(training)
    changed = training[0].clone()
    changed[3:27] = 0.9   # Appearance change after motion.
    changed[27:30] += 1  # 20 cm motion in already-normalized XYZ.
    changed[30:36] = torch.tensor([0.001, 0., 0., -1., 1., 1.])
    changed[36:] = torch.tensor([0., -1.])
    transformed = normalizer(changed)
    torch.testing.assert_close(transformed[3:27], torch.full((24,), 0.8))
    torch.testing.assert_close(transformed[27:30], torch.ones(3))
    torch.testing.assert_close(transformed[30:36], changed[30:36])
    torch.testing.assert_close(transformed[36:], torch.tensor([-1., -1.]))
    assert legacy(changed)[-1].abs() == 40
    torch.testing.assert_close(normalizer.mean[:3], training[:, :3].mean(0))
    torch.testing.assert_close(
        normalizer.scale[:3], training[:, :3].std(0, correction=0).clamp_min(.05),
    )
    assert normalizer.calibration_metadata["unique_observations"] == 4
    assert normalizer.calibration_metadata["kind"] == "continuous-v4-fixed-physical-v1"


def test_continuous_calibration_rejects_duplicates_and_incompatible_feature_layout():
    training, manifest = continuous_calibration()
    normalizer = FeatureStandardizer(training.shape[1])
    for insufficient in (training[:2], training[:1].repeat(10, 1)):
        with pytest.raises(ValueError, match="three unique observations"):
            normalizer.fit(insufficient, manifest)
        assert not normalizer.fitted
    changed = dict(manifest, feature_schema="smolvlm-last-token-continuous-proprio-v3")
    with pytest.raises(ValueError, match="v4 feature schema"):
        normalizer.fit(training, changed)
    normalizer.fit(training, manifest)
    with pytest.raises(RuntimeError, match="already fitted"):
        normalizer.fit(training + 1, manifest)


def test_continuous_normalization_roundtrips_full_checkpoint_and_export(tmp_path):
    import numpy as np

    from ssr_opd.config import Config
    from ssr_opd.experiment import load_checkpoint, save_checkpoint
    from ssr_opd.export import InferencePolicy
    from ssr_opd.policy import Student
    from ssr_opd.replay import ReplayBuffer
    from ssr_opd.trainer import DistillationTrainer

    training, manifest = continuous_calibration()
    student = Student(training.shape[1], 7, "samples", hidden=8, components=2,
                      gripper_mode="categorical", feature_normalization="standardize")
    student.fit_input_normalizer(training, encoder_manifest=manifest)
    metadata = student.input_normalizer.calibration_metadata
    config = Config(environment="pear_libero", pear_root="unused", simulator_python="unused",
                    student_encoder="smolvlm", vlm_model="synthetic", vlm_revision="fixture",
                    vlm_spatial_side=2, vlm_state_encoding="continuous", hidden=8, components=2,
                    handoff={"min_validation_episodes": 10})
    checkpoint = tmp_path / "candidate.pt"
    save_checkpoint(checkpoint, student, DistillationTrainer(student, config.learning_rate),
                    ReplayBuffer(4), None,
                    config, 0, 0, np.random.default_rng(7), [], encoder_manifest=manifest)
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["encoder_manifest"] == manifest
    assert saved["input_calibration"] == metadata
    restored = Student(**student.spec)
    load_checkpoint(checkpoint, restored, DistillationTrainer(restored, config.learning_rate),
                    ReplayBuffer(4),
                    config, np.random.default_rng(8))
    assert restored.input_normalizer.calibration_metadata == metadata
    query = training[:2].clone()
    query[:, 3:27] = 0.9
    query[:, -1] = -1
    torch.testing.assert_close(restored(query), student(query), rtol=0, atol=0)
    module = InferencePolicy(restored).eval()
    exported = torch.export.export(module, (query,), dynamic_shapes={
        "features": {0: torch.export.Dim("batch", min=1, max=8)},
    }).module()
    for batch in (query[:1], query, training):
        torch.testing.assert_close(exported(batch), module(batch), rtol=0, atol=0)


def history_calibration():
    frames, _ = continuous_calibration()
    manifest = encoder_preprocessing_manifest("synthetic", "fixture", 3, 2, "continuous",
                                               "one_transition")
    # Three reset observations and one confirmed transition.
    features = torch.cat((frames, frames, torch.zeros(4, 8)), dim=-1)
    features[-1, :len(frames[0])] = frames[0]
    features[-1, -8:] = torch.tensor([.1, -.2, .3, 0, 0, 0, -1, 1])
    return features, frames, manifest


def test_history_calibration_shares_frame_statistics_and_keeps_action_mask_physical():
    features, frames, manifest = history_calibration()
    width = frames.shape[1]
    normalizer = FeatureStandardizer(features.shape[1]).fit(features, manifest)
    torch.testing.assert_close(normalizer.mean[:width], normalizer.mean[width:2 * width],
                               rtol=0, atol=0)
    torch.testing.assert_close(normalizer.scale[:width], normalizer.scale[width:2 * width],
                               rtol=0, atol=0)
    pooled = torch.cat((frames, frames[:1]), dim=0)
    torch.testing.assert_close(normalizer.mean[:3], pooled[:, :3].mean(0))
    torch.testing.assert_close(
        normalizer.scale[:3], pooled[:, :3].std(0, correction=0).clamp_min(.05),
    )
    torch.testing.assert_close(normalizer(features)[:, -8:], features[:, -8:], rtol=0, atol=0)
    changed = features[:1].clone()
    changed[:, 3:27] = changed[:, width + 3:width + 27] = .9
    transformed = normalizer(changed)
    torch.testing.assert_close(transformed[:, 3:27], torch.full((1, 24), .8))
    torch.testing.assert_close(transformed[:, width + 3:width + 27], transformed[:, 3:27])
    metadata = normalizer.calibration_metadata
    assert metadata["kind"] == "continuous-history-v5-fixed-physical-v1"
    assert metadata["calibration_frames"] == 5 and metadata["unique_frames"] == 4
    assert metadata["shared_observation_transform"] is True
    restored = FeatureStandardizer(features.shape[1])
    restored.load_state_dict(normalizer.state_dict())
    torch.testing.assert_close(restored(changed), transformed, rtol=0, atol=0)
    exported = torch.export.export(restored, (features,)).module()
    torch.testing.assert_close(exported(features), restored(features), rtol=0, atol=0)


@pytest.mark.parametrize("corruption", ["mask", "action", "reset_action", "reset_frame"])
def test_history_calibration_rejects_invalid_action_mask_and_reset(corruption):
    features, _, manifest = history_calibration()
    if corruption == "mask":
        features[-1, -1] = .5
    elif corruption == "action":
        features[-1, -8] = 1.1
    elif corruption == "reset_action":
        features[0, -2] = 1
    else:
        features[0, 0] += 1
    normalizer = FeatureStandardizer(features.shape[1])
    with pytest.raises(ValueError, match="history-mask or reset"):
        normalizer.fit(features, manifest)
    assert not normalizer.fitted


def test_history_calibration_cannot_fake_frame_diversity_with_only_different_actions():
    features, frames, manifest = history_calibration()
    width = frames.shape[1]
    features[:, :width] = frames[0]
    features[:, width:2 * width] = frames[1]
    features[:, -1] = 1
    features[:, -8] = torch.arange(4) * .1
    with pytest.raises(ValueError, match="three unique frames"):
        FeatureStandardizer(features.shape[1]).fit(features, manifest)


def test_history_raw_action_scaling_requires_explicit_validated_upstream_manifest():
    features, _, bounded = history_calibration()
    features[-1, -8] = 24.5 / 20
    features[-1, -2] = -10 / 8
    with pytest.raises(ValueError, match="history-mask or reset"):
        FeatureStandardizer(features.shape[1]).fit(features, bounded)
    upstream = encoder_preprocessing_manifest(
        "synthetic", "fixture", 3, 2, "continuous", "one_transition", "upstream",
    )
    transform = FeatureStandardizer(features.shape[1]).fit(features, upstream)
    torch.testing.assert_close(transform(features)[:, -8:], features[:, -8:], rtol=0, atol=0)
    assert transform.calibration_metadata["action_contract"] == "upstream"
    # Changing a single flag cannot relabel a differently declared action contract.
    tampered = dict(bounded, action_contract="upstream")
    with pytest.raises(ValueError, match="schema or v5 history"):
        FeatureStandardizer(features.shape[1]).fit(features, tampered)
