import pytest

from ssr_opd.replay_identity import replay_identities


def explicit(episode="a" * 32 + "-episode-1", trial=7, step=0):
    return dict(uid=f"{episode}:{step}", episode_id=episode, trial_id=trial, step=step)


def test_explicit_recorded_trial_is_used_without_uuid_or_episode_number_inference():
    row = explicit(episode="a" * 32 + "-episode-29", trial=7, step=3)
    result = replay_identities([row], dict(train_trials=[3, 7], seed=7))
    assert result == [dict(episode_id=row["episode_id"], trial_id=7, step=3,
                           source="explicit_metadata")]


def test_only_known_legacy_production_collection_format_recovers_trial_cycle():
    row = dict(uid="7:2:4:3", iteration=2)
    result = replay_identities([row], dict(train_trials=[3, 7], seed=7))
    assert result == [dict(episode_id="7:2:4", trial_id=7, step=3,
                           source="legacy_collector_uid")]


@pytest.mark.parametrize("uid", [
    "diagnostic-episode-1:0", "a" * 32 + "-episode-1:0", "7:1:0:0", "07:1:1:0",
    "7:1:1", "7:1:1:-1", "7:2:1:0", "8:1:1:0",
])
def test_ambiguous_or_inconsistent_legacy_uid_never_guesses_trial(uid):
    with pytest.raises(ValueError):
        replay_identities([dict(uid=uid, iteration=1)], dict(train_trials=[3, 7], seed=7))


@pytest.mark.parametrize("field,value", [
    ("trial_id", True), ("trial_id", 2), ("step", True), ("step", -1),
    ("step", 1), ("episode_id", ""), ("episode_id", "different"),
])
def test_invalid_explicit_metadata_fails_instead_of_falling_back(field, value):
    row = explicit()
    row[field] = value
    with pytest.raises(ValueError, match="identity metadata"):
        replay_identities([row], dict(train_trials=[3, 7], seed=7))


def test_partial_metadata_rejects_even_a_valid_legacy_uid():
    row = dict(uid="7:1:1:0", iteration=1, trial_id=3)
    with pytest.raises(ValueError, match="must include"):
        replay_identities([row], dict(train_trials=[3, 7], seed=7))


def test_episode_cannot_cross_trials_and_duplicate_steps_are_rejected():
    first, second = explicit(), explicit(trial=3, step=1)
    with pytest.raises(ValueError, match="different trials"):
        replay_identities([first, second], dict(train_trials=[3, 7], seed=7))
    with pytest.raises(ValueError, match="Duplicate"):
        replay_identities([first, first], dict(train_trials=[3, 7], seed=7))
