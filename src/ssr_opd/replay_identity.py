"""Resolve recorded replay identity without inferring a trial from arbitrary UIDs."""

from __future__ import annotations

import re

IDENTITY_FIELDS = ("episode_id", "trial_id", "step")
LEGACY_UID = re.compile(r"(0|[1-9][0-9]*):([1-9][0-9]*):([1-9][0-9]*):(0|[1-9][0-9]*)")


def replay_identities(examples, config):
    """Validate explicit fields first; permit only the old numeric collector format.

    This validates identity consistency, not image or label authenticity. Bounded
    diagnostic continuations separately verify these fields against raw archives.
    """
    config = config.to_dict() if hasattr(config, "to_dict") else config
    trials = config.get("train_trials")
    if (
        not isinstance(trials, list) or not trials
        or any(type(trial) is not int or not 0 <= trial < 50 for trial in trials)
        or len(set(trials)) != len(trials)
    ):
        raise ValueError("Replay identity requires unique valid training trial IDs")
    identities, uids, episode_trials, steps = [], set(), {}, set()
    for example in examples:
        uid = example.get("uid")
        if not isinstance(uid, str) or not uid:
            raise ValueError("Replay UID must be a nonempty string")
        present = [field in example for field in IDENTITY_FIELDS]
        if any(present):
            if not all(present):
                raise ValueError("Replay identity metadata must include episode_id, trial_id, step")
            episode, trial, step = (example[field] for field in IDENTITY_FIELDS)
            if (
                not isinstance(episode, str) or not episode or len(episode) > 512
                or type(trial) is not int or trial not in trials
                or type(step) is not int or step < 0 or uid != f"{episode}:{step}"
            ):
                raise ValueError("Replay identity metadata disagrees with UID or training trials")
            source = "explicit_metadata"
        else:
            match = LEGACY_UID.fullmatch(uid)
            if match is None:
                raise ValueError(
                    "Ambiguous replay UID; explicit episode_id/trial_id/step metadata is required"
                )
            seed, iteration, number, step = map(int, match.groups())
            if (
                type(config.get("seed")) is not int or seed != config["seed"]
                or type(example.get("iteration")) is not int
                or iteration != example["iteration"]
            ):
                raise ValueError("Legacy UID does not match recorded collection provenance")
            episode = uid.rsplit(":", 1)[0]
            trial = trials[(number - 1) % len(trials)]
            source = "legacy_collector_uid"
        if uid in uids or (episode, step) in steps:
            raise ValueError("Duplicate replay UID or episode step")
        if episode in episode_trials and episode_trials[episode] != trial:
            raise ValueError("One replay episode cannot belong to different trials")
        uids.add(uid)
        steps.add((episode, step))
        episode_trials[episode] = trial
        identities.append(dict(episode_id=episode, trial_id=trial, step=step, source=source))
    return identities
