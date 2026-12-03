"""Bounded reuse of frozen per-observation features in one-transition inference."""

from collections import OrderedDict

from .transition_history import EPISODE_KEY, OBSERVATION_KEY
from .vlm import ARM


class FrozenFrameCache:
    """Scope the cache to a single immutable encoder. Only store exact validated inputs."""

    def __init__(self, encode_current):
        self.encode_current = encode_current
        self.entries = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __call__(self, context):
        state = context["state"]
        # Continuous-state encoding excludes the numerical state from the token prompt.
        # Include every input consumed by that encoding and the native frame identity.
        key = (
            context[EPISODE_KEY],
            context[OBSERVATION_KEY],
            context["instruction"],
            *context["images"],
            *(state["arm"][name] for name in ARM),
            state["gripper"]["width"],
            context["gripper_command"],
        )
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key]
        value = self.encode_current(context)
        self.misses += 1
        self.entries[key] = value
        if len(self.entries) > 3:
            self.entries.popitem(last=False)
        return value
