"""Control-only teacher dispatch, separate from distributional replay labels."""

from __future__ import annotations


def teacher_action(teacher, observation, rng):
    """Use the teacher's single-action API; retain legacy toy/test teacher support.

    Real PEAR control always calls act(). This fallback preserves teachers that
    expose a local categorical/sample target only. Training collection requiring
    a complete distribution must continue to call label() directly.
    """
    method = getattr(teacher, "act", None)
    if method is not None:
        return method(observation)
    return teacher.label(observation).action(rng)
