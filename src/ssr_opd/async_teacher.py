from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy

from .replay import Example
from .types import Observation, Teacher


class AsyncLabeler:
    """Bounded remote-label queue. Responses retain the original state's identity.

    This is transport backpressure, not GPU scheduling. Labels are never used as
    actions at a later observation. Takeovers use a separate current-state query.
    """

    def __init__(self, teacher: Teacher, workers: int = 2, max_pending: int = 32):
        if workers < 1 or max_pending < 1:
            raise ValueError("workers and max_pending must be positive")
        self.teacher = teacher
        self.max_pending = max_pending
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.pending: list[tuple[Future, tuple]] = []

    def submit(
        self, uid: str, observation: Observation, policy_version: int, behavior: str, iteration: int
    ) -> list[Example]:
        ready = []
        if len(self.pending) >= self.max_pending:
            ready.append(self._resolve(self.pending.pop(0)))
        snapshot = deepcopy(observation)
        future = self.executor.submit(self.teacher.label, snapshot)
        self.pending.append(
            (future, (uid, snapshot.features.copy(), policy_version, behavior, iteration))
        )
        return ready

    @staticmethod
    def _resolve(item) -> Example:
        future, (uid, features, version, behavior, iteration) = item
        return Example(uid, features, future.result(), version, behavior, iteration)

    def drain(self) -> list[Example]:
        result = []
        while self.pending:
            result.append(self._resolve(self.pending.pop(0)))
        return result

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
