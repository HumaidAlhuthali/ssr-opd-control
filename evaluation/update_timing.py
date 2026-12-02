"""Optional per-update wall-clock spans on the same clock as the evaluation runner."""

from contextlib import contextmanager
from threading import Lock
from time import perf_counter_ns


class UpdateTimer:
    def __init__(self, clock=perf_counter_ns):
        self.clock = clock
        self.lock = Lock()
        self.spans = []
        self.active = 0

    @contextmanager
    def measure(self):
        with self.lock:
            self.active += 1
        start = self.clock()
        completed = False
        try:
            yield
            completed = True
        finally:
            end = self.clock()
            with self.lock:
                self.spans.append((start, end, completed))
                self.active -= 1

    def finish(self, origin):
        with self.lock:
            if self.active:
                raise ValueError(
                    "synchronize outstanding updates before collecting timing spans"
                )
            return [
                dict(
                    start_ns=a - origin,
                    end_ns=b - origin,
                    wall_ms=(b - a) / 1e6,
                    completed=ok,
                )
                for a, b, ok in sorted(self.spans)
            ]
