"""Nonblocking action arbitration with a bounded, frame-bound learning mailbox."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx
import numpy as np
import torch

from ssr_opd.pear import decode_action


@dataclass
class Reply:
    frame: tuple
    features: torch.Tensor
    commands: list
    actions: torch.Tensor


class TeacherMailbox:
    """The callable returns one or two PEAR macro dictionaries for a frozen request.

    Only one background teacher request can be outstanding. The control thread polls
    without waiting. Late valid labels remain attached to the original observation.
    """

    def __init__(self, query):
        self.query = query
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="teacher")
        self.pending = None
        self.dropped = 0
        self.errors = 0

    def submit(self, frame, observation, features):
        if self.pending is not None:
            self.dropped += 1
            return False
        self.pending = (
            frame,
            features.detach().cpu().clone(),
            self.executor.submit(self.query, copy.deepcopy(observation)),
        )
        return True

    def poll(self):
        if self.pending is None or not self.pending[2].done():
            return None
        frame, features, future = self.pending
        self.pending = None
        try:
            if future.cancelled() or future.exception() is not None:
                self.errors += 1
                return None
            commands = future.result()
            if not isinstance(commands, list) or not 1 <= len(commands) <= 2:
                raise ValueError("Expected one or two teacher macros")
            actions = [
                decode_action("```json\n" + json.dumps(c, allow_nan=False) + "\n```")
                for c in commands
            ]
            if not np.isfinite(actions).all():
                raise ValueError("Nonfinite teacher label")
        except (
            RuntimeError,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            OSError,
            httpx.HTTPError,
        ):
            self.errors += 1
            return None
        return Reply(frame, features, commands, torch.from_numpy(np.stack(actions)))

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
