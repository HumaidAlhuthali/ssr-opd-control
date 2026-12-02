"""Evaluate a served PEAR-format VLM from LIBERO observations using Chat Completions."""

import base64
import io
import json
import time
import urllib.request
from pathlib import Path

from eval_runner import Decision, InvalidPolicyOutput
from PIL import Image


class ServedPolicy:
    def __init__(
        self,
        instruction,
        *,
        endpoint,
        model,
        actor,
        pear_source,
        decoding=None,
        timeout_s=180,
    ):
        from pear.agent_loop.protocol import JsonBlockProtocol
        from pear.envs.libero.controller import MotionController

        if actor not in ("teacher", "student"):
            raise ValueError("actor must be teacher or student")
        self.protocol = JsonBlockProtocol
        self.schema = MotionController.SCHEMA
        src = Path(pear_source) / "pear" / "envs"
        self.prompt = self.protocol.system_prompt(
            (src / "system_prompt.md").read_text().strip(),
            (src / "libero" / "environment_prompt.md").read_text().strip(),
            instruction,
        )
        self.endpoint, self.model, self.actor, self.timeout = (
            endpoint,
            model,
            actor,
            timeout_s,
        )
        self.decoding = dict(decoding or {})
        if {"model", "messages", "stream"} & self.decoding.keys():
            raise ValueError(
                "decoding cannot replace the model, messages or stream mode"
            )
        self.queries = 0
        self.begin_episode()

    def begin_episode(self, **kwargs):
        self.history = [dict(role="system", content=self.prompt)]
        self.response_ms = []

    def __call__(self, obs):
        text = self.protocol.turn_text(
            obs["state"],
            "The current camera frames follow. "
            "End your response with one json block containing the next action.",
        )
        content = [dict(type="text", text=text)]
        for camera in ("agentview", "wrist"):
            buf = io.BytesIO()
            Image.fromarray(obs[camera]).save(buf, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(
                "ascii"
            )
            content.extend(
                [
                    dict(type="text", text=f"[{camera}]"),
                    dict(type="image_url", image_url=dict(url=url)),
                ]
            )
        self.history.append(dict(role="user", content=content))
        body = dict(
            model=self.model, messages=self.history, stream=False, **self.decoding
        )
        req = urllib.request.Request(
            self.endpoint,
            json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        if self.actor == "teacher":
            self.queries += 1
        start = time.perf_counter_ns()
        with urllib.request.urlopen(req, timeout=self.timeout) as res:
            message = json.load(res)["choices"][0]["message"]
        self.response_ms.append((time.perf_counter_ns() - start) / 1e6)
        answer = message.get("content")
        if not isinstance(answer, str):
            raise InvalidPolicyOutput("model returned no answer text")
        blocks = self.protocol.JSON_BLOCK_PATTERN.findall(
            answer.rpartition("</think>")[2]
        )
        if not blocks:
            raise InvalidPolicyOutput("model response has no fenced JSON action")
        try:
            command = json.loads(blocks[-1])
            self.protocol.check_action(command, self.schema)
        except ValueError as exc:
            raise InvalidPolicyOutput(str(exc)) from exc
        self.history.append(dict(role="assistant", content=answer))
        return Decision(command, self.actor, (self.actor,), False)

    def accounting(self):
        return dict(teacher_queries=self.queries, training_gpu_seconds=0)

    def episode_profile(self):
        return {
            "teacher_response_ms"
            if self.actor == "teacher"
            else "student_action_ms": list(self.response_ms)
        }


def make(instruction, **args):
    return ServedPolicy(instruction, **args)
