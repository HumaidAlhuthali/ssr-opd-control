"""Versioned handoff around DeviceLoop. None means keep the simulator paused."""

import math
import time
from dataclasses import replace

import torch

from ssr_opd.handoff import ActionCandidate, ControlInput, HandoffController, TeacherResponse
from ssr_opd.pear import encode_action


class ScheduledHandoff:
    """One owner, one pending request, separate checkpoint and autonomy gates.

    Provide the team's HandoffConfig and a measured teacher success rate.
    Retry a hold only while a request is pending. Exhaustion ends the episode. Report every outcome
    via controller.observe_episode. Never advance physics on a hold.
    """

    def __init__(self, loop, config, teacher_success):
        self.loop = loop
        self.controller = HandoffController(config, teacher_success)
        self.controller.activate_policy(loop.versions.active_version)
        self.pending = None
        self.episode = None
        self.requests = 0

    def decide(self, observation, features, mailbox=None):
        ctx = observation.context
        frame = (ctx["robot_episode_id"], ctx["robot_observation_id"])
        version = self.loop.versions.active_version
        if frame[0] != self.episode:
            self.loop.gate.reset_episode()
            self.episode = frame[0]
            self.requests = 0
        _, why, x, unc, distance, service = self.loop.gate.choose_actor(
            features, ctx, respect_query_budget=False
        )
        now = time.monotonic()
        student = None
        try:
            command = encode_action(x.detach().cpu().numpy(), clip=False)
            student = ActionCandidate(
                "student", *frame, version, now, tuple(x.tolist()), accepted=True
            )
        except ValueError:
            pass
        unsafe = (
            why in ("empty_grasp_detected", "continuing_empty_grasp_recovery")
            or not math.isfinite(distance)
            or distance > self.loop.gate.config.ood_distance_threshold
        )
        pending = self.pending
        same = pending is not None and (
            pending.episode_id,
            pending.observation_id,
            pending.policy_version,
        ) == (*frame, version)
        available = mailbox is not None and (
            same or self.requests < self.loop.gate.config.max_teacher_calls_per_episode
        )
        signal = ControlInput(*frame, version, now, unc, unsafe, available, True, student)
        response = None
        reply = mailbox.poll() if mailbox is not None else None
        if reply is not None:
            exact = reply.frame == frame and torch.equal(reply.features, features.cpu())
            if exact or reply.frame != frame:
                self.loop.live_labels.append(reply)
            if same and exact:
                selected = ActionCandidate(
                    "teacher", *frame, version, now, tuple(reply.actions[0].tolist()), accepted=True
                )
                response = TeacherResponse(pending.request_id, selected)
            self.pending = None
        verdict = self.controller.decide(signal, response)
        request = verdict.teacher_request
        if request:
            if mailbox.submit(frame, observation, features):
                self.requests += 1
                self.pending = request
            else:
                verdict = self.controller.decide(
                    replace(signal, now=time.monotonic()),
                    TeacherResponse(request.request_id, error="request_refused"),
                )
        if verdict.owner == "hold":
            if verdict.reason == "teacher_unavailable" and (
                self.requests >= self.loop.gate.config.max_teacher_calls_per_episode
            ):
                verdict = replace(verdict, reason="budget_exhausted")
            return None, verdict
        if verdict.owner == "teacher":
            command = reply.commands[0]
        self.loop.gate.record_step(
            native_steps_before=ctx["native_steps"],
            owner=verdict.owner,
            reason=verdict.reason,
            uncertainty=unc,
            ood_ratio=distance,
            student_ms=service,
            teacher_ms=(verdict.teacher_latency_seconds or 0) * 1000,
            executed_gripper_sign=command["gripper"]["width"],
        )
        return command, verdict
