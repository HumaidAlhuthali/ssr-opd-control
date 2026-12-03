"""One device owns student actions, PEAR request arbitration, and shadow learning."""

import copy
import math
import time
from collections import deque
from dataclasses import asdict

import torch
from simple_handoff import SimpleAdaptiveHandoff, SimpleHandoffConfig

from edge_scheduler.budgets import TokenBucket
from edge_scheduler.config import PromotionConfig, ResourceGateConfig
from edge_scheduler.probes import ProbeSnapshot
from edge_scheduler.profiles import RuntimeProfile
from edge_scheduler.resource_gate import CircuitBreaker, ResourceGate
from edge_scheduler.types import GpuOp, HardwareSnapshot, ProfileKey
from edge_scheduler.versions import PolicyVersionManager
from ssr_opd.pear import encode_action


def qualifies_on_starts(parent, child, expected):
    """Apply the team's two-start validation margin to a complete paired panel."""
    starts = tuple(expected)
    if (
        len(starts) != 20
        or set(starts) != set(range(10, 30))
        or set(parent) != set(starts)
        or set(child) != set(starts)
        or any(type(k) is not int for k in (*starts, *parent, *child))
        or any(type(v) is not bool for v in (*parent.values(), *child.values()))
    ):
        raise ValueError("Incomplete or mismatched native panel")
    return sum(child.values()) >= sum(parent.values()) + 2


class TeacherPending(RuntimeError):
    """No command was issued. Keep the simulated state paused or end the episode."""


class TeacherBudgetExhausted(RuntimeError):
    """Terminal for this episode. End it without advancing physics."""


class DeviceLoop:
    def __init__(
        self,
        head,
        demos,
        corrections,
        *,
        guard_ms=5.0,
        device="cuda",
        experimental=False,
        telemetry=None,
    ):
        self.device = torch.device(device)
        self.experimental = experimental
        self.labels_only = False
        self.probe_every = 4
        self.telemetry = telemetry
        self.current_episode = None
        self.bound_failures = 0
        self.native_evidence = None
        self.awaiting_panel = False
        self.active = copy.deepcopy(head).eval()
        # Keep the spare CPU head allocated. A pointer swap after a complete copy
        # publishes one immutable version, and the old active head becomes spare.
        self.spare = copy.deepcopy(head).eval()
        self.gate = SimpleAdaptiveHandoff(
            self.active,
            demos["features"],
            SimpleHandoffConfig(
                uncertainty_threshold=0.55,
                ood_distance_threshold=1.5,
                audit_every=6,
                max_teacher_calls_per_episode=2,
            ),
        )
        self.correction = self._rows(
            corrections,
            [
                i
                for i, row in enumerate(corrections["rows"])
                if row["origin"] == "student_on_policy" and row["trial_id"] != 5
            ],
        )
        self.probes = {
            "correction-trial5": self._rows(
                corrections,
                [
                    i
                    for i, row in enumerate(corrections["rows"])
                    if row["origin"] == "student_on_policy" and row["trial_id"] == 5
                ],
            ),
            "demo-retention": self._rows(demos, list(range(len(demos["features"])))),
        }
        self.shadow = copy.deepcopy(head).to(device).train()
        self.opt = self.optimizer()
        self.versions = PolicyVersionManager()
        with torch.no_grad():
            self.shadow.eval()
            losses = self.shadow.state_losses(*self.correction)
            self.shadow.train()
            self.priority = torch.argsort(losses, descending=True)
            self.reference = self.probe()
        self.initial = self.reference
        self.scales = {k: max(abs(v), 1.0) for k, v in self.reference.losses.items()}
        self.profile = RuntimeProfile(min_samples=20)
        self.budget = TokenBucket(12000, 300, 50, time.monotonic_ns())
        self.resource = ResourceGate(
            ResourceGateConfig(), guard_ms, self.profile, self.budget, CircuitBreaker()
        )
        self.keys = {
            kind: ProfileKey(kind, "action_head", "forward_kl", 0) for kind in ("train", "probe")
        }
        self.live_labels = deque(maxlen=32)
        self.requests = self.updates = self.cursor = 0
        self.candidate_due = False
        self.last_decision = None

    def optimizer(self):
        return torch.optim.Adam(self.shadow.parameters(), lr=1e-5)

    def _rows(self, data, indices):
        if not indices:
            raise ValueError("Expected separately grouped correction and retention data")
        return tuple(data[k][indices].to(self.device) for k in ("features", "targets", "valid"))

    @torch.no_grad()
    def probe(self):
        self.shadow.eval()
        try:
            return ProbeSnapshot(
                *self.versions.shadow_state(),
                losses={
                    k: float(self.shadow.state_losses(*v).mean()) for k, v in self.probes.items()
                },
            )
        finally:
            self.shadow.train()

    def train(self):
        if self.awaiting_panel:
            raise RuntimeError("Shadow frozen for paired evaluation")
        # Highest-loss examples first; round-robin prevents permanent starvation.
        idx = self.priority[self.cursor % len(self.priority)].view(1)
        self.cursor += 1
        self.opt.zero_grad(set_to_none=True)
        source = "archive"
        batch = tuple(t.index_select(0, idx) for t in self.correction)
        if self.labels_only and not self.live_labels:
            raise ValueError("No teacher label available")
        if self.live_labels and (self.labels_only or self.cursor % 2 == 1):
            reply = self.live_labels.popleft()
            source = "returned_teacher_label"
            features = reply.features.reshape(1, -1).to(self.device)
            targets = reply.actions.unsqueeze(0).to(self.device)
            batch = (
                features,
                targets,
                torch.ones(targets.shape[:2], dtype=torch.bool, device=self.device),
            )
        loss = self.shadow.state_losses(*batch).mean()
        if source == "returned_teacher_label" and not self.experimental:
            # Retain the demonstration behavior while fitting a new correction.
            # The two terms have equal total weight regardless of the number of draws.
            anchors = self.probes["demo-retention"]
            ids = (torch.arange(7, device=self.device) + self.cursor) % len(anchors[0])
            replay = self.shadow.state_losses(*(t[ids] for t in anchors)).mean()
            loss = 0.5 * (loss + replay)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite correction objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.shadow.parameters(), 5.0, error_if_nonfinite=True)
        self.opt.step()
        self.versions.on_train_step()
        self.updates += 1
        self.candidate_due = self.updates % self.probe_every == 0
        return dict(
            source=source,
            sample=int(idx.item()) if source == "archive" else list(reply.frame),
            loss=float(loss.detach()),
        )

    def approve_native_panel(self, parent_version, shadow_state, parent, child, expected):
        """Supply a paired, completed simulator panel outside the timed owner loop."""
        if (
            parent_version != self.versions.active_version
            or shadow_state != self.versions.shadow_state()
        ):
            raise ValueError("Stale native panel version")
        passed = qualifies_on_starts(parent, child, expected)
        self.awaiting_panel = False
        self.native_evidence = (parent_version, shadow_state, passed)

    def qualify(self):
        after = self.probe()
        check = self.versions.check_promotion(
            after,
            self.reference,
            self.scales,
            {k: 1 / len(self.scales) for k in self.scales},
            PromotionConfig(
                min_promotion_gain=0.0001, max_allowed_old_task_normalized_loss_regression=0.01
            ),
            time.monotonic_ns(),
        )
        if check.verdict == "promote" and not self.experimental:
            for name, value in self.initial.losses.items():
                if (after.losses[name] - value) / self.scales[name] > 0.01:
                    check.verdict, check.reason = "reject", "cumulative_loss_regression"
                    break
        if check.verdict == "promote" and not self.experimental:
            evidence = self.native_evidence
            current = (self.versions.active_version, self.versions.shadow_state())
            if evidence is None or evidence[:2] != current:
                check.verdict = "defer"
                check.reason = "requires_native_panel"
            elif not evidence[2]:
                check.verdict = "reject"
                check.reason = "insufficient_native_gain"
        if check.verdict == "promote":
            # Prepare fully before publishing the new CPU action-head reference.
            self.spare.load_state_dict(self.shadow.state_dict())
            self.versions.promote()
            self.active, self.spare = self.spare, self.active
            self.gate.head = self.active
            self.reference = after
        if check.verdict == "reject":
            self.shadow.load_state_dict(self.active.state_dict())
            self.opt = self.optimizer()
            self.versions.rollback(time.monotonic_ns(), 0)
        self.awaiting_panel = check.reason == "requires_native_panel"
        self.candidate_due = self.awaiting_panel
        # The upstream gate uses NaN diagnostics for a non-finite probe.
        # Keep rejection evidence serializable in strict JSON traces.
        return {
            k: None if isinstance(v, float) and not math.isfinite(v) else v
            for k, v in asdict(check).items()
        }

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def recover_training(self):
        """Offline recovery only after the active weights and restored shadow agree."""
        breaker = self.resource.breaker
        if breaker.latched_reason != "failed_update":
            raise RuntimeError("No update fault to clear")
        if not all(torch.isfinite(t).all() for t in self.correction):
            raise RuntimeError("Invalid archived corrections")
        for item in self.live_labels:
            if not torch.isfinite(item.features).all() or not torch.isfinite(item.actions).all():
                raise RuntimeError("Invalid queued label")
        active = self.active.state_dict()
        for key, value in self.shadow.state_dict().items():
            if not torch.isfinite(value).all() or not torch.equal(value.cpu(), active[key].cpu()):
                raise RuntimeError("Shadow failed restoration")
        if not all(math.isfinite(value) for value in self.probe().losses.values()):
            raise RuntimeError("Recovery probe failed")
        self.sync()
        self.awaiting_panel = self.candidate_due = False
        self.native_evidence = None
        self.bound_failures = 0
        breaker.reset()

    def snapshot(self, release_ns):
        free = used = temp = power = None
        valid = False
        if self.telemetry is not None:
            reading = self.telemetry.read(time.monotonic_ns())
            free, used = reading.memory_available_bytes, reading.memory_used_bytes
            temp, power = reading.temperature_c, reading.power_mw
            valid = reading.valid and free is not None and free >= 0
        elif self.device.type == "cuda":
            try:
                free, total = torch.cuda.mem_get_info(self.device)
                used = total - free
                valid = 0 <= free <= total and total > 0
            except RuntimeError:
                pass
        now = time.monotonic_ns()
        return HardwareSnapshot(
            now, release_ns, False, int(now >= release_ns), free, used, temp, power, valid
        )

    def maintenance(self, release_ns, *, enforce=True, max_ops=4):
        events = []
        for _ in range(max_ops):
            if self.awaiting_panel:
                break
            kind = "probe" if self.candidate_due else "train"
            key = self.keys[kind]
            snap = self.snapshot(release_ns)
            now = snap.monotonic_ns
            op = GpuOp(kind, key, predicted_memory_bytes=64 * 1024**2)
            decision = self.resource.admit_atomic_step(op, snap)
            event = dict(kind=kind, gate=asdict(decision), executed=False)
            events.append(event)
            if enforce and not decision.admitted:
                break
            reservation = (
                self.budget.reserve(decision.reserved_runtime_ms, now) if enforce else None
            )
            if enforce and reservation is None:
                raise RuntimeError("Unexpected budget reservation failure")
            start = time.monotonic_ns()
            try:
                result = self.qualify() if kind == "probe" else self.train()
                self.sync()
            except (FloatingPointError, RuntimeError, ValueError) as exc:
                self.resource.breaker.trip("failed_update", time.monotonic_ns(), None)
                self.shadow.load_state_dict(self.active.state_dict())
                self.opt = self.optimizer()
                self.versions.rollback(time.monotonic_ns(), 0)
                self.candidate_due = False
                event["error"] = str(exc)
                break
            finally:
                end = time.monotonic_ns()
                cost = (end - start) / 1e6
                if reservation is not None:
                    self.budget.reconcile(reservation, cost, end)
                self.profile.record(key, cost)
            if enforce and cost > decision.reserved_runtime_ms:
                self.bound_failures += 1
                if self.bound_failures >= self.resource.cfg.bound_violation_limit:
                    self.resource.breaker.trip(
                        "runtime_overrun",
                        end,
                        int(self.resource.cfg.bound_violation_cooldown_s * 1e9),
                    )
                    self.bound_failures = 0
            event.update(executed=True, cost_ms=cost, result=result)
        return events

    def action(self, observation, features, mailbox=None):
        """Return the command now; labels from older frames can only train the shadow."""
        ctx = observation.context
        frame = (ctx["robot_episode_id"], ctx["robot_observation_id"])
        if frame[1] == 0 and frame[0] != self.current_episode:
            self.current_episode = frame[0]
            self.gate.reset_episode()
            self.requests = 0
        desired, reason, proposed, unc, ood, ms = self.gate.choose_actor(
            features, ctx, respect_query_budget=self.experimental
        )
        if not math.isfinite(unc) or not math.isfinite(ood):
            raise TeacherPending("Invalid confidence, paused before command issue")
        try:
            command = encode_action(proposed.detach().cpu().numpy(), clip=False)
        except ValueError as exc:
            self.resource.breaker.trip("invalid_command", time.monotonic_ns(), None)
            raise TeacherPending("Invalid proposal, paused before command issue") from exc
        reply = mailbox.poll() if mailbox is not None else None
        stale = reply is not None and reply.frame != frame
        if stale:
            self.live_labels.append(reply)
        requested = False
        if (
            desired == "teacher"
            and (reply is None or stale)
            and self.requests < self.gate.config.max_teacher_calls_per_episode
            and mailbox is not None
        ):
            requested = mailbox.submit(frame, observation, features)
            self.requests += int(requested)
            if requested:
                immediate = mailbox.poll()
                if immediate is not None:
                    reply = immediate
                    if reply.frame != frame:
                        stale = True
                        self.live_labels.append(reply)
        owner = "student"
        if (
            reply is not None
            and reply.frame == frame
            and not torch.equal(reply.features, features.detach().cpu())
        ):
            stale = True
            reply = None
        if reply is not None and reply.frame == frame:
            self.live_labels.append(reply)
        if desired == "teacher" and reply is not None and reply.frame == frame:
            command = reply.commands[0]
            owner = "teacher"
        fallback = desired == "teacher" and owner != "teacher"
        if fallback and not self.experimental:
            pending = getattr(mailbox, "pending", None)
            if self.requests >= self.gate.config.max_teacher_calls_per_episode and (
                pending is None or pending[0] != frame
            ):
                raise TeacherBudgetExhausted(f"budget_exhausted at {frame}: {reason}")
            raise TeacherPending(f"Awaiting a teacher at {frame}: {reason}")
        self.gate.record_step(
            native_steps_before=ctx["native_steps"],
            owner=owner,
            reason=reason,
            uncertainty=unc,
            ood_ratio=ood,
            student_ms=ms,
            teacher_ms=0,
            executed_gripper_sign=command["gripper"]["width"],
        )
        return command, dict(
            desired=desired,
            student_fallback=fallback,
            reason=reason,
            executed=owner,
            request=list(frame) if requested else None,
            teacher_connected=mailbox is not None,
            stale_reply=stale,
            teacher_request_count=self.requests,
            version=self.versions.active_version,
        )
