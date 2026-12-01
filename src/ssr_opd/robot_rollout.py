"""Record an actual trained robotics checkpoint with native simulator camera video."""

import json
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .execution_history import execute_action
from .export import external_encoder_metadata
from .handoff import HandoffController
from .handoff_runtime import resolve_robot_handoff
from .pear import PearLibero, PearTeacher, encode_action
from .policy import Student
from .teacher_actions import teacher_action
from .teacher_protocol import (
    configured_manifest,
    context_kwargs,
    sampling_kwargs,
    verify_protocol,
)
from .trainer import SupportMonitor


def record_robot_rollout(
    checkpoint, output, trial=40, actor="student", device=None, teacher_url=None
):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = Config(**state["config"])
    if config.environment != "pear_libero":
        raise ValueError("A robotics rollout requires a PEAR/LIBERO checkpoint, not a grid model")
    if config.teacher_context_mode == "one_transition":
        verify_protocol(state.get("teacher_context_manifest"),
                        configured_manifest(config, require_explicit=True))
    if actor not in ("student", "teacher", "handoff"):
        raise ValueError("Unknown control mode")
    if device:
        config.device = device
    if teacher_url:
        config.teacher_url = teacher_url
    student = controller = support = expected_encoder = None
    if actor != "teacher":
        expected_encoder = external_encoder_metadata(state)
        student = Student(**state["model_spec"]).to(config.device)
        student.load_state_dict(state["model"])
        student.eval()
        if expected_encoder is not None and (
            expected_encoder["state_encoding"] == "continuous"
            and student.feature_normalization == "standardize"
        ):
            from .robotics_preflight import validate_checkpoint_calibration

            validate_checkpoint_calibration(state, config, expected_encoder)
    if actor == "handoff":
        if not isinstance(state.get("handoff"), dict):
            raise ValueError("Handoff recording requires a saved handoff controller")
        controller = HandoffController.from_state_dict(state["handoff"])
        version = state.get("iteration")
        if type(version) is not int or version < 0:
            raise ValueError("Handoff checkpoint requires its policy iteration")
        if controller.last_version >= 0 and controller.last_version != version:
            raise ValueError("Handoff qualification belongs to another policy iteration")
        active = controller.state_dict()["active_episode"]
        if active is not None:
            # A checkpoint cannot restore the physical state of an in-flight
            # episode. Close that episode before binding a fresh simulator reset.
            controller.observe_episode(
                False, completed=False, episode_id=active,
                policy_version=controller.last_version,
            )
        if controller.last_version < 0:
            # An unqualified startup checkpoint has no active policy yet.
            # Installation binds its version but grants no student authority.
            controller.activate_policy(version)
        replay = state.get("replay")
        if not isinstance(replay, list) or not replay:
            raise ValueError("Handoff recording requires replay features for support checks")
        features = np.stack([e["features"].numpy() for e in replay])
        if (features.ndim != 2 or features.shape[1] != student.spec["feature_dim"]
                or not np.isfinite(features).all()):
            raise ValueError("Handoff replay features disagree with the saved policy")
        support = SupportMonitor()
        support.low, support.high = features.min(0), features.max(0)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty output directory for robot recordings")
    output.mkdir(parents=True, exist_ok=True)
    teacher = None
    env = None
    try:
        if actor != "student":
            teacher = PearTeacher(
                config.teacher_url,
                config.teacher_model,
                config.pear_root,
                samples=config.teacher_samples,
                temperature=config.teacher_temperature,
                timeout=config.teacher_timeout_seconds,
                max_tokens=config.teacher_max_tokens,
                history_turns=config.teacher_history_turns,
                reasoning_effort=config.teacher_reasoning_effort,
                control_contract=config.teacher_control_contract,
                **sampling_kwargs(config),
                **context_kwargs(config),
            )
            teacher.healthcheck()
        env = PearLibero(
            config.pear_root,
            config.simulator_python,
            config.suite,
            config.task_id,
            config.image_side,
            record_dir=str(output),
            teacher_context_mode=config.teacher_context_mode,
            **({"action_contract": config.robot_action_contract}
               if config.robot_action_contract != "bounded" else {}),
        )
        if actor != "teacher" and config.student_encoder == "smolvlm":
            from .vlm import FrozenVLMEncoder, VLMObservationEnvironment

            encoder = FrozenVLMEncoder(
                config.vlm_model, config.vlm_revision, config.device, config.vlm_cache_dir,
                spatial_side=config.vlm_spatial_side,
                state_encoding=config.vlm_state_encoding,
                **({"history_mode": config.vlm_history_mode}
                   if config.vlm_history_mode != "none" else {}),
                **({"action_contract": config.robot_action_contract}
                   if config.robot_action_contract != "bounded" else {}),
            )
            for field, expected in expected_encoder.items():
                if encoder.manifest.get(field) != expected:
                    raise ValueError(f"Live encoder disagrees with the checkpoint: {field}")
            env = VLMObservationEnvironment(env, encoder)
        if student is not None and env.feature_dim != student.spec["feature_dim"]:
            raise ValueError("Live observation dimensions disagree with the saved policy")
        rng = np.random.default_rng(config.seed)
        obs = env.reset(trial)
        episode_id = "recording:" + uuid.uuid4().hex
        instruction = obs.context["instruction"]
        records = []
        success = done = aborted = False
        queries = holds = 0
        for step in range(config.max_steps):
            start = time.perf_counter()
            chosen, reason = actor, actor
            action, uncertainty = None, None
            step_holds = 0
            teacher_latency_seconds = None
            if actor != "teacher":
                action, uncertainty = student.act(obs.features, deterministic=True)
                if actor == "handoff":
                    decision, requested, step_holds = resolve_robot_handoff(
                        controller, teacher, obs, action, uncertainty,
                        support.unfamiliar(obs.features), rng,
                        episode_id=episode_id, observation_id=step,
                        policy_version=controller.last_version,
                    )
                    queries += requested
                    holds += step_holds
                    action, chosen, reason = decision.action, decision.owner, decision.reason
                    teacher_latency_seconds = decision.teacher_latency_seconds
            if chosen == "teacher" and actor != "handoff":
                queries += 1
                action = teacher_action(teacher, obs, rng)
            latency = (time.perf_counter() - start) * 1000 + obs.context.get(
                "student_encoding_ms", 0
            )
            if chosen == "hold":
                # A failed or expired request leaves physics paused. A zero
                # macro-action would still move the native controller, so abort.
                next_obs, aborted = obs, True
            else:
                next_obs, done, success = execute_action(env, action, chosen)
            records.append(
                dict(
                    step=step,
                    actor=chosen,
                    reason=reason,
                    uncertainty=uncertainty,
                    executed=chosen != "hold",
                    hold_decisions=step_holds,
                    teacher_latency_seconds=teacher_latency_seconds,
                    proposed_action_normalized=(
                        None if action is None else np.asarray(action).tolist()
                    ),
                    executed_command=None if chosen == "hold" else encode_action(action),
                    state_before=obs.context["state"],
                    state_after=next_obs.context["state"],
                    latency_ms=latency,
                    success=success,
                )
            )
            obs = next_obs
            if done or aborted:
                break
        truncated = not done and not aborted
        completed = bool(done and not aborted)
        if controller is not None:
            controller.observe_episode(
                success, completed=completed, episode_id=episode_id,
                policy_version=controller.last_version,
            )
        summary = dict(
            kind="robotics_checkpoint_rollout",
            checkpoint=str(Path(checkpoint).resolve()),
            training_labels=state["total_labels"],
            actor=actor,
            instruction=instruction,
            suite=config.suite,
            task_id=config.task_id,
            trial_id=trial,
            success=success,
            completed=completed,
            aborted=aborted,
            truncated=truncated,
            termination_reason=("handoff_hold" if aborted else "success" if success
                                else "environment_done" if done else "macro_step_limit"),
            native_steps=obs.context.get("native_steps"),
            native_step_limit=obs.context.get("native_step_limit"),
            teacher_queries=queries,
            hold_decisions=holds,
            handoff=None if controller is None else controller.state_dict(),
            steps=records,
            student_encoder=config.student_encoder,
            teacher_manifest=getattr(teacher, "manifest", None),
            teacher_context_manifest=getattr(teacher, "request_manifest", None),
            video=str((output / f"trial-{trial}.mp4").resolve()),
        )
        (output / "rollout.json").write_text(json.dumps(summary, indent=2))
        return summary
    finally:
        if env is not None:
            env.close()
        if teacher is not None:
            teacher.close()
