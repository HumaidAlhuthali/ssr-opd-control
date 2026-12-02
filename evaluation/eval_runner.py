"""Observation-to-command timing for simulated episodes. See README.md."""

import argparse
import json
import math
import platform
import time
import uuid
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Optional


class InvalidPolicyOutput(ValueError):
    """The model produced an unusable action for this observation."""


@dataclass
class Decision:
    # Policy adapter returns a validated CPU-ready command, including any GPU readback.
    command: object
    executed_by: str
    policies_invoked: tuple = ()
    teacher_label_requested: Optional[bool] = None  # True, False, or unknown
    teacher_query_count: Optional[int] = None


@dataclass
class Transition:
    observation: object
    success: bool
    done: bool
    native_steps: int
    stop_reason: Optional[str] = None


def run_episode(
    reset, decide, step, *, metadata, max_commands, output, clock=time.perf_counter_ns
):
    """Run one simulation synchronously. step must issue the command on entry.

    reset returns the initial observation. step returns a Transition with the
    next observation ready. decide includes preprocessing, routing, waits for
    any required model output, parsing and conversion to the simulator format.
    A purely asynchronous label may be pending when the command is issued.
    """
    if max_commands < 1:
        raise ValueError("max_commands must be positive")
    events = []
    started = clock()
    status = "interrupted"
    phase = "reset"
    try:
        observation = reset()
        ready = clock()
        for index in range(max_commands):
            phase = "decision"
            decision = decide(observation)
            if not decision.executed_by:
                raise ValueError("decision needs an executed_by source")
            command = decision.command
            phase = "simulator_step"
            issued = clock()
            try:
                result = step(command)
            except Exception:
                # Dispatch was attempted. Keep its measured latency even if the simulator failed.
                stopped = clock()
                events.append(
                    dict(
                        command_index=index,
                        executed_by=decision.executed_by,
                        policies_invoked=decision.policies_invoked,
                        teacher_label_requested=decision.teacher_label_requested,
                        observation_ns=ready - started,
                        command_ns=issued - started,
                        latency_ms=(issued - ready) / 1e6,
                        simulator_ms=(stopped - issued) / 1e6,
                        dispatch_failed=True,
                        native_steps=None,
                    )
                )
                raise
            next_ready = clock()
            events.append(
                dict(
                    command_index=index,
                    executed_by=decision.executed_by,
                    policies_invoked=decision.policies_invoked,
                    teacher_label_requested=decision.teacher_label_requested,
                    observation_ns=ready - started,
                    command_ns=issued - started,
                    latency_ms=(issued - ready) / 1e6,
                    simulator_ms=(next_ready - issued) / 1e6,
                    native_steps=result.native_steps,
                )
            )
            if getattr(decision, "teacher_query_count", None) is not None:
                events[-1]["teacher_query_count"] = decision.teacher_query_count
            if result.success or result.done:
                status = (
                    "success"
                    if result.success
                    else (result.stop_reason or "terminated")
                )
                break
            observation, ready = result.observation, next_ready
        else:
            status = "command_limit"
    except Exception as exc:
        status = "invalid_action" if isinstance(exc, InvalidPolicyOutput) else "error"
        failure = dict(phase=phase, message=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        ended = clock()
        record = dict(
            metadata,
            clock_origin_ns=started,
            episode_id=str(uuid.uuid4()),
            status=status,
            elapsed_ms=(ended - started) / 1e6,
            commands=events,
        )
        if status in ("error", "invalid_action"):
            record["error"] = failure
        output.write(json.dumps(record, allow_nan=False) + "\n")
        output.flush()
    return record


def run_native(args, output):
    """Optional native LIBERO runner. Its controller takes seven relative controls."""
    from libero.libero.benchmark import get_benchmark_dict
    from libero.libero.envs import OffScreenRenderEnv

    suite = get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task)
    starts = suite.get_task_init_states(args.task)
    if not 0 <= args.start < len(starts):
        raise ValueError(f"start must be in [0, {len(starts)})")
    env = OffScreenRenderEnv(
        bddl_file_name=suite.get_task_bddl_file_path(args.task),
        camera_heights=128,
        camera_widths=128,
    )
    try:

        def reset():
            env.seed(args.seed)
            env.reset()
            obs = env.set_init_state(starts[args.start])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
            return obs

        def step(command):
            obs, _, done, _ = env.step(command)
            return Transition(obs, bool(env.check_success()), bool(done), 1)

        if args.policy:
            module, factory = args.policy.split(":")
            policy = getattr(import_module(module), factory)(task.language)
        else:

            def policy(_obs):
                return Decision([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], "noop", (), False)

        def decide(obs):
            result = policy(obs)
            # Force a host-side numeric command before ending the timed interval.
            result.command = [float(x) for x in result.command]
            if len(result.command) != 7 or not all(map(math.isfinite, result.command)):
                raise ValueError("native LIBERO needs seven finite controls")
            return result

        return run_episode(
            reset,
            decide,
            step,
            max_commands=args.max_commands,
            output=output,
            metadata=dict(
                backend="native_libero",
                suite=args.suite,
                task=args.task,
                start=args.start,
                seed=args.seed,
                instruction=task.language,
                policy=args.policy or "noop",
                condition=args.condition,
                hardware=args.hardware,
                platform=platform.platform(),
            ),
        )
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Time one native LIBERO simulation episode."
    )
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-commands", type=int, required=True)
    parser.add_argument(
        "--policy", help="module:factory; defaults to a no-op smoke test"
    )
    parser.add_argument("--hardware", help="Compute device used for policy inference")
    parser.add_argument(
        "--condition", required=True, help="Name identifying this experiment"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Append one episode as JSONL"
    )
    args = parser.parse_args()
    if args.max_commands < 1 or min(args.task, args.start) < 0:
        parser.error("nonnegative task/start and a positive command limit are required")
    with args.output.open("a", encoding="utf-8") as output:
        episode = run_native(args, output)
    print(f"{episode['status']}: {len(episode['commands'])} commands")


if __name__ == "__main__":
    main()
