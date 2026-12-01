"""Run a small real-teacher OPD integration check once the GPU endpoint is ready.

This checks execution, not learned task success. No scripted teacher is used.
"""

import argparse
import json
import time
from pathlib import Path

import httpx

from ssr_opd.config import Config
from ssr_opd.experiment import report_progress, run
from ssr_opd.pear import PearLibero, PearTeacher
from ssr_opd.robot_rollout import record_robot_rollout
from ssr_opd.robotics_preflight import validate_preflight
from ssr_opd.teacher_protocol import context_kwargs, sampling_kwargs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preflight", required=True)
    args = parser.parse_args()
    config = Config.load(args.config)
    if config.environment != "pear_libero" or config.mode != "opd":
        raise ValueError("This check requires real LIBERO and pure OPD")
    validate_preflight(config, args.preflight)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh integration-check directory")
    output.mkdir(parents=True, exist_ok=True)
    try:
        execute(config, output, args.preflight)
    except BaseException as exc:
        try:
            current = json.loads((output / "progress.json").read_text())
            if current.get("stage") != "failed":
                report_progress(
                    output,
                    "failed",
                    training_updates=current.get("training_updates", 0),
                    labels=current.get("labels", 0),
                    iteration=current.get("iteration", 0),
                    failed_stage=current.get("stage", "initializing"),
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
        except Exception:
            pass
        raise


def execute(config, output, preflight_report):
    report_progress(output, "waiting_for_teacher")
    print("Waiting for the configured GPU teacher endpoint", flush=True)
    deadline = time.monotonic() + 8 * 3600
    while True:
        try:
            response = httpx.get(config.teacher_url.rstrip("/") + "/models", timeout=5)
            response.raise_for_status()
        except httpx.HTTPError:
            if time.monotonic() >= deadline:
                raise TimeoutError("Teacher endpoint did not become ready within eight hours")
            time.sleep(15)
            continue
        available = [model["id"] for model in response.json()["data"]]
        if config.teacher_model not in available:
            raise ValueError(f"Unexpected teacher models: {available}")
        break
    report_progress(output, "teacher_probe")
    print("Teacher endpoint is ready; checking actual robot-camera supervision", flush=True)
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
    env = None
    try:
        teacher.healthcheck()

        def record_response(response):
            response.read()
            (output / "teacher-probe-response.json").write_text(response.text)

        teacher.client.event_hooks["response"].append(record_response)
        env = PearLibero(
            config.pear_root, config.simulator_python, config.suite, config.task_id,
            teacher_context_mode=config.teacher_context_mode,
        )
        target = teacher.label(env.reset(config.train_trials[0]))
        (output / "teacher-probe-target.json").write_text(
            json.dumps({"kind": target.kind, "samples": target.values.tolist()}, indent=2)
        )
    finally:
        teacher.close()
        if env is not None:
            env.close()
    report_progress(output, "teacher_probe_complete")
    print(
        "Real PEAR samples decoded; running teacher and untrained-student baselines "
        "before student-controlled OPD collection",
        flush=True,
    )
    result = run(config, output, preflight_report=preflight_report)
    print(json.dumps({"integration_check": True, "results": result}), flush=True)
    report_progress(
        output,
        "recording_checkpoint",
        training_updates=result["updates"],
        labels=result["labels"],
        iteration=config.iterations,
    )
    record_robot_rollout(
        output / "checkpoint.pt",
        output / "student-video",
        trial=config.test_trials[0],
        actor="student",
    )
    report_progress(
        output,
        "complete",
        training_updates=result["updates"],
        labels=result["labels"],
        iteration=config.iterations,
        integration_check=True,
        checkpoint_recording=True,
    )
    print("OPD integration check and checkpoint recording completed", flush=True)


if __name__ == "__main__":
    main()
