"""Frozen unassisted VAL10--29 evaluation of one actual PEAR vision checkpoint.

Exactly twenty predeclared held-out starts, one immutable checkpoint, no teacher,
no optimizer, no final-test starts. Failed native episodes remain in the batch.
Aborted, truncated or incomplete batches cannot admit controller trials. This
does not fit calibration, promote a model, or authorize a long training run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "_validation_handoff_helpers", ROOT / "scripts/bootstrap_pear_handoff.py",
)
handoff = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(handoff)
opd, bootstrap = handoff.opd, handoff.bootstrap
TRIALS = list(range(10, 30))
KIND = handoff.VALIDATION_KIND


def source_hashes():
    return {**handoff.source_hashes(), "scripts/bootstrap_pear_validation.py":
            bootstrap.sha256(__file__)}


class Deadline:
    def __init__(self, seconds):
        if type(seconds) is not int or not 60 <= seconds <= 7200:
            raise ValueError("Frozen validation wall budget must be 60--7200 seconds")
        self.ends = time.monotonic() + seconds - 15

    def remaining(self):
        value = self.ends - time.monotonic()
        if value <= 0:
            raise TimeoutError("Frozen validation work deadline reached")
        return value


class DeadlineEnvironment:
    """Check the work deadline before each reset/action, including after encoding."""

    def __init__(self, env, deadline):
        self.env, self.deadline = env, deadline

    def reset(self, trial):
        self.deadline.remaining()
        return self.env.reset(trial)

    def step_with_actor(self, action, *, actor):
        self.deadline.remaining()
        if actor != "student":
            raise ValueError("Held-out validation only permits student-owned actions")
        return self.env.step_with_actor(action, actor=actor)


def run(output, *, parent=None, parent_source_root=None, opd_run=None, checkpoint=None,
        max_actions=220, wall_seconds=3600):
    if (type(max_actions) is not int or not 1 <= max_actions <= 220
            or bool(parent) == bool(opd_run)
            or (parent and (not parent_source_root or checkpoint))
            or (opd_run and (not checkpoint or parent_source_root))):
        raise ValueError("Select exactly one frozen source and 1--220 macro actions per episode")
    if Path(output).exists():
        raise FileExistsError("Use a fresh held-out validation directory")
    deadline = Deadline(wall_seconds)
    if parent:
        student, config, state, _, receipt = opd.load_parent(
            parent, parent_source_root, min(120, deadline.remaining()),
        )
        digest = receipt["parent_binding"]["files"]["checkpoint.pt"]
    else:
        student, config, state, digest = opd.load_batch(opd_run, checkpoint, deadline)
        receipt = dict(opd_run=str(Path(opd_run).resolve()), checkpoint=checkpoint)
    if (not set(TRIALS) <= set(config.validation_trials)
            or set(TRIALS).intersection(config.train_trials)
            or set(TRIALS).intersection(config.test_trials)
            or config.robot_action_contract != "upstream"):
        raise ValueError("VAL10--29 must be exclusively held-out in the bound checkpoint")
    student.eval()
    sources = source_hashes()
    output = bootstrap.fresh_directory(output)
    plan = dict(
        kind=KIND, checkpoint_sha256=digest, checkpoint_receipt=receipt,
        planned_trial_ids=TRIALS, config=config.to_dict(), source_sha256=sources,
        suite=config.suite, task_id=config.task_id, backend="native_libero", split="validation",
        action_selection="deterministic", max_actions=max_actions, wall_seconds=wall_seconds,
        batches=[dict(batch_id=f"{digest}:VAL10-29", trial_ids=TRIALS)],
        calibration="inherited unchanged; no calibration fit on held-out observations",
        new_labels=0, optimizer_updates=0, teacher_queries=0, hold_decisions=0,
        qualification_evidence=False, deployment_qualified=False, long_run_authorized=False,
    )
    bootstrap.write_json(output / "plan.json", plan)
    before = {key: value.clone() for key, value in student.state_dict().items()}
    env, error, cleanup_error = None, None, None
    try:
        deadline.remaining()
        encoder = bootstrap.make_encoder(config)
        if encoder.manifest != state["encoder_manifest"]:
            raise ValueError("Held-out encoder differs from the bound checkpoint")
        deadline.remaining()
        env = opd.make_environment(config, encoder, output)
        # No teacher is created; the evaluator has only a frozen student and simulator.
        bootstrap.online_helpers().evaluate_student(
            DeadlineEnvironment(env, deadline), student, config, TRIALS,
            "deterministic", output, max_actions,
        )
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                cleanup_error = dict(type=type(exc).__name__, message=str(exc))
        # Re-read every attempted result, including the failure that stopped evaluation.
        records = []
        for trial in TRIALS:
            path = output / f"evaluation-deterministic-trial-{trial}/result.json"
            if path.exists():
                records.append(json.loads(path.read_text()))
        unchanged = all(torch.equal(value, student.state_dict()[key])
                        for key, value in before.items())
        sources_unchanged = sources == source_hashes()
        complete = bool(error is None and cleanup_error is None and unchanged
                        and sources_unchanged and len(records) == len(TRIALS)
                        and all(row.get("completed") is True
                                and row.get("aborted") is False
                                and row.get("truncated") is False for row in records))
        successes = sum(row.get("success") is True and row.get("completed") is True
                        for row in records)
        manifest = dict(
            **plan, complete=complete, weights_unchanged=unchanged,
            source_unchanged=sources_unchanged,
            attempted_trial_ids=[r["trial_id"] for r in records], successes=successes,
            completed_episodes=sum(r.get("completed") is True for r in records),
            requested_episodes=len(TRIALS), error=error, cleanup_error=cleanup_error,
        )
        bootstrap.write_json(output / "manifest.json", manifest)
        bootstrap.write_json(output / "summary.json", dict(
            **manifest, episodes=records, video_recordings=env.recordings if env else [],
            handoff_trial_evidence_ready=complete,
            # Eligibility means the batch is admissible; success thresholds still apply.
            student_trial_admitted=False,
        ))
        files = {str(path.relative_to(output)): bootstrap.sha256(path)
                 for path in sorted(output.rglob("*")) if path.is_file()}
        bootstrap.write_json(output / "integrity.json", dict(kind=KIND, files=files))
        if not unchanged or not sources_unchanged or cleanup_error:
            raise RuntimeError("Frozen validation integrity/cleanup failure")
    # Check the exact consumer contract before reporting a complete evidence bundle.
    if complete:
        handoff.validation_results(output, digest, config)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parent")
    source.add_argument("--opd-run")
    parser.add_argument("--parent-source-root")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-actions", type=int, default=220)
    parser.add_argument("--wall-seconds", type=int, default=3600)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    Deadline(args.wall_seconds)
    if not args.worker:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                    *sys.argv[1:], "--worker"], start_new_session=True)
        try:
            raise SystemExit(process.wait(timeout=args.wall_seconds))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            if Path(args.output).is_dir():
                bootstrap.write_json(Path(args.output) / "watchdog-timeout.json", dict(
                    kind=KIND, complete=False, process_group_killed=True,
                    qualification_evidence=False, deployment_qualified=False,
                ))
            raise SystemExit("Hard wall limit stopped the frozen validation process group")
    run(args.output, parent=args.parent, parent_source_root=args.parent_source_root,
        opd_run=args.opd_run, checkpoint=args.checkpoint,
        max_actions=args.max_actions, wall_seconds=args.wall_seconds)


if __name__ == "__main__":
    main()
