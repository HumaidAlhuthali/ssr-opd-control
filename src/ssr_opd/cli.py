from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config
from .experiment import run


def main():
    parser = argparse.ArgumentParser(description="Distributional OPD and adaptive handoff")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser(
        "train", help="Run collection, training, validation and final evaluation"
    )
    train.add_argument("--config", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--resume")
    train.add_argument("--preflight", help="Required measured pilot evidence for robotics training")
    compare = sub.add_parser("compare", help="Matched-label OPD vs teacher-trajectory baseline")
    compare.add_argument("--config", required=True)
    compare.add_argument("--output", required=True)
    compare.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    export = sub.add_parser("export", help="Export a verified CPU inference artifact")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    robot = sub.add_parser(
        "robot-rollout", help="Record real LIBERO cameras for a robotics checkpoint"
    )
    robot.add_argument("--checkpoint", required=True)
    robot.add_argument("--output", required=True)
    robot.add_argument("--trial", type=int, default=40)
    robot.add_argument("--actor", choices=["student", "teacher", "handoff"], default="student")
    robot.add_argument("--device")
    robot.add_argument("--teacher-url")
    args = parser.parse_args()
    if args.command == "robot-rollout":
        from .robot_rollout import record_robot_rollout

        result = record_robot_rollout(
            args.checkpoint, args.output, args.trial, args.actor, args.device, args.teacher_url
        )
        print(json.dumps({"success": result["success"], "video": result["video"]}, indent=2))
        return
    if args.command == "export":
        from .export import export_checkpoint

        print(json.dumps(export_checkpoint(args.checkpoint, args.output), indent=2))
        return
    config = Config.load(args.config)
    if args.command == "train":
        result = run(config, args.output, args.resume, preflight_report=args.preflight)
        print(
            json.dumps(
                {
                    "output": str(Path(args.output).resolve()),
                    "student_success": result["student"]["success_rate"],
                    "handoff_success": result["handoff"]["success_rate"],
                },
                indent=2,
            )
        )
    else:
        summaries = []
        for seed in args.seeds:
            for mode in ("opd", "off_policy"):
                settings = Config(**{**config.to_dict(), "seed": seed, "mode": mode})
                path = Path(args.output) / f"{mode}-{seed}"
                result = run(settings, path)
                summaries.append(
                    dict(
                        seed=seed,
                        mode=mode,
                        labels=result["labels"],
                        student_success=result["student"]["success_rate"],
                        handoff_success=result["handoff"]["success_rate"],
                    )
                )
        (Path(args.output) / "comparison.json").write_text(json.dumps(summaries, indent=2))
        print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
