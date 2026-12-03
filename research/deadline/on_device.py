"""Run the single-node experiment directly on Linux without a Modal account."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def save_campaign(root, report, files):
    root = Path(root)
    if set(files) != {"mixed", "refit", "labels"}:
        raise ValueError("Unexpected campaign artifacts")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temp:
        staged = Path(temp) / "results"
        staged.mkdir()
        for name, payload in files.items():
            (staged / (name + ".pt")).write_bytes(payload)
        (staged / "report.json").write_text(json.dumps(report, allow_nan=False))
        from local_results import campaign

        campaign(staged, report["seed"])
        staged.rename(root)


def read_panel(path, data):
    from local_results import campaign, outcomes

    report = json.loads((path.parent / "report.json").read_text())
    if path.name not in {"refit.pt", "mixed.pt"} or (
        hashlib.sha256(data).hexdigest() != report["hashes"][path.stem]
    ):
        raise ValueError("Validation evidence belongs to another checkpoint")
    campaign(path.parent, report["seed"])
    return outcomes(report["runs"]["validation"][path.stem], range(10, 30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    fit = sub.add_parser("learn")
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--output", type=Path, required=True)
    pair = sub.add_parser("compare")
    pair.add_argument("--trial", type=int, choices=range(2, 10), required=True)
    pair.add_argument("--checkpoint", type=Path)
    pair.add_argument("--strict", action="store_true")
    series = sub.add_parser("stream")
    series.add_argument("--output", type=Path, required=True)
    series.add_argument("--checkpoint", type=Path, required=True)
    series.add_argument("--thermal-limit", type=float)
    series.set_defaults(strict=False, trial=2)
    pair.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(repo), str(repo / "src"), str(repo / "scripts")]
    if args.output.exists():
        parser.error("Choose an unused output path")
    with TemporaryDirectory() as temp:
        if args.mode == "learn":
            from campaign_device import run

            save_campaign(args.output, *run(args.seed, Path(temp)))
        else:
            from closed_loop_device import run

            data = args.checkpoint.read_bytes() if args.checkpoint else None
            if args.strict and not args.checkpoint:
                parser.error("--strict needs a campaign checkpoint and its sibling report")
            panel = read_panel(args.checkpoint, data) if args.strict else None
            result = run(
                args.trial,
                data,
                Path(temp),
                panel,
                stream=args.mode == "stream",
                thermal_limit=getattr(args, "thermal_limit", None),
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
