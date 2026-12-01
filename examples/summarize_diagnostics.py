"""Rebuild the checked-in diagnostic report from completed local experiment outputs."""
# Long lines in this file are embedded Markdown paragraphs and table headers.
# ruff: noqa: E501

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--reach", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "assets").mkdir(exist_ok=True)
    summaries, learning = [], {}
    for file in sorted(args.comparison.glob("*/results.json")) + [args.reach / "results.json"]:
        result = json.loads(file.read_text())
        handoff = result["handoff"]
        summary = dict(
            environment=result["environment"],
            mode=result["mode"],
            seed=result["seed"],
            labels=result["labels"],
            updates=result["updates"],
            student_parameters=result["student_parameters"],
            student_success=result["student"]["success_rate"],
            teacher_success=result["teacher"]["success_rate"],
            handoff_success=handoff["success_rate"],
            test_episodes=handoff["episodes"],
            teacher_queries=handoff["teacher_queries"],
            student_moves=handoff["student_executed_moves"],
            teacher_moves=handoff["teacher_executed_moves"],
            handoff_latency=handoff["latency"],
            transitions=result["controller"]["transitions"],
            runtime=result["runtime"],
        )
        summaries.append(summary)
        with (file.parent / "learning_curve.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        key = (result["environment"], result["mode"])
        learning.setdefault(key, []).append(
            [[int(row["labels"]), float(row["validation_success"])] for row in rows]
        )
    (args.output / "diagnostic-results.json").write_text(json.dumps(summaries, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for (environment, mode), curves in learning.items():
        array = np.asarray(curves)
        axis = axes[0 if environment == "pick_place" else 1]
        x, y = array[0, :, 0], array[:, :, 1]
        axis.plot(x, y.mean(0), "o-", label=mode.replace("_", " "), markersize=3)
        axis.fill_between(
            x, np.maximum(0, y.mean(0) - y.std(0)), np.minimum(1, y.mean(0) + y.std(0)), alpha=0.15
        )
    for axis, title in zip(axes, ["Grid pick/place: 3 seeds", "Continuous reach: 1 seed"]):
        axis.set(title=title, xlabel="Newly labeled observations", ylim=(-0.03, 1.05))
        axis.grid(alpha=0.15)
        axis.legend(loc="lower right")
    axes[0].set_ylabel("Unassisted validation success")
    fig.suptitle("Local diagnostics only - not PEAR / LIBERO benchmark results", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.output / "assets/diagnostics.png", dpi=180)
    plt.close(fig)
    table = [
        "| Environment | Mode | Seed | Labels | Student success | Handoff success | Student moves / all |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summaries:
        total = r["student_moves"] + r["teacher_moves"]
        table.append(
            f"| {r['environment']} | {r['mode']} | {r['seed']} | {r['labels']} | "
            f"{r['student_success']:.0%} | {r['handoff_success']:.0%} | "
            f"{r['student_moves']}/{total} ({r['student_moves'] / total:.1%}) |"
        )
    report = (
        """# Measured local diagnostic results

Measured in this workspace on macOS/ARM, CPU, Python 3.11. Each final evaluation uses 50 separate test starts. The grid split partitions actual initial arrangements across train/validation/test. Full runtime and latency measurements are in [diagnostic-results.json](diagnostic-results.json).

These experiments verify the software pipeline and handoff behavior. They do not measure PEAR, LIBERO, Jetson, or RTX hardware performance. Both grid methods solve this simple environment; these results do not show an OPD advantage. The teacher-trajectory method can learn this diagnostic sooner, which is a useful limitation of the task rather than a result to hide.

"""
        + "\n".join(table)
        + """

![Diagnostic learning curves](assets/diagnostics.png)

The grid curves show mean and standard deviation across training seeds 7, 17 and 27. Continuous reach shows seed 7 only. Every run uses 6,144 newly labeled observations and 1,440 gradient steps. Replayed observations do not increase the label count. Continuous reach uses eight teacher samples per label; the grid teacher supplies its full categorical distribution.

Teacher-only final success is 100% in these diagnostics. The handoff reaches student-primary, with the remaining teacher moves largely due to the configured periodic audit. Pure OPD collection has zero teacher-executed training moves. Learning curves are validation metrics; final-test outcomes are in the table and JSON.

Handoff promotion, rollback after reliability loss, asynchronous state identity, mathematical KL direction, multi-mode preservation, independent evaluation splits, exact CPU checkpoint resume, PEAR transport contracts and exported inference are covered by the test suite. The simulator integration fixture is a protocol test, not a real LIBERO execution.

Reproduce:

```bash
uv run ssr-opd compare --config configs/pick_place.json --output runs/verified-comparison --seeds 7 17 27
uv run ssr-opd train --config configs/reach.json --output runs/reach
uv run python examples/summarize_diagnostics.py --comparison runs/verified-comparison --reach runs/reach
```

Fresh output directories are required. To connect the actual teacher and simulator, follow [PEAR integration](pear-integration.md). Real-model results, VLM-backbone validation and device benchmarks remain to be run on the GPU environment. Compute scheduling remains assigned to the separate owner.
"""
    )
    (args.output / "results.md").write_text(report)


if __name__ == "__main__":
    main()
