#!/usr/bin/env python
"""Plot mock-experiment summaries (needs the `plot` extra: matplotlib).

  python scripts/plot_results.py --input runs/exp --output results/
Figures:
  learning_curves.png  weighted eval loss vs virtual time, and vs cumulative GPU-s (two charts, one axis each)
  lambda_pareto.png    final eval loss vs total GPU-s: value_aware lambda sweep vs baselines
Every figure states seeds and that the mock is an engineering test, not robot task success.
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots in fixed order (validated reference palette, light mode); color follows the entity.
SLOT = {"value_aware": "#257de0", "idle_only": "#f47230", "fixed_frequency": "#00b894",
        "uncertainty_priority": "#f2a600", "error_priority": "#ee7fac", "offline_only": "#008a17",
        "oracle_value": "#6a4ce2"}
INK, INK2, GRID, NEUTRAL = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#8c8c8c"


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)


def load(input_dir: Path):
    runs = defaultdict(list)
    for p in sorted(input_dir.glob("*.summary.json")):
        s = json.loads(p.read_text())
        name = s["run_id"].rsplit("-s", 1)[0]
        runs[name].append(s)
    return runs


def mean_curve(runs, x_of):
    n = min(len(r["eval_curve"]) for r in runs)
    xs = [statistics.fmean(x_of(r["eval_curve"][i]) for r in runs) for i in range(n)]
    ys = [[r["eval_curve"][i]["weighted_eval_loss"] for r in runs] for i in range(n)]
    m = [statistics.fmean(y) for y in ys]
    sd = [statistics.pstdev(y) if len(y) > 1 else 0.0 for y in ys]
    return xs, m, sd


def plot_curves(runs, out: Path, seeds: int):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    panels = [("virtual deployment time (s)", lambda c: c["t_s"]),
              ("cumulative local training GPU-s (train + probe)",
               lambda c: (c["cum_train_gpu_ms"] + c["cum_probe_gpu_ms"]) / 1000)]
    for ax, (xl, xf) in zip(axes, panels):
        for name, color in SLOT.items():
            if name not in runs:
                continue
            xs, m, sd = mean_curve(runs[name], xf)
            dashed = name == "oracle_value"
            ax.plot(xs, m, color=color, linewidth=2, linestyle="--" if dashed else "-",
                    label=name + (" (analysis bound)" if dashed else ""))
            if seeds > 1 and name == "value_aware":
                ax.fill_between(xs, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)],
                                color=color, alpha=0.12, linewidth=0)
        style(ax, xl, "weighted eval loss (normalized, lower is better)")
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower left")
    for t in (300, 600):
        axes[0].axvline(t, color=GRID, linewidth=1, zorder=0)
        axes[0].text(t + 5, axes[0].get_ylim()[1], "visitation shift", color=INK2, fontsize=8, va="top")
    fig.suptitle("Mock learning curves: mean over seeds, band = ±1 sd (value_aware)", color=INK, x=0.01, ha="left")
    if "idle_only" in runs and "fixed_frequency" in runs:
        axes[1].text(0.99, 0.98, "idle_only overlaps fixed_frequency\n(the shared training budget binds both)",
                     transform=axes[1].transAxes, ha="right", va="top", color=INK2, fontsize=8)
    fig.text(0.01, 0.005, f"{seeds} seed(s). Deterministic mock simulator: engineering test of the scheduler, "
             "not evidence of robot task success. Proxy OPD costs (RTX 5090 placeholders).", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out / "learning_curves.png", dpi=160, facecolor="white")
    plt.close(fig)


def agg(rs):
    gpu = [r["training"]["train_gpu_s"] + r["training"]["probe_gpu_s"] for r in rs]
    loss = [r["eval"]["final_weighted_eval_loss"] for r in rs]
    sd = statistics.pstdev(loss) if len(loss) > 1 else 0.0
    return statistics.fmean(gpu), statistics.fmean(loss), sd


def plot_pareto(runs, out: Path, seeds: int):
    sweep = sorted((float(k.split("lam")[1]), agg(v)) for k, v in runs.items() if k.startswith("value_aware_lam"))
    fig, ax = plt.subplots(figsize=(8, 5.2))
    points = []  # merge labels of baselines that land on (nearly) the same point
    for name in ("offline_only", "fixed_frequency", "idle_only", "uncertainty_priority", "error_priority",
                 "fixed_uniform", "adaptive_uniform", "fixed_value"):
        if name in runs:
            x, y, sd = agg(runs[name])
            ax.errorbar(x, y, yerr=sd, fmt="o", color=NEUTRAL, markersize=7, elinewidth=1, capsize=0,
                        markeredgecolor="white", markeredgewidth=2)
            for pt in points:
                if abs(pt[0] - x) < 1.0 and abs(pt[1] - y) < 0.005:
                    pt[2].append(name)
                    break
            else:
                points.append([x, y, [name]])
    for x, y, names in points:
        below = any(abs(x - px) < 3 and 0.005 <= py - y < 0.03 for px, py, _ in points)
        ax.annotate(" = ".join(names), (x, y), xytext=(6, -14) if below else (8, -3), textcoords="offset points",
                    color=INK2, fontsize=8, ha="left")
    if "oracle_value" in runs:
        x, y, sd = agg(runs["oracle_value"])
        ax.errorbar(x, y, yerr=sd, fmt="D", color=SLOT["oracle_value"], markersize=8, elinewidth=1,
                    markeredgecolor="white", markeredgewidth=2, label="oracle_value (analysis bound)")
    if sweep:
        xs, ys = [s[1][0] for s in sweep], [s[1][1] for s in sweep]
        ax.errorbar(xs, ys, yerr=[s[1][2] for s in sweep], fmt="-o", color=SLOT["value_aware"], linewidth=2,
                    markersize=8, markeredgecolor="white", markeredgewidth=2, elinewidth=1,
                    label="value_aware, λ_time sweep")
        for i, (lam, (x, y, _)) in enumerate(sweep):
            first = i == 0   # smallest λ sits just below its neighbour: label it on the left
            ax.annotate(f"λ={lam:g}", (x, y), xytext=(-9, -4) if first else (6, 6), textcoords="offset points",
                        color=INK, fontsize=8, ha="right" if first else "left")
    style(ax, "total local GPU-s spent on training + probes", "final weighted eval loss (lower is better)")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper right")
    ax.set_title("Compute vs. learning: value-aware λ sweep against baselines", color=INK, loc="left")
    fig.text(0.01, 0.005, f"Means over {seeds} seed(s), bars = ±1 sd. Mock simulator (engineering test only).",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "lambda_pareto.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="runs/exp")
    ap.add_argument("--output", default="results")
    a = ap.parse_args()
    runs = load(Path(a.input))
    if not runs:
        raise SystemExit(f"no *.summary.json in {a.input}")
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    seeds = max(len(v) for v in runs.values())
    plot_curves(runs, out, seeds)
    plot_pareto(runs, out, seeds)
    print(f"wrote {out}/learning_curves.png and {out}/lambda_pareto.png")


if __name__ == "__main__":
    main()
