#!/usr/bin/env python3
"""Generate matching-style poster figures for P1 (FIG 6a), P4 (FIG 6d), and P3 (Fair Corrections)
using the exact palette from docs/poster/make_fig1_svg.py.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, GOLD, TAN, MUTED, LINE, WHITE, RED, TEAL = (
    "#14242B", "#E0A100", "#F1ECDF", "#5B676D", "#B4BBBE", "#FFFFFF", "#B23A2E", "#2A6F7B"
)
OUT = Path("docs/poster")
ASSETS = Path("docs/assets/full-system-4090")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Source Sans 3", "Source Sans Pro", "DejaVu Sans", "Arial"],
    "axes.edgecolor": LINE,
    "axes.linewidth": 0.9,
    "axes.facecolor": WHITE,
    "figure.facecolor": TAN,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
})


def save_fig(fig, stem: str):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_fig6a():
    rows = {r["mode"]: r for r in json.load(open(ASSETS / "stress/stress_summary.json"))}
    modes = ["solo", "scheduled", "unscheduled", "unscheduled_cpu"]
    labels = ["Solo", "Scheduled\n(Gate)", "Unsched.\n(GPU)", "Unsched.\n(CPU)"]
    colors = [MUTED, TEAL, GOLD, RED]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    fig.subplots_adjust(wspace=0.28, top=0.80, bottom=0.22)
    fig.suptitle("FIG 6a · Full-Loop On-Device Stress Test on RTX 4090 (800 ms macro period, 100 ms deadline)",
                 fontsize=13, fontweight="bold", y=0.96, color=NAVY)

    # Panel 1: p50 & p99 latency
    ax = axes[0]
    x = np.arange(len(modes))
    p50 = [rows[m]["decision_response_ms"]["p50"] for m in modes]
    p99 = [rows[m]["decision_response_ms"]["p99"] for m in modes]
    ax.bar(x - 0.18, p50, 0.34, color=LINE, edgecolor=NAVY, lw=0.8, label="p50")
    ax.bar(x + 0.18, p99, 0.34, color=colors, edgecolor=NAVY, lw=0.8, label="p99")
    ax.axhline(100, color=RED, ls="--", lw=1.2, label="100 ms deadline")
    for i, v in enumerate(p99):
        ratio = v / p99[0]
        ax.text(x[i] + 0.18, v + 3, f"{v:.0f}\n({ratio:.2f}×)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Decision response (ms)", fontsize=9.5, fontweight="bold")
    ax.set_title("(a) Decision Latency (p50 / p99)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, 200); ax.grid(axis="y", color=LINE, alpha=0.35, ls=":")
    ax.legend(frameon=True, facecolor=WHITE, fontsize=8, loc="upper left")

    # Panel 2: Deadline miss rate
    ax = axes[1]
    misses = [100.0 * rows[m]["deadline_misses"] / rows[m]["decisions"] for m in modes]
    ax.bar(x, misses, 0.54, color=colors, edgecolor=NAVY, lw=0.9)
    for i, v in enumerate(misses):
        n_m = rows[modes[i]]["deadline_misses"]
        n_d = rows[modes[i]]["decisions"]
        ax.text(x[i], v + 1.4, f"{v:.1f}%\n({n_m}/{n_d})", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.annotate("8.9× fewer misses\nthan unscheduled GPU", xy=(1.0, misses[1] + 10.5), xytext=(0.45, 45),
                ha="center", arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3),
                fontsize=8.4, fontweight="bold", color=TEAL,
                bbox=dict(boxstyle="round,pad=0.32", fc=WHITE, ec=TEAL, lw=1.0))
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Deadline misses >100 ms (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(b) Control Deadline Miss Rate", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, 72); ax.grid(axis="y", color=LINE, alpha=0.35, ls=":")

    # Panel 3: Learning throughput & power
    ax = axes[2]
    upd_k = [rows[m]["updates_per_hour"] / 1000.0 for m in modes]
    gate_k = [rows[m]["gate_decisions_per_hour"] / 1000.0 for m in modes]
    ax.bar(x - 0.19, upd_k, 0.35, color=TEAL, edgecolor=NAVY, lw=0.8, label="Train updates (k/h)")
    ax.bar(x + 0.19, gate_k, 0.35, color=GOLD, edgecolor=NAVY, lw=0.8, label="Gate decisions (k/h)")
    for i in range(1, len(modes)):
        ax.text(x[i] - 0.19, upd_k[i] + 1.2, f"{upd_k[i]:.1f}k", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.text(x[i] + 0.21, gate_k[i] + 1.2, f"{gate_k[i]:.1f}k", ha="center", va="bottom", fontsize=7.8)
    p_str = "Avg GPU power: solo 62 W · scheduled 203 W (162 J/dec) · unsched GPU 218 W (174 J/dec) · CPU 208 W"
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Throughput (thousands / hour)", fontsize=9.5, fontweight="bold")
    ax.set_title("(c) Learning & Gate Throughput", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, 64); ax.grid(axis="y", color=LINE, alpha=0.35, ls=":")
    ax.legend(frameon=True, facecolor=WHITE, fontsize=8, loc="upper left")

    fig.text(0.5, 0.03,
             f"Archived-observation replay with replayed PEAR latencies on desktop RTX 4090. {p_str} · Atomic swap: 6.6 ms p50 · Training VRAM overhead: +147 MB.",
             ha="center", fontsize=8.4, color=MUTED, style="italic")
    save_fig(fig, "fig6a-stress-test")


def make_fig6d():
    fp16_meta = json.load(open(ASSETS / "extras/demo32_fp16.pt.json"))
    int8_meta = json.load(open(ASSETS / "extras/demo32_int8.pt.json"))
    fp16_ok = sum(bool(x["success"]) for x in json.load(open(ASSETS / "extras/eval_fp16_summary.json")))
    int8_ok = sum(bool(x["success"]) for x in json.load(open(ASSETS / "extras/eval_int8_summary.json")))
    g2 = json.load(open(ASSETS / "fair/eval_g2_summary.json"))
    fp32_ok = sum(bool(x["success"]) for x in g2 if x["arm"]["name"] == "demo_fresh_s7")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    fig.subplots_adjust(wspace=0.36, top=0.80, bottom=0.22)
    fig.suptitle("FIG 6d · TinyML Footprint Scaling (500M vs 2.2B) & Replay Memory Compression",
                 fontsize=12.5, fontweight="bold", y=0.96, color=NAVY)

    # Panel A: 500M vs 2.2B footprint
    ax = axes[0]
    models = ["SmolVLM2-500M\n(1.10 GB · 70.1 ms p99)", "SmolVLM2-2.2B\n(4.56 GB · 91.7 ms p99)"]
    succ = [5/20*100, 16/20*100]
    ax.bar([0, 1], succ, 0.46, color=[MUTED, TEAL], edgecolor=NAVY, lw=0.9)
    for i, (v, raw) in enumerate(zip(succ, ["5/20 (25%)", "16/20 (80%)"])):
        ax.text(i, v + 2.5, raw, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Success on 30–49 (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(a) Student Capacity vs Footprint (demos32 NLL)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, 114); ax.grid(axis="y", color=LINE, alpha=0.35, ls=":")
    ax.text(0.5, 102, "2.2B stays <100 ms concurrent p99 (+3.2× success)",
            ha="center", fontsize=8.4, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.28", fc=WHITE, ec=TEAL, lw=0.9))

    # Panel B: Replay compression
    ax = axes[1]
    fmts = ["fp32\n(baseline)", "fp16\n(1.79× smaller)", "int8\n(2.97× smaller)"]
    mbs = [fp16_meta["fp32_mb_per_1000_states"], fp16_meta["mb_per_1000_states"], int8_meta["mb_per_1000_states"]]
    oks = [fp32_ok, fp16_ok, int8_ok]
    x = np.arange(3)
    ax2 = ax.twinx()
    b_mb = ax.bar(x - 0.18, mbs, 0.34, color=LINE, edgecolor=NAVY, lw=0.8, label="Size (MB/1k)")
    b_ok = ax2.bar(x + 0.18, [o/20*100 for o in oks], 0.34, color=[NAVY, TEAL, RED], edgecolor=NAVY, lw=0.8, label="VAL 10–29 (%)")
    for i, (mb, o) in enumerate(zip(mbs, oks)):
        ax.text(x[i] - 0.18, mb + 0.8, f"{mb:.1f} MB", ha="center", va="bottom", fontsize=8.2)
        ax2.text(x[i] + 0.18, o/20*100 + 2.5, f"{o}/20", ha="center", va="bottom", fontsize=9, fontweight="bold",
                 color=RED if o == 0 else NAVY)
    ax.set_xticks(x); ax.set_xticklabels(fmts, fontsize=9)
    ax.set_ylabel("Replay size (MB / 1,000 states)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("VAL 10–29 success (%)", fontsize=9.5, fontweight="bold", color=TEAL)
    ax.set_ylim(0, 36); ax2.set_ylim(0, 82)
    ax.set_title("(b) Compressed Replay Memory (demos32, seed 7)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="y", color=LINE, alpha=0.35, ls=":")
    ax.text(1.92, 20.5, "int8 (~3 cm drift)\ncollapses grasping", ha="center", fontsize=8.0, fontweight="bold", color=RED,
            bbox=dict(boxstyle="round,pad=0.25", fc=WHITE, ec=RED, lw=0.9))
    ax.legend([b_mb, b_ok], ["Size (MB / 1k states)", "VAL 10–29 success (%)"],
              frameon=True, facecolor=WHITE, fontsize=7.6, loc="upper right", bbox_to_anchor=(0.99, 0.99))

    fig.text(0.5, 0.03,
             "500M vs 2.2B from Phase 3/4 on RTX 4090 (solo p99: 51.7 vs 76.7 ms). Replay compression keeps discrete gripper/history exact; team fp32 seed-7 reference = 11/20.",
             ha="center", fontsize=8.2, color=MUTED, style="italic")
    save_fig(fig, "fig6d-tinyml-extras")


def make_fig_p3():
    g1 = json.load(open(ASSETS / "fair/eval_g1_summary.json"))
    g2 = json.load(open(ASSETS / "fair/eval_g2_summary.json"))
    scores = {}
    for d in (g1, g2):
        for x in d:
            a = x["arm"]["name"]
            scores.setdefault(a, []).append(bool(x["success"]))
    sums = {k: sum(v) for k, v in scores.items()}

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    fig.subplots_adjust(top=0.82, bottom=0.24)
    groups = [
        ("demos32\n(team ref, 3 seeds)", [11, 15, 9], TEAL),
        ("demo_fresh_s7\n(fit_arm check)", [sums["demo_fresh_s7"]], "#4B8E99"),
        ("corr_parent\n(opd32, 2 seeds)", [sums["corr_parent_s7"], sums["corr_parent_s11"]], GOLD),
        ("corr_fresh\n(opd32, 3 seeds)", [sums["corr_fresh_s7"], sums["corr_fresh_s11"], sums["corr_fresh_s23"]], RED),
    ]
    x = np.arange(len(groups))
    means = [float(np.mean(vals)) for _, vals, _ in groups]
    cols = [c for _, _, c in groups]
    ax.bar(x, means, 0.50, color=cols, edgecolor=NAVY, lw=0.9, alpha=0.88)
    for i, (_, vals, _) in enumerate(groups):
        offs = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [0.0]
        ax.scatter(x[i] + np.array(offs), vals, color=NAVY, s=38, zorder=5, edgecolor=WHITE, lw=0.8)
        y_txt = max(vals) + 0.7 if i != 1 else vals[0] + 0.5
        ax.text(x[i], y_txt, f"{means[i]:.1f}/20\n({', '.join(map(str, vals))})",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec="none", alpha=0.85))
    ax.axhline(11.67 - 1.0, color=NAVY, ls="--", lw=1.1, label="Competitive bar (demos32 mean − 1 = 10.7/20)")
    ax.axhline(5.0, color=MUTED, ls=":", lw=1.1, label="warm18 baseline (5/20)")
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylabel("VAL 10–29 successes (of 20)", fontsize=9.5, fontweight="bold")
    ax.set_title("P3 · Fair Matched-Recipe Test: Demonstrations vs Single-Step Corrections (32 States)",
                 fontsize=11, fontweight="bold", pad=10)
    ax.set_ylim(0, 19.2); ax.grid(axis="y", color=LINE, alpha=0.35, ls=":")
    ax.legend(frameon=True, facecolor=WHITE, fontsize=8.2, loc="upper right")
    fig.text(0.5, 0.03,
             "All F_fair arms trained with identical fresh/parent AdamW 2:1 NLL recipe (400 updates). Verdict: corr_fresh mean 2.7/20 << 10.7/20 → demonstration-heavy stays.",
             ha="center", fontsize=8.2, color=MUTED, style="italic")
    save_fig(fig, "fig-p3-fair-corrections")


def make_fig6b():
    rounds_path = ASSETS / "live/rounds.jsonl"
    if not rounds_path.exists():
        return
    recs = [json.loads(line) for line in rounds_path.read_text().splitlines() if line.strip()]
    t0 = recs[0]["start_unix"]
    xs = [0.0]
    vals = [5.0]
    reps = [5.0]
    labels = ["R0\n(warm18)"]
    t_shares = [0.0]
    for r in recs:
        hrs = (r["end_unix"] - t0) / 3600.0
        xs.append(hrs)
        v = int(str(r["deployed_val_10_29"]).split("/")[0])
        rep_s = str(r["deployed_30_49"]).split("/")[0]
        rep = int(rep_s) if rep_s.isdigit() else reps[-1]
        vals.append(v)
        reps.append(rep)
        tag = "DEPLOY" if r["deployed"] else "KEEP"
        labels.append(f"R{r['round']}\n({tag})")
        t_shares.append(100.0 * r.get("teacher_macro_share", 0.0))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.30, top=0.80, bottom=0.22)
    fig.suptitle("FIG 6b · Live Continual Distillation Curve & Closed-Loop Deploy Gate (RTX 4090 + Modal B200 PEAR)",
                 fontsize=12.2, fontweight="bold", y=0.96, color=NAVY)

    # Panel A: Deployed VAL 10-29 & 30-49 vs round
    idx = np.arange(len(xs))
    ax.plot(idx, [v/20*100 for v in vals], "-o", color=TEAL, lw=2.3, ms=8, label="VAL 10–29 (deploy gate)")
    ax.plot(idx, [v/20*100 for v in reps], "-s", color=GOLD, lw=2.3, ms=8, label="30–49 (report split)")
    for i, (v, rp) in enumerate(zip(vals, reps)):
        ax.annotate(f"{int(v)}/20", (idx[i], v/20*100), textcoords="offset points",
                    xytext=(-14, -17 if rp > v else 9),
                    fontsize=8.8, fontweight="bold", color=TEAL)
        ax.annotate(f"{int(rp)}/20", (idx[i], rp/20*100), textcoords="offset points",
                    xytext=(8, -14 if v == rp else 8),
                    fontsize=8.8, fontweight="bold", color="#9C6F00")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"{l}\n({h:.2f} h)" for l, h in zip(labels, xs)], fontsize=8.8)
    ax.set_ylabel("Closed-loop success (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(a) Deployed Head Success Across Live Rounds", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, 100); ax.set_xlim(-0.35, len(xs) - 0.65)
    ax.grid(axis="y", color=LINE, alpha=0.35, ls=":")
    ax.legend(frameon=True, facecolor=WHITE, fontsize=8.4, loc="upper left")
    if len(recs) >= 2:
        ax.text(len(xs) - 1, 22, f"Teacher macro share:\nR1 {t_shares[1]:.1f}% → R2 {t_shares[2]:.1f}%",
                ha="right", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.3", fc=WHITE, ec=LINE, lw=0.9))

    # Panel B: Candidate gate selection (all candidates across rounds)
    c_labels, c_vals, c_cols = ["R0 warm18"], [5], [MUTED]
    for r in recs:
        chosen = r["gate"].get("chosen")
        for c in r["gate"]["candidates"]:
            nm = Path(c["candidate"]).name.replace("fresh_", "")
            c_labels.append(f"R{r['round']} {nm}")
            c_vals.append(c["successes"])
            if c["candidate"] == chosen and r["deployed"]:
                c_cols.append(TEAL)
            elif c["successes"] < c["current"]:
                c_cols.append(RED)
            else:
                c_cols.append(GOLD)
    cx = np.arange(len(c_labels))
    ax2.bar(cx, c_vals, 0.56, color=c_cols, edgecolor=NAVY, lw=0.85)
    for i, v in enumerate(c_vals):
        ax2.text(cx[i], v + 0.4, f"{v}/20", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax2.axhline(5 + 2, color=TEAL, ls="--", lw=1.0, label="R1 deploy bar (cur + 2 = 7/20)")
    ax2.set_xticks(cx); ax2.set_xticklabels(c_labels, fontsize=8.0, rotation=18, ha="right")
    ax2.set_ylabel("VAL 10–29 gate successes (of 20)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Closed-Loop Gate Blocks Regressions", fontsize=10.5, fontweight="bold", pad=8)
    ax2.set_ylim(0, 16.5); ax2.grid(axis="y", color=LINE, alpha=0.35, ls=":")
    ax2.legend(frameon=True, facecolor=WHITE, fontsize=7.8, loc="upper left")

    fig.text(0.5, 0.03,
             "Separate ordered processes on RTX 4090 + off-device Modal B200 PEAR (13–16 s/turn). Teal = deployed winner; Red = regression blocked by gate; 30–49 reused dev split.",
             ha="center", fontsize=8.2, color=MUTED, style="italic")
    save_fig(fig, "fig6b-learning-curve")


if __name__ == "__main__":
    make_fig6a()
    make_fig6b()
    make_fig6d()
    make_fig_p3()
    print("Generated fig6a, fig6b, fig6d, fig-p3 OK!")
