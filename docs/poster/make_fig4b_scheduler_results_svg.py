#!/usr/bin/env python3
"""Section 4 scheduler results for the NeurIPS poster: two bar charts that replace the results table.

    python docs/poster/make_fig4b_scheduler_results_svg.py --out docs/poster/fig4b-scheduler-results.svg [--fonts DIR]

574 x 309 poster units: Section 4's table (241) + its note (54) + one gap (14), so FIG 4 keeps its 430.
Same style as FIG 2 (make_fig2_distill_svg.py).

(a) p99 decision latency of the 2.2B student, alone vs while learning. Each pair is matched on one machine:
    - RTX 4090, Phase 4, paced GPU shadow training: 76.7 -> 91.7 ms (1.20x);
    - ORCD L40S, R7, unscheduled CPU fit_arm: 48.6 -> 393.9 ms (8.10x).
    The two pairs differ in machine and training setup; the matched scheduled-vs-unscheduled test is §5.
    Source: docs/orcd-final-results-summary.md (Pillar 2 latency table).
(b) How long each job takes, log scale:
    - gradient step 1.25 ms and head swap 9 ms (RTX 4090, Phase 4);
    - decision p99 91.7 ms while learning (RTX 4090);
    - PEAR call 68.7 s p50 / 214.5 s p95 (H200, Job 2, n = 87);
    - full PEAR demonstration from reset ~15-25 min (run-plan estimate, docs/full-system-4090.md).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fig4_scheduler_svg as f4  # noqa: E402
from make_fig1_svg import GOLD, MUTED, NAVY, RED, WHITE, checks, out, run, text  # noqa: E402
from make_fig2_distill_svg import DARK_GOLD, GREY, GRID, LIGHT_GOLD, line, title_block  # noqa: E402

W, H = 574, 309
ROW, BAR = 15, 10
LIMIT_MS = 100
LAB = 11.5                                  # row-label size

A_ROWS = [  # label, p99 ms, colour, slowdown note
    ("RTX 4090 · student alone", 76.7, GREY, None),
    ("RTX 4090 · + scheduled GPU training", 91.7, NAVY, "1.2× slower"),
    None,                                   # small gap between the two machines
    ("L40S · student alone", 48.6, GREY, None),
    ("L40S · + unscheduled CPU training", 393.9, RED, "8.1× slower"),
]
B_ROWS = [  # label, seconds, colour, extras
    ("one training step", 1.25e-3, GREY, {}),
    ("load a new model", 9e-3, GREY, {}),
    ("student decision (slowest 1%)", 91.7e-3, NAVY, {}),
    ("PEAR teacher answer", 68.7, GOLD, {"p95": 214.5, "inside": "69 s median · 215 s p95"}),
    ("full PEAR demonstration", 900.0, LIGHT_GOLD, {"to": 1500.0, "inside": "≈ 15–25 min (estimate)"}),
]
LOG0, LOG1 = -4.0, math.log10(2000)         # (b) axis: 0.1 ms .. 2000 s


def hbar(x0, x1, y, color, r=2):
    if x1 - x0 < 1.5:
        line(x0, y, x0, y + BAR, color, sw=2)
        return
    out.append(f'<path d="M{x0} {y} H{round(x1 - r, 1)} Q{x1} {y} {x1} {y + r} V{y + BAR - r} Q{x1} {y + BAR} '
               f'{round(x1 - r, 1)} {y + BAR} H{x0} Z" fill="{color}"/>')


def rows_frame(y0, rows):
    """Row tops for the bar rows (None = 4-unit gap); returns (tops, top, bottom)."""
    tops, yy = [], y0
    for r in rows:
        if r is None:
            yy += 4
            continue
        tops.append((yy, r))
        yy += ROW
    return tops, y0 - 1, yy - 1


def build() -> str:
    lx = 10 + max(f4.width(r[0], LAB, False) for r in A_ROWS + B_ROWS if r) + 2
    bx0 = round(lx + 6, 1)
    span = W - 10 - bx0

    # ------------------------------------------------------------ (a) decision latency, linear
    title_block(0, "(a) Slowest 1% of decisions, alone vs while learning",
                "2.2B student. Each pair runs on one machine; the pairs differ in machine and setup (matched test: §5).")
    xa = lambda ms: round(bx0 + ms / 400 * span, 1)
    tops, top, bot = rows_frame(38, A_ROWS)
    for ms in (200, 300, 400):
        line(xa(ms), top, xa(ms), bot, GRID)
    line(xa(LIMIT_MS), top - 2, xa(LIMIT_MS), bot + 3, NAVY, sw=1.3, dash="4 3")
    line(bx0, top, bx0, bot, MUTED, sw=1.2)
    for t, (lab, v, col, note) in tops:
        text(round(lx, 1), t + 10.8, lab, size=LAB, anchor="end", maxw=lx - 10)
        hbar(bx0, xa(v), t + 2, col)
        if xa(v) - bx0 > 160:                       # long bar: label inside, white
            text(xa(v) - 6, t + 10.6, [run(f"{v:g} ms", weight=700), run(f" · {note}")], size=11, fill=WHITE,
                 anchor="end", maxw=xa(v) - bx0 - 12)
        else:                                       # short bar: label just right of the limit line
            x = max(xa(v), xa(LIMIT_MS)) + 6
            runs = [run(f"{v:g} ms", weight=700)] + ([run(f" · {note}", fill=MUTED)] if note else [])
            text(x, t + 10.6, runs, size=11, maxw=W - 10 - x)
    for ms in (0, 100, 200, 300, 400):
        lim, last = ms == LIMIT_MS, ms == 400
        text(xa(ms) + (4 if last else 0), bot + 12, "100 ms limit" if lim else f"{ms} ms" if last else str(ms),
             size=10, weight=700 if lim else 400, fill=NAVY if lim else MUTED, anchor="end" if last else "middle")
    ya = f4.wrapped(10, bot + 28, "Scheduled learning slows decisions only 1.2× and stays under 100 ms; unscheduled CPU training: 8.1×.", maxw=W - 20)

    # ------------------------------------------------------------ (b) job durations, log scale
    yb = round(ya + 4, 1)
    title_block(yb, "(b) How long each job takes (log scale)",
                "Bars start at 0.1 ms. RTX 4090, except PEAR (separate H200 server, n = 87 calls).")
    xb = lambda s: round(bx0 + (math.log10(s) - LOG0) / (LOG1 - LOG0) * span, 1)
    tops, top, bot = rows_frame(yb + 38, B_ROWS)
    for e in range(-3, 4):
        if e != -1:
            line(xb(10.0 ** e), top, xb(10.0 ** e), bot, GRID)
    line(xb(LIMIT_MS / 1000), top - 2, xb(LIMIT_MS / 1000), bot + 3, NAVY, sw=1.3, dash="4 3")
    line(bx0, top, bx0, bot, MUTED, sw=1.2)
    for t, (lab, v, col, ex) in tops:
        text(round(lx, 1), t + 10.8, lab, size=LAB, anchor="end", maxw=lx - 10)
        hbar(bx0, xb(v), t + 2, col)
        if "to" in ex:                              # a range: dashed extension
            out.append(f'<rect x="{xb(v)}" y="{t + 2}" width="{round(xb(ex["to"]) - xb(v), 1)}" height="{BAR}" '
                       f'fill="none" stroke="{DARK_GOLD}" stroke-width="1" stroke-dasharray="3 2"/>')
        if "p95" in ex:                             # whisker to p95
            cy = t + 2 + BAR / 2
            line(xb(v), cy, xb(ex["p95"]), cy, NAVY, sw=1.2)
            line(xb(ex["p95"]), cy - 3.5, xb(ex["p95"]), cy + 3.5, NAVY, sw=1.2)
        if "inside" in ex:
            text(xb(v) - 6, t + 10.6, ex["inside"], size=11, weight=700, fill=NAVY, anchor="end",
                 maxw=xb(v) - xb(LIMIT_MS / 1000) - 12)
        else:
            ms = v * 1000
            x = max(xb(v), xb(LIMIT_MS / 1000)) + 6 if ms > 30 else xb(v) + 6
            text(x, t + 10.6, f"{ms:g} ms", size=11, weight=700, maxw=60)
    for e, lab in ((-4, "0.1 ms"), (-3, "1 ms"), (-2, "10 ms"), (-1, "100 ms limit"), (0, "1 s"), (1, "10 s"),
                   (2, "100 s"), (3, "1000 s")):
        lim = e == -1
        text(xb(10.0 ** e), bot + 12, lab, size=10, weight=700 if lim else 400, fill=NAVY if lim else MUTED,
             anchor="middle")
    yend = f4.wrapped(10, bot + 28, "Training steps and model loads take milliseconds, so they fit between decisions. "
                      "One PEAR answer takes about 700× the 100 ms limit, so teacher labels, not GPU time, are the "
                      "scarce resource.", maxw=W - 20)
    bottom = yend - 14.5 + 4
    print(f"(a) ends y={ya - 14.5 + 4:.0f}; (b) starts y={yb:.0f}, ends y={bottom:.0f} of {H}")
    if bottom > H:
        checks.append((f"content ends at y={bottom:.0f}, past the figure height {H}", 1.0, -1))

    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            + "\n".join(out) + "\n</svg>\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/poster/fig4b-scheduler-results.svg")
    ap.add_argument("--fonts", help="directory with SourceSans3.ttf, to wrap and check text with real metrics")
    a = ap.parse_args()
    if a.fonts:
        from fontTools.ttLib import TTFont
        from fontTools.varLib.instancer import instantiateVariableFont
        path = Path(a.fonts) / "SourceSans3.ttf"
        f4._metrics = (TTFont(path).getBestCmap(), TTFont(path)["head"].unitsPerEm,
                       {w: instantiateVariableFont(TTFont(path), {"wght": w})["hmtx"] for w in (400, 700)})
    svg = build()
    Path(a.out).write_text(svg)
    print(f"wrote {a.out} ({W}x{H})")
    if a.fonts:
        bad = [s for s, size, maxw in checks if maxw < 0]
        bad += [f"{s!r}" for s, size, maxw in checks if maxw >= 0 and f4.width(s, size, False) > maxw]
        print("text widths: all fit" if not bad else "problems:\n  " + "\n  ".join(bad))


if __name__ == "__main__":
    main()
