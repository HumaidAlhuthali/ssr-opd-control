#!/usr/bin/env python3
"""Section 4 scheduler results for the NeurIPS poster: two bar charts that replace the results table.

    .venv/bin/python docs/poster/make_fig4b_scheduler_results_svg.py --fonts DIR [--out docs/poster/fig4b-scheduler-results.svg]

574 x 309 poster units: Section 4's table (241) + its note (54) + one gap (14), so FIG 4 keeps its 430.
Styled by chart_style.py (2026-12-03 restyle; content unchanged).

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
import chart_style as cs  # noqa: E402
import make_fig4_scheduler_svg as f4  # noqa: E402
from chart_style import (BLUE, BLUE_L, GRIDC, INK, ORANGE, PEACH, PLUM, frame, hbar, heading, ln,  # noqa: E402
                         stext, xtick)
from make_fig1_svg import MUTED, WHITE, checks, out, text  # noqa: E402

W, H = 574, 309
ROW, BAR = 15, 10
LIMIT_MS = 100
LAB = 11                                    # row-label size (serif)
TICK = 9.5

A_ROWS = [  # label, p99 ms, colour, slowdown note
    ("RTX 4090 · student alone", 76.7, BLUE_L, None),
    ("RTX 4090 · + scheduled GPU training", 91.7, ORANGE, "1.2× slower"),
    None,                                   # small gap between the two machines
    ("L40S · student alone", 48.6, BLUE_L, None),
    ("L40S · + unscheduled CPU training", 393.9, PLUM, "8.1× slower"),
]
B_ROWS = [  # label, seconds, colour, extras
    ("one training step", 1.25e-3, PEACH, {}),
    ("load a new model", 9e-3, PEACH, {}),
    ("student decision (slowest 1%)", 91.7e-3, ORANGE, {}),
    ("PEAR teacher answer", 68.7, BLUE, {"p95": 214.5, "inside": "69 s median · 215 s p95"}),
    ("full PEAR demonstration", 900.0, BLUE_L, {"to": 1500.0, "inside": "≈ 15–25 min (estimate)"}),
]
LOG0, LOG1 = -4.0, math.log10(2000)         # (b) axis: 0.1 ms .. 2000 s


def rows_frame(y0, rows):
    """Row tops for the bar rows (None = 4-unit gap); returns (tops, top, bottom)."""
    tops, yy = [], y0
    for r in rows:
        if r is None:
            yy += 4
            continue
        tops.append((yy, r))
        yy += ROW
    return tops, y0 - 3, yy - ROW + BAR + 3


def pair(x, y, a, b, fill_a, fill_b, anchor="start"):
    """Bold value a then regular b as two single-style runs, starting (or ending) at x."""
    b = b.lstrip()                                  # SVG/Figma drop a leading space: keep the gap as an offset
    gap = cs.swidth(" ", 10.5) if b else 0
    wa, wb = cs.swidth(a, 10.5, True), cs.swidth(b, 10.5)
    if anchor == "end":
        x -= wa + gap + wb
    stext(x, y, a, size=10.5, weight=700, fill=fill_a)
    if b:
        stext(x + wa + gap, y, b, size=10.5, fill=fill_b)
    return wa + gap + wb


def build() -> str:
    out.clear()
    checks.clear()
    cs.schecks.clear()
    lx = 10 + max(cs.swidth(r[0], LAB) for r in A_ROWS + B_ROWS if r) + 2
    bx0 = round(lx + 8, 1)
    bx1 = W - 12
    span = bx1 - bx0

    # ------------------------------------------------------------ (a) decision latency, linear
    sy = heading(10, 15, W - 20, "(a) Slowest 1% of decisions, alone vs while learning",
                 "2.2B student. Each pair runs on one machine; the pairs differ in machine and setup (matched test: §5).")
    xa = lambda ms: round(bx0 + ms / 400 * span, 1)
    tops, top, bot = rows_frame(sy + 7, A_ROWS)
    for ms in (200, 300):
        ln(xa(ms), top, xa(ms), bot, GRIDC, sw=0.6)
    for t, (lab, v, col, note) in tops:
        stext(lx, t + 8.6, lab, size=LAB, anchor="end", maxw=lx - 10)
        hbar(bx0, xa(v), t, BAR, col)
        if xa(v) - bx0 > 160:                       # long bar: label inside, white
            w = pair(xa(v) - 6, t + 8.3, f"{v:g} ms", f" · {note}", WHITE, WHITE, anchor="end")
            if w > xa(v) - bx0 - 12:
                checks.append((f"(a) inside label too long for its bar", 1.0, -1))
        else:                                       # short bar: label just right of the limit line
            x = max(xa(v), xa(LIMIT_MS)) + 6
            pair(x, t + 8.3, f"{v:g} ms", f" · {note}" if note else "", INK, MUTED)
    frame(bx0, top, bx1, bot, "tblr", sw=0.7)
    ln(xa(LIMIT_MS), top - 2, xa(LIMIT_MS), bot + 2, INK, sw=1.0, dash="3 2")
    for ms in (0, 100, 200, 300, 400):
        lim, last = ms == LIMIT_MS, ms == 400
        xtick(xa(ms), bot, "100 ms limit" if lim else f"{ms} ms" if last else str(ms), size=TICK, bold=lim,
              anchor="end" if last else "middle")
    ya = f4.wrapped(10, bot + 28, "Scheduled learning slows decisions only 1.2× and stays under 100 ms; unscheduled CPU training: 8.1×.", maxw=W - 20)

    # ------------------------------------------------------------ (b) job durations, log scale
    yb = round(ya + 2, 1)
    sy = heading(10, yb + 15, W - 20, "(b) How long each job takes (log scale)",
                 "Bars start at 0.1 ms. RTX 4090, except PEAR (separate H200 server, n = 87 calls).")
    xb = lambda s: round(bx0 + (math.log10(s) - LOG0) / (LOG1 - LOG0) * span, 1)
    tops, top, bot = rows_frame(sy + 7, B_ROWS)
    for e in range(-3, 4):
        if e != -1:
            ln(xb(10.0 ** e), top, xb(10.0 ** e), bot, GRIDC, sw=0.6)
    for t, (lab, v, col, ex) in tops:
        stext(lx, t + 8.6, lab, size=LAB, anchor="end", maxw=lx - 10)
        hbar(bx0, xb(v), t, BAR, col)
        if "to" in ex:                              # a range: dashed extension
            out.append(f'<rect x="{xb(v)}" y="{t + 0.5}" width="{round(xb(ex["to"]) - xb(v) - 0.5, 1)}" height="{BAR - 1}" '
                       f'fill="none" stroke="{BLUE}" stroke-width="1" stroke-dasharray="3 2"/>')
        if "p95" in ex:                             # whisker to p95
            cy = t + BAR / 2
            ln(xb(v), cy, xb(ex["p95"]), cy, INK, sw=1.1)
            ln(xb(ex["p95"]), cy - 3.5, xb(ex["p95"]), cy + 3.5, INK, sw=1.1)
        if "inside" in ex:
            fill = WHITE if col == BLUE else INK
            lab = ex["inside"]
            if lab.startswith("≈"):
                rest = lab[1:].lstrip()
                xr = xb(v) - 6 - cs.swidth(rest, 10.5, True)
                stext(xr, t + 8.3, rest, size=10.5, weight=700, fill=fill)
                text(round(xr - cs.swidth(" ", 10.5, True), 1), t + 8.3, "≈", size=10.5, weight=700, fill=fill,
                     anchor="end")
            else:
                stext(xb(v) - 6, t + 8.3, lab, size=10.5, weight=700, fill=fill, anchor="end",
                      maxw=xb(v) - xb(LIMIT_MS / 1000) - 12)
        else:
            ms = v * 1000
            x = max(xb(v), xb(LIMIT_MS / 1000)) + 6 if ms > 30 else xb(v) + 6
            stext(x, t + 8.3, f"{ms:g} ms", size=10.5, weight=700, maxw=60)
    frame(bx0, top, bx1, bot, "tblr", sw=0.7)
    ln(xb(LIMIT_MS / 1000), top - 2, xb(LIMIT_MS / 1000), bot + 2, INK, sw=1.0, dash="3 2")
    for e, lab in ((-4, "0.1 ms"), (-3, "1 ms"), (-2, "10 ms"), (-1, "100 ms limit"), (0, "1 s"), (1, "10 s"),
                   (2, "100 s"), (3, "1000 s")):
        xtick(xb(10.0 ** e), bot, lab, size=TICK, bold=e == -1)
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
    ap.add_argument("--fonts", help="directory with SourceSans3.ttf and STIXTwoText.ttf, to check text widths")
    a = ap.parse_args()
    if a.fonts:
        from fontTools.ttLib import TTFont
        from fontTools.varLib.instancer import instantiateVariableFont
        path = Path(a.fonts) / "SourceSans3.ttf"
        f4._metrics = (TTFont(path).getBestCmap(), TTFont(path)["head"].unitsPerEm,
                       {w: instantiateVariableFont(TTFont(path), {"wght": w})["hmtx"] for w in (400, 700)})
        cs.load(a.fonts)
    svg = build()
    Path(a.out).write_text(svg)
    print(f"wrote {a.out} ({W}x{H})")
    if a.fonts:
        bad = [s for s, size, maxw in checks if maxw < 0]
        bad += [f"{s!r}" for s, size, maxw in checks if maxw >= 0 and f4.width(s, size, size >= 14) > maxw]
        bad += cs.problems()
        print("text widths: all fit" if not bad else "problems:\n  " + "\n  ".join(bad))


if __name__ == "__main__":
    main()
