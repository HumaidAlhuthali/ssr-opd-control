#!/usr/bin/env python3
"""Section 3 handoff results for the poster: three bar charts that replace the handoff results table.

    .venv/bin/python docs/poster/make_fig3_handoff_results_svg.py --fonts DIR [--height H] [--out ...]

Drawn at 574 wide like FIG 2 / FIG 4b, then scaled to the 588-wide column in Figma. Lettered (c)-(e) because
the live-round figure above them in Section 3 already uses (a) and (b). Styled by chart_style.py
(2026-12-03 restyle; content unchanged).

(c) Three uncertainty signals on the same 2.2B student (R6, experiments/real/signal_check.py; demos32 head;
    278 states from 20 starts of LIBERO-Object task 1 vs 201 from 10 starts of unseen task 2; 5-head ensemble):
      Spearman rho with the student's action error vs PEAR: laplace 0.62, ensemble 0.38, spread 0.26
      AUROC unseen vs own task:                                 0.74, 0.68, 0.68   (pre-registered bar 0.70)
      firing on unseen states at the 12.2% own-task threshold: 22.4%, 24.4%, 34.8% (bar: 2x = 24.5%)
    Source: docs/assets/orcd-runbook-r1-r7/signal_check.json.
(d) Mid-episode PEAR rescues (Phase 5, 2.2B, one seed, success on 40 starts; every rescue state comes from
    1 clean rescue in 9 attempts): warm 10, warm + all clean rescues 2, warm + filtered rescues 10,
    demos32 27, demos32 + filtered rescues 15 (5 starts gained, 17 lost).
    Source: docs/assets/handoff-rescue-opd/README.md.
(e) Deploy check vs success on other starts (Spearman rho): open-loop fresh-label loss 0.14 over 9 heads (R1);
    20 closed-loop episodes 0.84 over 29 heads (docs/poster/poster-baseline.md). Different head sets, so not a
    matched pair. The open-loop check also approved demos32 16/20 -> demos53 3/20 (Phase 3 checkpoints).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chart_style as cs  # noqa: E402
import make_fig4_scheduler_svg as f4  # noqa: E402
from chart_style import (BLUE, BLUE_L, GRIDC, INK, ORANGE, PEACH, frame, hbar, heading, ln, stext,  # noqa: E402
                         xtick)
from make_fig1_svg import MUTED, checks, out, text  # noqa: E402

W = 574
LAB = 11
TICK = 9.5
ROW, BAR = 15, 10

SIGNALS = ["Laplace (chosen)", "5-head disagreement", "Mixture spread"]
SIG_COL = [ORANGE, BLUE, BLUE_L]
PANELS = [  # header, domain, ticks (value, label), values, value labels, pre-registered bar
    ("Tracks real mistakes (ρ)", (0.0, 1.0), [(0, "0"), (0.5, "0.5"), (1, "1")],
     [0.622, 0.378, 0.260], ["0.62", "0.38", "0.26"], None),
    ("Separates unseen (AUROC)", (0.5, 1.0), [(0.5, "0.5 = chance"), (1, "1")],
     [0.744, 0.683, 0.683], ["0.74", "0.68", "0.68"], 0.70),
    ("Fires on unseen states", (0.0, 0.4), [(0, "0"), (0.2, "20%"), (0.4, "40%")],
     [0.224, 0.244, 0.348], ["22%", "24%", "35%"], 2 * 0.1223),
]
RESCUE = [("Warm start (18 states)", 10, BLUE_L), ("+ all clean rescues", 2, PEACH), ("+ filtered rescues", 10, ORANGE),
          None, ("Full demos (32 states)", 27, BLUE), ("+ filtered rescues", 15, ORANGE)]
GATE = [("Label loss (open loop)", 0.14, BLUE_L), ("20 real episodes", 0.84, ORANGE)]


def bars(x0, top, rows, dom, ticks, span, boxw, fmt, bar_at=None):
    """Framed horizontal bars from x0 over span for domain dom; returns the baseline of the tick labels."""
    lo, hi = dom
    xv = lambda v: round(x0 + (v - lo) / (hi - lo) * span, 1)
    tops, yy = [], top
    for r in rows:
        if r is None:
            yy += 4
            continue
        tops.append((yy, r))
        yy += ROW
    y0, y1 = top - 3, yy - ROW + BAR + 3
    for v, _ in ticks:
        if v != lo:
            ln(xv(v), y0, xv(v), y1, GRIDC, sw=0.6)
    for t, (lab, v, col) in tops:
        if lab is not None:
            stext(x0 - 6, t + 8.6, lab, size=LAB, anchor="end", maxw=x0 - 6 - 9)
        hbar(x0, xv(v), t, BAR, col)
        xl, lab_w = xv(v) + 4, cs.swidth(fmt(v), 10.5, True)
        if bar_at is not None and xl - 2 < xv(bar_at) < xl + lab_w + 2:   # keep the label off the dashed line
            xl = xv(bar_at) + 4
        stext(xl, t + 8.4, fmt(v), size=10.5, weight=700, maxw=40)
    frame(x0, y0, x0 + boxw, y1, "tblr", sw=0.7)
    if bar_at is not None:
        ln(xv(bar_at), y0 - 2, xv(bar_at), y1 + 2, INK, sw=1.0, dash="3 2")
    for v, lab in ticks:
        xtick(xv(v), y1, lab, size=TICK, anchor="start" if v == lo and len(lab) > 3 else "middle")
    return y1 + 3 + TICK * 0.95


def build(H: int) -> str:
    out.clear()
    checks.clear()
    cs.schecks.clear()
    # ------------------------------------------------ (c) signals: one row per signal, three metric panels
    heading(10, 15, W - 20, "(c) Three uncertainty signals on the same 2.2B student",
            "278 states on 20 starts of its own task vs 201 on 10 starts of an unseen task. Dashed: our bar.")
    lx = 10 + max(cs.swidth(s, LAB) for s in SIGNALS)
    px0, gapx = lx + 8, 14
    pw = (W - 10 - px0 - 2 * gapx) / 3
    top = 58
    for k, (head, dom, ticks, vals, labs, bar_at) in enumerate(PANELS):
        x0 = round(px0 + k * (pw + gapx), 1)
        stext(x0 + pw / 2, top - 8, head, size=10.5, weight=700, anchor="middle", maxw=pw)
        rows = [(SIGNALS[i] if k == 0 else None, vals[i], SIG_COL[i]) for i in range(3)]
        lab_of = dict(zip(vals, labs))
        yc = bars(x0, top, rows, dom, ticks, pw - 32, pw, lambda v, d=lab_of: d[v], bar_at)
    # ------------------------------------------------ (d) rescues | (e) deploy check
    hw = (W - 20 - 20) / 2
    xl, xr = 10, round(10 + hw + 20, 1)
    y2 = yc + 6
    ends = []
    for x, title, sub, rows, dom, ticks, fmt, take in (
        (xl, "(d) Teacher rescues mid-episode", "Success on 40 starts, one seed. All rescue data: 1 clean rescue in 9 tries.",
         RESCUE, (0, 40), [(0, "0"), (20, "20"), (40, "40")], lambda v: f"{v:g}/40",
         "Rescues never beat the model they were added to."),
        (xr, "(e) Which deploy check works?", "Spearman ρ with success on other starts; 9 vs 29 heads, not matched.",
         GATE, (0, 1), [(0, "0"), (0.5, "0.5"), (1, "1")], lambda v: f"{v:.2f}",
         "Label loss approved a 16/20 → 3/20 regression."),
    ):
        heading(x, y2 + 15, hw, title, None)
        ys = f4.wrapped(x, y2 + 33, sub, maxw=hw, size=11, lh=13, fill=MUTED)
        rtop = ys - 13 + 10
        lw = max(cs.swidth(r[0], LAB) for r in rows if r)
        bx0 = round(x + lw + 6, 1)
        boxw = x + hw - bx0
        yb = bars(bx0, rtop, rows, dom, ticks, boxw - 40, boxw, fmt)
        ends.append(f4.wrapped(x, yb + 14, take, maxw=hw) - 14.5 + 4)
    bottom = max(ends)
    print(f"(c) ends y={yc:.0f}; (d)/(e) end y={bottom:.0f} of {H}")
    if bottom > H:
        checks.append((f"content ends at y={bottom:.0f}, past the figure height {H}", 1.0, -1))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            + "\n".join(out) + "\n</svg>\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/poster/fig3-handoff-results.svg")
    ap.add_argument("--height", type=int, default=284)
    ap.add_argument("--fonts", help="directory with SourceSans3.ttf and STIXTwoText.ttf, to check text widths")
    a = ap.parse_args()
    if a.fonts:
        from fontTools.ttLib import TTFont
        from fontTools.varLib.instancer import instantiateVariableFont
        path = Path(a.fonts) / "SourceSans3.ttf"
        f4._metrics = (TTFont(path).getBestCmap(), TTFont(path)["head"].unitsPerEm,
                       {w: instantiateVariableFont(TTFont(path), {"wght": w})["hmtx"] for w in (400, 700)})
        cs.load(a.fonts)
    svg = build(a.height)
    Path(a.out).write_text(svg)
    print(f"wrote {a.out} ({W}x{a.height})")
    if a.fonts:
        bad = [s for s, size, maxw in checks if maxw < 0]
        bad += [f"{s!r}" for s, size, maxw in checks if maxw >= 0 and f4.width(s, size, size >= 14) > maxw]
        bad += cs.problems()
        print("text widths: all fit" if not bad else "problems:\n  " + "\n  ".join(bad))


if __name__ == "__main__":
    main()
