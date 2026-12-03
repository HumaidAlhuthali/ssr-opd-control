#!/usr/bin/env python3
"""FIG 2 (distillation results) for the NeurIPS poster: three charts that replace Section 2's results table.

    python docs/poster/make_fig2_distill_svg.py --out docs/poster/fig2-distill.svg [--fonts DIR]

574 x 728 poster units: Section 2's table plus its FIG 2 slot. Layout follows the example poster:
  - each chart has a bold claim title, a muted setup line, the plot and a one-sentence takeaway;
  - the colours follow our poster;
  - colour encodes the teacher-data pool: navy = full demonstrations, gold = demos + single-step
    corrections, grey = corrections only.

Every number is a real native LIBERO Object1 result for the 2.2B student. Sources:
  (a) Losses.
      - Same 32 demonstration states, N = 40 (starts 10-49): docs/orcd-final-results-summary.md Table 1A.
      - Same corrections pool and teacher calls, N = 20 (starts 10-29): Job 5 / R3, Table 1B.
  (b) Data. Table 1A (demos32 vs opd32 at 32 states, N = 40), plus:
      - R5 no_replay (corrections only, N = 20);
      - Job 9 anchor4x and Job 7 trust-region (other recipes, marked †).
  (c) Budgets. docs/assets/multi-budget-opd/README.md (Phase 3): 18 -> 32 -> 53 states, starts 30-49,
      N = 20, seed 7, fresh fit per budget. Every 2.2B arm is shown. At 18 states both branches are the
      same warm start.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fig4_scheduler_svg as f4  # noqa: E402
from make_fig1_svg import EM, GOLD, MUTED, NAVY, WHITE, checks, out, rect, run, text  # noqa: E402

W, H = 574, 728
GREY, LIGHT_GOLD, GRID, DARK_GOLD = "#8C979C", "#EFD58A", "#E2DDD2", "#B07E00"
POOL = {"demo": NAVY, "mixed": GOLD, "mixed2": LIGHT_GOLD, "corr": GREY}

# ---- bar geometry shared by (a) and (b)
LX, BX, BW, XMAX = 214, 220, 268, 80          # label right edge, bar origin, bar span, axis max (%)
ROW, BAR = 17, 11


def bx(p: float) -> float:
    return round(BX + p / XMAX * BW, 1)


def line(x1, y1, x2, y2, color, sw=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d}/>')


def hbar(y, value, color):
    """Horizontal bar from the axis with a 2-unit rounded data end."""
    x1, r = bx(value), 2
    if value <= 0:
        line(BX, y, BX, y + BAR, color, sw=2)
        return
    out.append(f'<path d="M{BX} {y} H{x1 - r} Q{x1} {y} {x1} {y + r} V{y + BAR - r} Q{x1} {y + BAR} {x1 - r} '
               f'{y + BAR} H{BX} Z" fill="{color}"/>')


def title_block(y, title, sub):
    text(10, y + 15, title, size=14.5, weight=700, maxw=W - 20)
    text(10, y + 31, sub, size=11, fill=MUTED, maxw=W - 20)


def bar_chart(y, rows, takeaway):
    """rows: ('head', text) or (label, value %, base %, pool, seeds). Returns the y below the takeaway."""
    # pass 1: recessive grid, only behind bar rows (so group headings stay clear)
    yy = y
    for r in rows:
        if r[0] == "head":
            yy += 14
            continue
        for p in range(20, XMAX + 1, 20):
            line(bx(p), yy - 3, bx(p), yy + ROW - 3, GRID)
        yy += ROW
    # pass 2: marks and labels
    for r in rows:
        if r[0] == "head":
            text(10, y + 11, r[1], size=10.5, weight=700, fill=MUTED, maxw=W - 20)
            y += 14
            continue
        label, v, base, pool, seeds = r
        line(BX, y - 3, BX, y + ROW - 3, MUTED, sw=1.2)
        text(LX, y + BAR - 1.5, label, size=11.5, anchor="end", maxw=LX - 10)
        hbar(y, v, POOL[pool])
        if seeds:
            line(bx(v), y + BAR / 2, bx(max(seeds)), y + BAR / 2, NAVY, sw=1.2)
        for s in seeds:
            out.append(f'<circle cx="{bx(s)}" cy="{y + BAR / 2}" r="2.6" fill="{WHITE}" stroke="{NAVY}" '
                       f'stroke-width="1.2"/>')
        line(bx(base), y - 3, bx(base), y + BAR + 3, NAVY, sw=1.3, dash="2 2")
        d = round(v - base, 1)
        dtxt = ("+" if d > 0 else "−" if d < 0 else "±") + f"{abs(d):g} pp"
        runs = [run(f"{v:g}%", weight=700), run(EM[:1] + dtxt, fill=MUTED, size=10.5)]
        lw = f4.width(f"{v:g}%", 11.5, True) + f4.width(" " + dtxt, 10.5, False)
        xe = max(bx(v), max((bx(s) for s in seeds), default=0)) + 7
        if xe - 4 <= bx(base) <= xe + lw + 16:             # label would sit on the warm-start tick
            xe = bx(base) + 6
        text(xe, y + BAR - 1.5, runs, size=11.5, maxw=W - 6 - xe)
        y += ROW
    for p in range(0, XMAX + 1, 20):
        text(bx(p), y + 9, f"{p}%", size=10, fill=MUTED, anchor="middle")
    y -= 3
    return f4.wrapped(10, y + 31, takeaway, maxw=W - 20, size=12, lh=14.5) - 14.5 + 8


def build() -> str:
    # ---------- shared legend
    y = 0
    title_block(y, "(a) Loss: only two-draw NLL beats its warm start",
                "Native success of the 2.2B student on held-out starts; the dashed tick on each bar is its warm start.")
    lx, ly = 10, y + 44
    for name, col in (("full demonstrations", NAVY), ("demos + single-step corrections", GOLD),
                      ("corrections only", GREY)):
        rect(lx, ly, 10, 10, fill=col, stroke="none", sw=0)
        text(lx + 14, ly + 9, name, size=11, fill=MUTED)
        lx += 14 + f4.width(name, 11, False) + 16
    line(lx + 4, ly - 2, lx + 4, ly + 12, NAVY, sw=1.3, dash="2 2")
    text(lx + 10, ly + 9, "warm start", size=11, fill=MUTED)
    out.append(f'<circle cx="{lx + 84}" cy="{ly + 5}" r="2.6" fill="{WHITE}" stroke="{NAVY}" stroke-width="1.2"/>')
    text(lx + 90, ly + 9, "seed", size=11, fill=MUTED)

    # ---------- (a) losses
    y = bar_chart(y + 62, [
        ("head", "Same 32 demonstration states · N = 40"),
        ("MSE (DAgger-style)", 27.5, 22.5, "demo", []),
        ("Two-draw NLL · 3 seeds", 64.2, 25, "demo", [55, 67.5, 70]),
        ("head", "Same corrections pool, from the warm start · N = 20"),
        ("MSE · 10 teacher calls", 0, 25, "mixed", []),
        ("One-draw NLL · 10 calls", 5, 25, "mixed", []),
        ("Two-draw NLL · 5 states, 10 calls", 35, 25, "mixed", []),
        ("Two-draw NLL · 10 states, 20 calls", 5, 25, "mixed", []),
    ], "On the same demonstrations, two-draw NLL adds 39 points and MSE adds 5. At 10 teacher calls, two draws "
       "on 5 states beat one draw on 10 (35% vs 5%, p = 0.03), though that arm also had fewer corrected states.")

    # ---------- (b) teacher data
    y += 6
    title_block(y, "(b) Teacher data: full demonstrations beat every mix",
                "2.2B, two-draw NLL, 32 states, N = 40 unless noted. † Separate runs with other recipes.")
    y = bar_chart(y + 40, [
        ("Full demonstrations · 3 seeds", 64.2, 25, "demo", [55, 67.5, 70]),
        ("18 demos + 14 corrections", 17.5, 25, "mixed", []),
        ("Same pool, demos weighted 4× †", 37.5, 25, "mixed2", []),
        ("Demos + corrections, trust-region †", 55, 25, "mixed2", []),
        ("Corrections only, no replay · N = 20 †", 0, 25, "corr", []),
    ], "At equal state counts, full demonstrations lead (64%); mixing in single-step corrections costs 9–47 "
       "points and corrections alone collapse to 0%. A matched corrections re-test (3 seeds) is in progress.")

    # ---------- (c) sample efficiency
    y += 6
    title_block(y, "(c) Sample efficiency: success vs teacher-labeled states",
                "2.2B, starts 30–49 (N = 20), one seed, fresh fit at each budget. Every arm is shown.")
    PX0, PX1, PY0, PY1 = 46, 330, y + 62, y + 192         # plot box
    xs = lambda s: round(PX0 + 14 + (s - 18) / (53 - 18) * (PX1 - PX0 - 28), 1)
    ys = lambda p: round(PY1 - p / 100 * (PY1 - PY0), 1)
    ly = y + 48                                            # line legend
    for i, (name, dash, mark) in enumerate((("two-draw NLL", None, "o"), ("MSE", "5 3", "s"))):
        x = 10 + i * 120
        line(x, ly, x + 26, ly, NAVY, sw=2, dash=dash)
        _marker(x + 13, ly, mark, NAVY)
        text(x + 32, ly + 4, name, size=11, fill=MUTED)
    text(250, ly + 4, "hollow = warm start, shared by both pools", size=11, fill=MUTED)
    for p in (0, 25, 50, 75, 100):
        line(PX0, ys(p), PX1, ys(p), GRID if p else MUTED, sw=1 if p else 1.2)
        text(PX0 - 5, ys(p) + 3.5, f"{p}%", size=10, fill=MUTED, anchor="end")
    for s, demos in ((18, 2), (32, 3), (53, 4)):
        text(xs(s), PY1 + 13, str(s), size=10.5, fill=NAVY, anchor="middle")
        text(xs(s), PY1 + 25, f"({demos} demos)", size=10, fill=MUTED, anchor="middle")
    text((PX0 + PX1) / 2, PY1 + 39, "teacher-labeled states", size=10.5, fill=MUTED, anchor="middle")
    series = [("demo", "o", None, [25, 80, 15]), ("demo", "s", "5 3", [15, 20, 10]),
              ("mixed", "o", None, [25, 10, 10]), ("mixed", "s", "5 3", [15, 0, 5])]
    for pool, mark, dash, v in series:
        pts = list(zip((18, 32, 53), v))
        d = " ".join(f"{'M' if i == 0 else 'L'}{xs(s)} {ys(p)}" for i, (s, p) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{POOL[pool]}" stroke-width="2"'
                   + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
        for s, p in pts[1:]:
            _marker(xs(s), ys(p), mark, POOL[pool])
    for p, mark in ((25, "o"), (15, "s")):                 # the shared warm starts
        _marker(xs(18), ys(p), mark, NAVY, hollow=True)
    out.append(f'<circle cx="{xs(32)}" cy="{ys(80)}" r="8" fill="none" stroke="{NAVY}" stroke-width="1.2"/>')
    text(xs(32) + 12, ys(80) + 4, "80% peak", size=11, weight=700)

    # peak table
    tx, ty = 350, y + 70
    text(tx, ty, "Peak success (states needed)", size=11.5, weight=700)
    rows = [("demo", None, "o", "Demos, two-draw NLL", "80% at 32"),
            ("demo", "5 3", "s", "Demos, MSE", "20% at 32"),
            ("mixed", None, "o", "Mix, two-draw NLL", "no gain (25% at 18)"),
            ("mixed", "5 3", "s", "Mix, MSE", "no gain (15% at 18)")]
    for i, (pool, dash, mark, name, val) in enumerate(rows):
        yy = ty + 20 + i * 30
        line(tx, yy - 4, tx + 18, yy - 4, POOL[pool], sw=2, dash=dash)
        _marker(tx + 9, yy - 4, mark, POOL[pool])
        text(tx + 24, yy, name, size=11, fill=MUTED, maxw=W - tx - 34)
        text(tx + 24, yy + 13, val, size=11.5, weight=700, maxw=W - tx - 34)
    yt = f4.wrapped(10, PY1 + 58, "Only demonstrations with two-draw NLL improve with more labels: one extra "
                    "demonstration (14 states) lifts success from 25% to 80%. The 53-state pool adds a fumbled "
                    "demonstration (22.5% once cleaned, N = 40). The 500M student gains at most one start in any arm.",
                    maxw=W - 20, size=12, lh=14.5)
    if yt - 14.5 + 4 > H:
        checks.append((f"FIG 2 content ends at y={yt - 14.5 + 4:.0f}, past {H}", 1.0, -1))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            + "\n".join(out) + "\n</svg>\n")


def _marker(x, y, kind, color, hollow=False):
    fill = WHITE if hollow else color
    if kind == "o":
        out.append(f'<circle cx="{x}" cy="{y}" r="3.6" fill="{fill}" stroke="{color}" stroke-width="1.5"/>')
    else:
        out.append(f'<rect x="{x - 3.3}" y="{y - 3.3}" width="6.6" height="6.6" fill="{fill}" stroke="{color}" '
                   f'stroke-width="1.5"/>')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/poster/fig2-distill.svg")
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
