#!/usr/bin/env python3
"""FIG 1 (system overview) for the NeurIPS poster, written as an editable SVG in the example poster's style.

    python docs/poster/make_fig1_svg.py --out docs/poster/fig1-system.svg [--fonts DIR]

The figure follows the "Speculate Twice, Verify Once" example poster:
  - a light panel;
  - (a) a row of white boxes with a bold title and grey subtitle, joined by labelled arrows;
  - (b) a small worked example of one control period on the GPU;
  - a bold takeaway line.
Text uses Source Sans 3 (the example's font) and STIX Two Math for the one equation; Figma has both.
Units are poster units: the figure is 1184 wide, the width of the FIG 1 slot in Section 1, so it drops in at 1:1.
With --fonts DIR (holding SourceSans3.ttf, the variable font), every text run is measured and any run wider
than its box is reported. Numbers are the measured values on the poster (R7 timing, PEAR latency, Phase 3-5 results).
"""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

NAVY, GOLD, TAN, MUTED, LINE, WHITE, RED = "#14242B", "#E0A100", "#F1ECDF", "#5B676D", "#B4BBBE", "#FFFFFF", "#B23A2E"
CHUNK = "#E2D6BC"                                  # training-chunk fill, a shade darker than the panel
SANS, MATH = "'Source Sans 3', 'Source Sans Pro', sans-serif", "'STIX Two Math', serif"
W, H = 1184, 384
EM = "\u2003"                                       # em space: survives SVG whitespace collapsing

out: list[str] = []
checks: list[tuple[str, float, float]] = []      # (text, size, max width) checked against real metrics


def run(t, **a):
    return (t, a)


def text(x, y, runs, size=12.5, weight=400, fill=NAVY, anchor="start", family=SANS, italic=False, maxw=None):
    if isinstance(runs, str):
        runs = [run(runs)]
    spans = []
    for t, a in runs:
        attrs = []
        for k, v in a.items():
            k = {"weight": "font-weight", "fill": "fill", "size": "font-size", "family": "font-family",
                 "italic": "font-style", "dy": "dy"}[k]
            v = "italic" if k == "font-style" and v is True else v
            attrs.append(f'{k}="{v}"')
        spans.append(f"<tspan {' '.join(attrs)}>{escape(t)}</tspan>" if attrs else escape(t))
    style = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
               f'fill="{fill}" text-anchor="{anchor}"{style}>{"".join(spans)}</text>')
    if maxw:
        checks.append(("".join(t for t, _ in runs), size * (1.06 if weight >= 600 else 1.0), maxw))


def rect(x, y, w, h, fill=WHITE, stroke=NAVY, sw=1.5, dash=None, rx=0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
               f'stroke-width="{sw}"{d}/>')


def arrow(x1, y1, x2, y2, color=NAVY, dash=None, sw=1.8, head=9):
    import math
    L = math.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    bx, by = x2 - ux * head, y2 - uy * head
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>')
    px, py = -uy * head * 0.5, ux * head * 0.5
    out.append(f'<path d="M{x2} {y2} L{bx + px:.1f} {by + py:.1f} L{bx - px:.1f} {by - py:.1f} Z" fill="{color}"/>')


def check(x, y):
    out.append(f'<path d="M{x - 5} {y} L{x - 1.5} {y + 4} L{x + 6} {y - 5}" fill="none" stroke="{NAVY}" '
               f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')


def cross(x, y):
    out.append(f'<path d="M{x - 4.5} {y - 4.5} L{x + 4.5} {y + 4.5} M{x + 4.5} {y - 4.5} L{x - 4.5} {y + 4.5}" '
               f'stroke="{RED}" stroke-width="2" stroke-linecap="round"/>')


def box(x, y, w, h, title, lines, tag="", stroke=NAVY, dash=None, sw=1.8):
    rect(x, y, w, h, stroke=stroke, dash=dash, sw=sw)
    text(x + 10, y + 21, title, size=15, weight=700, maxw=w - 20 - (24 if tag else 0))
    if tag:
        text(x + w - 10, y + 21, tag, size=12, weight=700, fill=GOLD, anchor="end")
    for k, ln in enumerate(lines):
        if isinstance(ln, dict):                       # equation line
            text(x + 10, y + 40 + 16 * k, ln["runs"], size=14, family=MATH, maxw=w - 20)
        else:
            text(x + 10, y + 39 + 16 * k, ln, size=12.5, fill=MUTED, maxw=w - 20)


def build() -> str:
    rect(0, 0, W, H, fill=TAN, stroke="none", sw=0)

    # ---------- (a) system and loops ----------
    text(16, 26, [run("(a) System and loops", weight=700, size=15),
                  run(EM + "2.2B student on one RTX 4090 · PEAR-27B teacher on a remote GPU", fill=MUTED, size=12.5)])
    text(W - 16, 26, [run("navy", weight=700), run(" = on the RTX 4090" + EM),
                      run("gold dashed", weight=700, fill="#B07E00"), run(" = remote, asynchronous")],
         size=12, fill=MUTED, anchor="end")

    TOP, AH = 42, 82            # top row: acting
    BOT, BH = 178, 58           # bottom row: learning in the background
    box(16, TOP, 150, AH, "Robot / sim", ["LIBERO-Object task 1", "one macro action", "per decision"], stroke=LINE)
    box(246, TOP, 240, AH, "Student policy", ["SmolVLM2-2.2B (frozen) + 1.88M head", "acts every macro action",
                                              "77 ms p99 per decision"])
    box(572, TOP, 270, AH, "Laplace handoff", [
        {"runs": [run("u(x) = φ(x)"), run("T", size=9, dy=-6), run(" S φ(x)", dy=6)]},
        [run("failed and max u > Q"), run("95", size=9, dy=3), run(" → full demonstration", dy=-3)],
        [run("u > Q"), run("88", size=9, dy=3), run(" → single-step corrections", dy=-3)]], tag="§3")
    box(962, TOP, 206, AH, "PEAR-27B teacher", ["remote GPU (H200), async", "69 s p50 per call",
                                                "2 sampled actions per query"], stroke=GOLD, dash="7 5", sw=2)

    box(246, BOT, 240, BH, "Closed-loop gate", ["20 real episodes per candidate"], tag="§3")
    box(526, BOT, 230, BH, "Shadow training", ["two-draw NLL, fresh refit, 1.25 ms/step"], tag="§2")
    box(796, BOT, 214, BH, "Experience buffer", ["≥ 75% demos (weight 2:1) + replay"], tag="§2")

    # arrows: acting row
    arrow(166, 70, 246, 70); text(206, 63, "observation", size=12, anchor="middle")
    arrow(246, 98, 166, 98); text(206, 114, "macro action", size=12, anchor="middle")
    arrow(486, 83, 572, 83); text(529, 76, "every state", size=12, anchor="middle")
    arrow(842, 70, 962, 70, color=GOLD, dash="6 5", sw=2); text(902, 63, "tiered requests", size=12, anchor="middle")
    text(902, 87, "async", size=12, fill=MUTED, anchor="middle")
    # teacher labels come back to the buffer; each label updates the Laplace posterior
    arrow(986, TOP + AH, 986, BOT, color=GOLD, dash="6 5", sw=2)
    text(994, 150, "demonstrations", size=12); text(994, 165, "+ corrections", size=12)
    arrow(819, BOT, 819, TOP + AH)
    text(811, 157, "each label updates S", size=12, anchor="end")
    # learning row, right to left, then the swap back into the student
    arrow(796, BOT + BH / 2, 756, BOT + BH / 2)
    arrow(526, BOT + BH / 2, 486, BOT + BH / 2)
    arrow(366, BOT, 366, TOP + AH)
    text(374, 157, [run("swap in if ≥ 2 more wins of 20", weight=600), run("  (9 ms)", fill=MUTED)], size=12)

    out.append('<g transform="translate(0,-5)">')            # (b) sits 5 units higher
    out.append(f'<line x1="16" y1="252" x2="{W - 16}" y2="252" stroke="{LINE}" stroke-width="1"/>')

    # ---------- (b) one control period on the GPU ----------
    text(16, 276, [run("(b) One control period on the GPU", weight=700, size=15),
                   run(EM + "compute scheduler (§4), not to scale", fill=MUTED, size=12.5)])
    text(16, 304, "GPU", size=12.5, weight=700)
    text(16, 330, "Admitted", size=12.5, weight=700)
    Y, h = 289, 22
    ops = [(86, 100, "decision 77 ms", "fill"), (192, 40, "swap", "line"), (238, 72, "gate step", "line"),
           (316, 46, "train", "tan"), (368, 46, "train", "tan"), (420, 46, "train", "tan"), (472, 46, "train", "tan")]
    for x, w, lab, kind in ops:
        if kind == "fill":
            rect(x, Y, w, h, fill=NAVY, stroke=NAVY)
            text(x + w / 2, Y + 15.5, lab, size=12, weight=700, fill=WHITE, anchor="middle")
        else:
            rect(x, Y, w, h, fill=CHUNK if kind == "tan" else WHITE, stroke=NAVY if kind == "line" else MUTED, sw=1.2)
            text(x + w / 2, Y + 15.5, lab, size=12, anchor="middle")
        if lab.startswith("decision"):
            text(x + w / 2, 330, "always first", size=12, fill=MUTED, anchor="middle")
        else:
            check(x + w / 2, 325)
    text(579, Y + 15.5, "idle", size=12, fill=MUTED, anchor="middle")
    NEXT = 640
    out.append(f'<line x1="{NEXT}" y1="282" x2="{NEXT}" y2="342" stroke="{GOLD}" stroke-width="2" stroke-dasharray="5 4"/>')
    rect(NEXT, Y, 100, h, fill=NAVY, stroke=NAVY)
    text(NEXT + 50, Y + 15.5, "decision", size=12, weight=700, fill=WHITE, anchor="middle")
    rect(598, 316, 84, 20, fill="none", stroke=RED, sw=1.5, dash="4 3")
    text(618, 330, "train", size=12, fill=RED, anchor="middle")
    cross(694, 326)
    text(136, 356, "decision at t", size=12, fill=MUTED, anchor="middle")
    text(NEXT, 356, "next decision", size=12, fill=MUTED, anchor="middle")
    TX = 772
    text(TX, 296, [run("Decisions run first", weight=700), run(" and finish within the 100 ms deadline.")], size=12.5, maxw=W - 16 - TX)
    text(TX, 314, [run("Priority:", weight=700), run(" decision > swap > gate > train.")], size=12.5, maxw=W - 16 - TX)
    text(TX, 332, [run("Any other op runs only if "), run("t + Û + g", family=MATH, size=13.5),
                   run(" ends before the next decision.")], size=12.5, maxw=W - 16 - TX)
    text(TX, 350, [run("This train chunk would cross it, so it "), run("waits", weight=700, fill=RED), run(".")],
         size=12.5, maxw=W - 16 - TX)

    out.append('</g>')

    # ---------- takeaway ----------
    text(16, 374, "Paced on-GPU training moves p99 decision latency from 76.7 to 91.7 ms (deadline 100 ms) for +60 MB; "
                  "the 69 s teacher never blocks a decision.", size=13.5, weight=700, maxw=W - 32)

    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            + "\n".join(out) + "\n</svg>\n")


def measure(fonts: Path) -> list[str]:
    from fontTools.ttLib import TTFont
    f = TTFont(fonts / "SourceSans3.ttf")
    cmap, hmtx, upm = f.getBestCmap(), f["hmtx"], f["head"].unitsPerEm
    bad = []
    for s, size, maxw in checks:
        w = sum(hmtx[cmap[ord(c)]][0] if ord(c) in cmap else upm * 0.5 for c in s) * size / upm
        if w > maxw:
            bad.append(f"  {w:6.1f} > {maxw:6.1f}  {s!r}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/poster/fig1-system.svg")
    ap.add_argument("--fonts", help="directory with SourceSans3.ttf, to check text widths")
    a = ap.parse_args()
    svg = build()
    Path(a.out).write_text(svg)
    print(f"wrote {a.out} ({W}x{H})")
    if a.fonts:
        bad = measure(Path(a.fonts))
        print("text widths: all fit" if not bad else "text wider than its box:\n" + "\n".join(bad))


if __name__ == "__main__":
    main()
