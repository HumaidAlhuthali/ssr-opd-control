#!/usr/bin/env python3
"""FIG 4 (compute scheduler) for the NeurIPS poster: when inference runs and when everything else runs.

    python docs/poster/make_fig4_scheduler_svg.py --out docs/poster/fig4-scheduler.svg [--fonts DIR]

Same style and helpers as FIG 1 (make_fig1_svg.py): Source Sans 3, navy / gold / tan.
574 x 430 poster units, the size of the FIG 4 slot in Section 4, so it drops in at 1:1.

(a) One illustrative 0.8 s cycle drawn to scale. Each student decision plans about 14 robot steps at 20 Hz
    (0.7 s), so there is one decision per cycle. A shaded band marks the inference window; a bracket marks
    everything else. Lanes: robot, GPU (decision, model load, training pieces, tests, one test that has to
    wait, the safety margin), CPU (uncertainty, replay buffer, what to ask), teacher (remote, ~69 s replies).
(b) How the scheduler works, in plain full sentences (no p99 / U-hat / t_k notation).
Numbers are measured:
    - decision p99 76.7 ms alone and 91.7 ms with paced training;
    - 1.25 ms per update, 10 updates per training piece;
    - 9 ms model load;
    - PEAR 69 s p50.
Rule parameters are the stress_test.py / edge_scheduler defaults:
    - a job's bound = 1.3 x its p99, plus a 10 ms margin;
    - 45 s of GPU per minute for learning;
    - 5 s pause after a miss.
"""
from __future__ import annotations

import argparse
import re
import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fig1_svg import (CHUNK, EM, GOLD, LINE, MUTED, NAVY, RED, SANS, TAN, WHITE, arrow,  # noqa: E402
                           checks, cross, out, rect, run, text)

W, H = 574, 430
X0, SPAN_MS = 66, 880                      # timeline starts at x=66 and shows 0..880 ms
PX = (W - 12 - X0) / SPAN_MS
HOLD, GUARD_FILL, DARK_GOLD = "#DCE0E2", "#F2D27A", "#B07E00"
ZONE = "#DBD8CD"                           # navy at 10% over the tan panel: the inference window

# one illustrative cycle (ms), measured costs
PERIOD, DEADLINE = 800, 100
DEC = 77                                   # decision p99, alone
SWAP = (78, 87)                            # load an approved model, 9 ms p50
TRAIN0, CHUNK_MS, NCHUNK = 89, 12.5, 23    # 10 updates x 1.25 ms per training piece
GATE_MS, GATE_UB, GUARD = 77, 100, 10      # test step = one decision; bound 1.3 x p99; safety margin
GATES = 4

ROBOT, GPU, CPU, PEAR = (48, 16), (78, 22), (118, 14), (138, 12)   # lane (top, height)
ZONE_Y = (44, 152)
AXIS = 156


def X(ms: float) -> float:
    return round(X0 + ms * PX, 1)


def block(t0, t1, lane, fill, stroke, label=None, lfill=NAVY, lweight=400, lsize=11, dash=None, sw=1.2):
    y, h = lane
    rect(X(t0), y, round(X(t1) - X(t0), 1), h, fill=fill, stroke=stroke, sw=sw, dash=dash)
    if label:
        text(round((X(t0) + X(t1)) / 2, 1), round(y + h / 2 + lsize * 0.34, 1), label, size=lsize,
             weight=lweight, fill=lfill, anchor="middle", maxw=X(t1) - X(t0) - 4)


def vline(x, y1, y2, color, sw=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d}/>')


def hline(x1, x2, y, color, sw=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{color}" stroke-width="{sw}"{d}/>')


# ------------------------------------------------------------------ wrapped rule text with inline markup
_metrics = None


def width(s: str, size: float, bold: bool) -> float:
    if _metrics is None:
        return len(s) * size * (0.53 if bold else 0.5)
    cmap, upm, adv = _metrics
    a = adv[700 if bold else 400]
    return sum(a[cmap[ord(c)]][0] if ord(c) in cmap else upm * 0.5 for c in s) * size / upm


def words(md: str):
    """'**bold** t_{k} x^{T}' -> words, each a list of (text, kind, bold); kind is n | sub | sup."""
    ws, cur, bold = [], [], False
    for tok in re.findall(r"\*\*|_\{[^}]*\}|\^\{[^}]*\}|\s+|[^\s*_^]+|[*_^]", md):
        if tok == "**":
            bold = not bold
        elif tok.isspace():
            if cur:
                ws.append(cur)
            cur = []
        elif tok[:2] in ("_{", "^{"):
            cur.append((tok[2:-1], "sub" if tok[0] == "_" else "sup", bold))
        else:
            cur.append((tok, "n", bold))
    if cur:
        ws.append(cur)
    return ws


def wrapped(x, y, md, maxw, size=12, lh=14.5, fill=NAVY) -> float:
    """Greedy-wrap md at maxw; returns the baseline y after the last line."""
    small = size * 0.7
    wlen = lambda w: sum(width(t, small if k != "n" else size, b) for t, k, b in w)
    lines, cur, cw = [], [], 0.0
    sp = width(" ", size, False)
    for w in words(md):
        ww = wlen(w)
        if cur and cw + sp + ww > maxw:
            lines.append(cur)
            cur, cw = [], 0.0
        cw += (sp if cur else 0) + ww
        cur.append(w)
    lines.append(cur)
    for i, line in enumerate(lines):
        spans, shift = [], 0
        for j, w in enumerate(line):
            for n, (t, k, b) in enumerate(w):
                want = 3 if k == "sub" else -5 if k == "sup" else 0
                attrs = []
                if want != shift:
                    attrs.append(f'dy="{want - shift}"')
                    shift = want
                if k != "n":
                    attrs.append(f'font-size="{small:g}"')
                if b:
                    attrs.append('font-weight="700"')
                lead = " " if (j and n == 0) else ""
                spans.append(f"<tspan {' '.join(attrs)}>{escape(lead + t)}</tspan>" if attrs else escape(lead + t))
        out.append(f'<text x="{x}" y="{round(y + i * lh, 1)}" font-family="{SANS}" font-size="{size}" '
                   f'font-weight="400" fill="{fill}">{"".join(spans)}</text>')
        lw = sum(wlen(w) for w in line) + sp * (len(line) - 1)
        if lw > maxw + 0.5:
            checks.append(("".join(t for w in line for t, _, _ in w), 1.0, -1))   # forces a report
    return y + len(lines) * lh


RULES = [
    "**Inference always comes first.** Each decision plans about 14 small robot motions (0.7 s), so the robot "
    "needs a new one only every 0.8 s. While the student decides, the robot pauses and nothing else may use the "
    "GPU; 99% of decisions finish within 77 ms (92 ms when training runs between decisions), inside the "
    "100 ms limit.",
    "**Everything else runs while the robot moves.** In the remaining ≈ 700 ms the GPU loads a newly approved "
    "model (9 ms), trains in short 12.5 ms pieces, and then runs test steps on candidate models (77 ms each).",
    "**A job starts only if it will finish in time.** Its slowest measured run time, plus 30% and a 10 ms "
    "margin, must end before the next inference; otherwise it waits for the next cycle, like the red test above.",
    "**Two backstops.** Learning may use at most 75% of GPU time (45 s per minute), and one late decision "
    "pauses all learning for 5 s. Inference is never paused.",
    "**Small jobs use the CPU, and the teacher runs elsewhere.** Scoring how unsure the student is, saving "
    "each moment to the replay buffer and choosing what to ask the teacher take milliseconds on the CPU. PEAR "
    "answers from another machine about 69 s later, and its answers simply start the next training round.",
]


def bracket(t0, t1, runs, color):
    x0, x1 = X(t0), X(t1)
    out.append(f'<path d="M{x0} 43 L{x0} 39 L{x1} 39 L{x1} 43" fill="none" stroke="{color}" stroke-width="1.4"/>')
    text(round((x0 + x1) / 2, 1), 35, runs, size=11.5, anchor="middle")


def build() -> str:
    gate_starts = [TRAIN0 + NCHUNK * CHUNK_MS + 2 + i * (GATE_MS + 2) for i in range(GATES)]
    ghost = gate_starts[-1] + GATE_MS + 2
    # the drawing must obey the admission rule it illustrates
    assert all(s + GATE_UB + GUARD < PERIOD for s in gate_starts), "a drawn test would not be admitted"
    assert ghost + GATE_UB + GUARD >= PERIOD, "the 'waits' test would actually be admitted"

    rect(0, 0, W, H, fill=TAN, stroke="none", sw=0)
    text(10, 17, [run("(a) One 0.8-second robot cycle, drawn to scale", weight=700, size=14),
                  run(EM + "2.2B student · one RTX 4090", fill=MUTED, size=11.5)], maxw=W - 20)

    # when inference runs (shaded) and when everything else runs (bracket)
    for t in (0, PERIOD):
        rect(X(t), ZONE_Y[0], round(X(t + DEC) - X(t), 1), ZONE_Y[1] - ZONE_Y[0], fill=ZONE, stroke="none", sw=0)
        bracket(t, t + DEC, [run("Inference", weight=700)], NAVY)
    bracket(DEC + 3, PERIOD - 3, [run("Everything else", weight=700, fill=DARK_GOLD),
                                  run(", only if it ends before the next inference", fill=MUTED)], DARK_GOLD)
    checks.append(("Everything else, only if it ends before the next inference", 11.5, X(PERIOD - 3) - X(DEC + 3)))

    for name, (y, h) in (("Robot", ROBOT), ("GPU", GPU), ("CPU", CPU), ("Teacher", PEAR)):
        text(10, round(y + h / 2 + 4.2, 1), name, size=12, weight=700, maxw=X0 - 12)

    # robot: pauses while the student decides, then carries out the planned motions at 20 Hz
    block(0, DEC, ROBOT, HOLD, "none", "pauses", lfill=MUTED, lsize=10)
    y, h = ROBOT
    rect(X(DEC), y, round(X(PERIOD) - X(DEC), 1), h, fill=WHITE, stroke=LINE, sw=1.2)
    for t in range(DEC + 50, PERIOD, 50):
        vline(X(t), y, y + 3, MUTED, sw=1)          # 20 Hz ticks on the top edge, clear of descenders
    text(round((X(DEC) + X(PERIOD)) / 2, 1), y + 12, "moves: carries out ≈ 14 planned steps (0.7 s at 20 Hz)",
         size=11, fill=NAVY, anchor="middle", maxw=X(PERIOD) - X(DEC) - 8)
    block(PERIOD, SPAN_MS, ROBOT, HOLD, "none", "pauses", lfill=MUTED, lsize=10)

    # GPU: one job at a time
    block(0, DEC, GPU, NAVY, NAVY, "decide", lfill=WHITE, lweight=700)
    block(*SWAP, GPU, WHITE, NAVY)
    text(X(SWAP[0]) - 1, 74, "load approved model, 9 ms", size=10.5, fill=MUTED, maxw=150)
    t1 = TRAIN0 + NCHUNK * CHUNK_MS
    block(TRAIN0, t1, GPU, CHUNK, MUTED, "train")
    y, h = GPU
    for i in range(1, NCHUNK):
        x = X(TRAIN0 + i * CHUNK_MS)
        vline(x, y, y + 3.5, WHITE, sw=1.2)
        vline(x, y + h - 3.5, y + h, WHITE, sw=1.2)
    for s in gate_starts:
        block(s, s + GATE_MS, GPU, WHITE, NAVY, "test")
    block(ghost, ghost + GATE_UB, GPU, "none", RED, dash="4 3", sw=1.5)
    cross(round((X(ghost) + X(ghost + GATE_UB)) / 2, 1), y + h / 2)
    rect(X(PERIOD - GUARD), y, round(X(PERIOD) - X(PERIOD - GUARD), 1), h, fill=GUARD_FILL, stroke="none", sw=0)
    text(X(PERIOD), 74, "10 ms margin", size=10.5, weight=700, fill=DARK_GOLD, anchor="end", maxw=90)
    block(PERIOD, PERIOD + DEC, GPU, NAVY, NAVY, "decide", lfill=WHITE, lweight=700)

    ya = 111
    text(X(0) + 3, ya, "77 ms", size=10.5, fill=MUTED)
    text(X((TRAIN0 + t1) / 2), ya, f"training in {NCHUNK} short pieces", size=10.5, fill=MUTED, anchor="middle",
         maxw=X(t1) - X(0) - 40)
    text(X((gate_starts[0] + gate_starts[-1] + GATE_MS) / 2), ya, "tests of new models", size=10.5,
         fill=MUTED, anchor="middle", maxw=X(gate_starts[-1] + GATE_MS) - X(gate_starts[0]))
    text(X(ghost + GATE_UB / 2), ya, "won't fit: waits", size=10.5, weight=700, fill=RED, anchor="middle",
         maxw=X(ghost + GATE_UB) - X(ghost) + 30)

    # CPU: small jobs, never on the GPU
    for t0, t1_, label, maxw in ((DEC, DEC + 7, "how unsure is the student?", 128),
                                 (330, 342, "save to replay buffer", 116),
                                 (560, 572, "choose what to ask the teacher", 160)):
        block(t0, t1_, CPU, WHITE, MUTED, sw=1.1)
        text(X(t1_) + 4, CPU[0] + 11, label, size=10.5, fill=MUTED, maxw=maxw)

    # teacher: the question leaves after the CPU picks it; the answer is ~86 cycles away
    xr, yp = X(566), PEAR[0] + 6
    vline(xr, CPU[0] + CPU[1], yp, GOLD, sw=1.6, dash="3 3")
    arrow(xr, yp, W - 10, yp, color=GOLD, dash="5 4", sw=1.6, head=7)
    text(xr - 6, yp + 3.8, "question sent to PEAR; answer ≈ 69 s (≈ 86 cycles) later", size=10.5, fill=MUTED,
         anchor="end", maxw=xr - 6 - X0)

    # time axis
    hline(X(0), X(SPAN_MS), AXIS, LINE, sw=1)
    for t in range(0, SPAN_MS + 1, 100):
        lim = t == DEADLINE
        vline(X(t), AXIS, AXIS + (6 if lim else 4), NAVY if lim else MUTED, sw=1.4 if lim else 1)
        lab = "100 ms limit" if lim else f"{t} ms" if t == PERIOD else str(t)
        text(X(t), AXIS + 13, lab, size=10, weight=700 if lim else 400, fill=NAVY if lim else MUTED,
             anchor="middle")

    # (b) how it works
    hline(10, W - 10, 178, LINE, sw=1)
    text(10, 196, "(b) How the scheduler shares the GPU", size=14, weight=700, maxw=W - 20)
    yb = 214
    for i, md in enumerate(RULES, 1):
        text(10, yb, str(i), size=12, weight=700, fill=DARK_GOLD)
        yb = wrapped(24, yb, md, maxw=W - 24 - 10) + 4
    text(10, H - 10, "Result: 99% of decisions finish 8 ms inside the limit while learning gets up to 75% of the GPU.",
         size=12.5, weight=700, maxw=W - 20)
    bottom = yb - 4 - 14.5 + 4          # last baseline + descender
    if bottom > H - 10 - 14:
        checks.append((f"rules (end y={bottom:.0f}) collide with the takeaway line", 1.0, -1))
    print(f"rules end at y={bottom:.0f}; takeaway cap top at y={H - 10 - 9:.0f}")

    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            + "\n".join(out) + "\n</svg>\n")


def main() -> None:
    global _metrics
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/poster/fig4-scheduler.svg")
    ap.add_argument("--fonts", help="directory with SourceSans3.ttf, to wrap and check text with real metrics")
    a = ap.parse_args()
    if a.fonts:
        from fontTools.ttLib import TTFont
        from fontTools.varLib.instancer import instantiateVariableFont
        path = Path(a.fonts) / "SourceSans3.ttf"
        f = TTFont(path)
        adv = {w: instantiateVariableFont(TTFont(path), {"wght": w})["hmtx"] for w in (400, 700)}
        _metrics = (f.getBestCmap(), f["head"].unitsPerEm, adv)
    svg = build()
    Path(a.out).write_text(svg)
    print(f"wrote {a.out} ({W}x{H})")
    if a.fonts:
        cmap = _metrics[0]
        body = re.sub(r"<[^>]+>", "", svg)
        missing = sorted({c for c in body if not c.isspace() and ord(c) not in cmap and ord(c) > 127})
        bad = [s for s, size, maxw in checks if maxw < 0]
        bad += [f"{s!r}" for s, size, maxw in checks if maxw >= 0 and width(s, size, False) > maxw]   # bold runs are stored at 1.06x size
        print("glyphs missing from Source Sans 3: " + ("none" if not missing else " ".join(missing)))
        print("text widths: all fit" if not bad else "problems:\n  " + "\n  ".join(bad))


if __name__ == "__main__":
    main()
