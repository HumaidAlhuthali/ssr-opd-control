#!/usr/bin/env python3
"""Section 5 full-system results: four charts that replace the results cards, one per claim.

    .venv/bin/python docs/poster/make_fig5_results_svg.py --fonts DIR [--out docs/poster/fig5-results.svg]

1220 x 176 poster units, the size of the cards raster it replaces. Styled by chart_style.py. Every live-run
number is read from the RTX 4090 full-system run (docs/full-system-4090-results.md; receipts in
docs/assets/full-system-4090/):

(a) Learning in the loop, seen from the training episodes (the deployed-head scores per round are FIG 6b in
    Section 3, so they are not repeated here): PEAR's share of the round's macro-actions, teacher_macros /
    (teacher_macros + student_macros) = 33.2% -> 13.4%, and PEAR calls by kind (63 + 3 -> 40 + 6).
    live/rounds.jsonl. Round 2 flagged 3 starts for demos, as Round 1 did; --max-demos 2 requested 2
    (live/r2_requests.json: demo_candidates_not_requested = 1).
(b) Timing. p99 decision response and deadline-miss rate per mode; stress/stress_summary.json. Archived-observation
    replay with replayed PEAR latencies. The run plan's pass bar for scheduled (0 misses or <= 0.5%, p99 <= 100 ms,
    docs/full-system-4090.md section 4) was NOT met: 5.1% misses, p99 106.9 ms. The student alone misses 1.9%.
(c) Sample efficiency. Success on 30-49 against teacher-labelled training states. Loop heads: rounds.jsonl.
    Offline arms (Phase 3, team recipe, 400 updates, minibatch 16), docs/orcd-final-results-summary.md:
    warm18 5/20; demos32 seeds 7/11/23: 16, 13, 13; demos53 3; single-step corrections opd32 NLL 2, opd53 NLL 2.
    NOT a matched comparison: the loop heads train 1,600 updates on one seed and were picked by the gate.
(d) Time. live/timeline.jsonl, minutes since r1_start. Round 1 waited 15 min for P3/P4 to free the GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chart_style as cs  # noqa: E402
import make_fig4_scheduler_svg as f4  # noqa: E402
from chart_style import (BLUE, BLUE_L, GRIDC, IDLE, INK, ORANGE, PEACH, PLUM, frame, heading,  # noqa: E402
                         hbar, legend, ln, marker, stext, xtick, ytick)
from make_fig1_svg import MUTED, WHITE, checks, out  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "docs/assets/full-system-4090"
W, H = 1220, 176
EX = 0                                   # extra height over 176, shared out to the plots (set by --height)
G = 16                                   # gap between the four panels
CW = (W - 3 * G) / 4                     # 293 per panel
T, SUB, LAB, TICK, NOTE = 14, 10.5, 10.5, 9.5, 10.5
NOTE_LH = 12.5

OFFLINE_DEMOS = [(32, [16, 13, 13]), (53, [3])]          # 30-49 successes /20 (seeds 7, 11, 23 for demos32)
OFFLINE_CORR = [(32, 2), (53, 2)]


def load():
    rounds = [json.loads(l) for l in (A / "live/rounds.jsonl").read_text().splitlines() if l.strip()]
    tl = {}
    for l in (A / "live/timeline.jsonl").read_text().splitlines():
        if l.strip():
            e = json.loads(l)
            tl[e["event"]] = e["t"]
    stress = {r["mode"]: r for r in json.load(open(A / "stress/stress_summary.json"))}
    return rounds, tl, stress


def frac(s):
    a, b = s.split("/")
    return int(a), int(b)


def notes(x, y, s, maxw):
    """Sans takeaway block; returns the y just below its last line."""
    return f4.wrapped(round(x, 1), y, s, maxw=maxw, size=NOTE, lh=NOTE_LH) - NOTE_LH + 3


def header(x, title, sub):
    heading(x, 14, CW, title, sub, tsize=T, ssize=SUB)


# ------------------------------------------------------------------ (a) learning in the loop
def panel_a(x0, rounds):
    """Who did the work in each round's training episodes (not the deployed-head scores: FIG 6b in S3 has those)."""
    header(x0, "(a) PEAR does less of the work each round", "In-loop training episodes on starts 2–9, per round")
    legend(x0, 45, [(("bar", ORANGE), "student"), (("bar", BLUE), "PEAR demo"), (("bar", PLUM), "PEAR single-step")],
           w=CW)
    lx = x0 + max(cs.swidth(f"Round {r['round']}", LAB) for r in rounds)
    bx0, bx1 = round(lx + 6, 1), x0 + CW
    span = bx1 - bx0
    bar = round(11 + min(EX * 0.08, 7), 1)
    step = round(bar + 3 + EX * 0.06, 1)
    c1 = round(61 + EX * 0.12, 1)
    stext(bx0, c1, "Who chose the robot’s actions", size=TICK + 0.5, weight=700, maxw=span)
    for i, r in enumerate(rounds):                        # share of macro-actions: PEAR (demo turns) vs student
        y = c1 + 4 + i * step
        t, st = r["teacher_macros"], r["student_macros"]
        xs = round(bx0 + span * t / (t + st), 1)
        yt = y + bar / 2 + 3.4
        stext(lx, yt + 0.4, f"Round {r['round']}", size=LAB, anchor="end")
        hbar(bx0, xs, y, bar, BLUE)
        hbar(xs + 1, bx1, y, bar, ORANGE)
        stext(bx0 + 3, yt, f"{t / (t + st):.0%}", size=TICK, weight=700, fill=WHITE, maxw=xs - bx0 - 4)
        stext(bx1 - 3, yt, f"{st / (t + st):.0%}", size=TICK, weight=700, fill=WHITE, anchor="end")
    end1 = c1 + 4 + step + bar
    c2 = round(end1 + 14 + EX * 0.14, 1)
    stext(bx0, c2, "PEAR calls", size=TICK + 0.5, weight=700, maxw=span)
    top_calls = max(r["pear_calls"] for r in rounds)
    xc = lambda v: round(bx0 + v / (top_calls * 2.3) * span, 1)
    for i, r in enumerate(rounds):
        y = c2 + 4 + i * step
        d, c = r["demo_pear_calls"], r["corr_pear_calls"]
        assert d + c == r["pear_calls"]
        yt = y + bar / 2 + 3.6
        stext(lx, yt + 0.2, f"Round {r['round']}", size=LAB, anchor="end")
        hbar(bx0, xc(d), y, bar, BLUE)
        hbar(xc(d) + 1, xc(d + c) + 1, y, bar, PLUM)
        w = stext(xc(d + c) + 5, yt, str(d + c), size=LAB, weight=700)
        stext(xc(d + c) + 5 + w + 4, yt, f"= {d} demo + {c} single-step", size=TICK, fill=MUTED,
              maxw=bx1 - xc(d + c) - 9 - w)
    ln(bx0, c1 + 4, bx0, end1, INK, sw=0.8)
    ln(bx0, c2 + 4, bx0, c2 + 4 + step + bar, INK, sw=0.8)
    s0, s1 = rounds[0]["train_student_successes"], rounds[-1]["train_student_successes"]
    return notes(x0, 152 + EX, f"The student solved {s0} → {s1} of these episodes. PEAR demo requests were capped "
                          f"at 3, then 2.", CW)


# ------------------------------------------------------------------ (b) timing
def panel_b(x0, stress):
    solo, sch = stress["solo"]["decision_response_ms"], stress["scheduled"]["decision_response_ms"]
    header(x0, f"(b) Learning adds only {sch['p99'] - solo['p99']:.0f} ms to decisions",
           "Slowest 1% of decisions (p99), with the share late")
    rows = [("Student alone", "solo", BLUE_L), ("+ learning, scheduled", "scheduled", ORANGE),
            ("+ learning, unscheduled", "unscheduled", BLUE), ("+ learning on the CPU", "unscheduled_cpu", PLUM)]
    lx = x0 + max(cs.swidth(r[0], LAB) for r in rows) + 2
    bx0 = round(lx + 6, 1)
    late_w = 48
    bx1 = x0 + CW - late_w
    xm = lambda ms: round(bx0 + ms / 175 * (bx1 - bx0), 1)
    top, bar = round(49 + EX * 0.1, 1), round(12 + min(EX * 0.06, 5), 1)
    row = round(bar + 7 + EX * 0.16, 1)
    bot = top + row * len(rows) - (row - bar) + 3
    for ms in (50, 150):
        ln(xm(ms), top - 3, xm(ms), bot, GRIDC, sw=0.6)
    for i, (lab, mode, col) in enumerate(rows):
        r = stress[mode]
        y = top + i * row
        p99 = r["decision_response_ms"]["p99"]
        yt = y + bar / 2 + 3.2
        stext(lx, yt, lab, size=LAB, anchor="end", maxw=lx - x0)
        hbar(bx0, xm(p99), y, bar, col)
        stext(bx0 + 4, yt - 0.2, f"{p99:.1f} ms", size=TICK, weight=700, fill=INK if col == BLUE_L else WHITE,
              maxw=xm(100) - bx0 - 8)
        miss = r["miss_fraction"] * 100
        stext(x0 + CW, yt, f"{miss:.1f}% late" if miss < 10 else f"{miss:.0f}% late", size=LAB,
              weight=700 if mode == "scheduled" else 400, anchor="end", maxw=late_w - 4)
    frame(bx0, top - 3, bx1, bot, "tblr", sw=0.7)
    ln(xm(100), top - 6, xm(100), bot, INK, sw=1.0, dash="3 2")
    stext(xm(100), top - 8, "100 ms deadline", size=TICK, weight=700, anchor="middle", maxw=90)
    for ms, lab in ((0, "0"), (50, "50"), (100, "100"), (150, "150 ms")):
        xtick(xm(ms), bot, lab, size=TICK, bold=ms == 100)
    sc, un = stress["scheduled"], stress["unscheduled"]
    return notes(x0, 147 + EX, f"Scheduled learning still finished {sc['rounds_completed']} of the "
                          f"{un['rounds_completed']} rounds unscheduled did; model swaps took "
                          f"{sc['swap_ms']['p50']:.1f} ms. Not zero misses: the student alone is late "
                          f"{stress['solo']['miss_fraction'] * 100:.1f}% of the time.", CW)


# ------------------------------------------------------------------ (c) sample efficiency
def panel_c(x0, rounds):
    header(x0, "(c) Best result with only 24 teacher states", "Successes on starts 30–49 (of 20) vs teacher-labelled states")
    legend(x0, 45, [(("line-o", ORANGE), "our loop"), (("s", BLUE), "PEAR demos only"),
                    (("^", PLUM), "single-step labels only")], w=CW)
    top, base = 56, round(124 + EX * 0.86, 1)
    px0, px1 = x0 + 22, x0 + CW - 2
    X0, X1 = 15, 56
    xs = lambda n: round(px0 + (n - X0) / (X1 - X0) * (px1 - px0), 1)
    yv = lambda v: round(base - v / 20 * (base - top), 1)
    for v in (10, 20):
        ln(px0, yv(v), px1, yv(v), GRIDC, sw=0.6)
    # offline arms first, so the loop draws on top
    for n, vals in OFFLINE_DEMOS:
        offs = [-1.3, 0, 1.3] if len(vals) == 3 else [-0.7]
        for o, v in zip(offs, vals):
            marker(xs(n + o), yv(v), "s", BLUE)
    for n, v in OFFLINE_CORR:
        marker(xs(n + (0.7 if n == 53 else 0)), yv(v), "^", PLUM)
    stext(xs(33.3) + 6, yv(14.5) + 3.3, "32 demos, 3 seeds", size=TICK, fill=MUTED, maxw=90)
    stext(xs(53) - 6, yv(3) - 6, "53 demos", size=TICK, fill=MUTED, anchor="end", maxw=60)
    pts = [(18, 5)] + [(r["pool_states"], frac(r["deployed_30_49"])[0]) for r in rounds]
    out.append('<polyline points="' + " ".join(f"{xs(n)},{yv(v)}" for n, v in pts)
               + f'" fill="none" stroke="{ORANGE}" stroke-width="1.8" stroke-linejoin="round"/>')
    for n, v in pts:
        marker(xs(n), yv(v), "o", ORANGE)
    labs = ["warm start 5", "round 1: 13", "round 2: 17"]
    for (n, v), lab in zip(pts, labs):
        if lab.startswith("warm"):
            stext(xs(n) + 6, yv(v) + 3.3, lab, size=TICK, maxw=70)
        elif lab.startswith("round 2"):
            stext(xs(n) + 6, yv(v) + 2, lab, size=TICK, weight=700, maxw=70)
        else:
            stext(xs(n) + 6, yv(v) + 10, lab, size=TICK, maxw=70)
    frame(px0, top - 3, px1, base, "lb")
    for v in (0, 10, 20):
        ytick(px0, yv(v), str(v), size=TICK)
    for n in (20, 30, 40, 50):
        xtick(xs(n), base, str(n), size=TICK)
    return notes(x0, 151 + EX, "Not matched: loop models train 1,600 steps and are picked by the gate; offline ones 400.", CW)


# ------------------------------------------------------------------ (d) time
def panel_d(x0, rounds, tl):
    t0 = tl["r1_start"]
    m = lambda ev: (tl[ev] - t0) / 60
    end = m("r2_done")
    totals = [10] + [frac(r["deployed_val_10_29"])[0] + frac(r["deployed_30_49"])[0] for r in rounds]
    header(x0, f"(d) 25% → {totals[-1] / 40:.1%} success in {end:.0f} minutes",
           "Minutes since the loop started; ▼ deployed model, successes /40")
    px0, px1 = x0 + 2, x0 + CW - 6
    xs = lambda mins: round(px0 + mins / 80 * (px1 - px0), 1)
    ly, lh = round(66 + EX * 0.3, 1), round(15 + min(EX * 0.1, 8), 1)
    segs = []
    for r in (1, 2):
        segs += [(m(f"r{r}_rollouts"), m(f"r{r}_pear_start"), ORANGE),         # student episodes (+1 s tiering)
                 (m(f"r{r}_pear_start"), m(f"r{r}_pear_done"), BLUE)]
        if r == 1:
            segs.append((m("r1_pear_done"), m("r1_merge"), IDLE))               # waiting for P3/P4 on the GPU
        segs += [(m(f"r{r}_gate_start"), m(f"r{r}_done"), PEACH)]               # gate + 30-49 report episodes
    for a, b, col in segs:
        hbar(xs(a), xs(b), ly, lh, col)
    frame(xs(0), ly, xs(end), ly + lh, "tblr", sw=0.6)
    for r in (1, 2):                                                             # fitting: seconds, a thin tick
        a, b = m(f"r{r}_merge"), m(f"r{r}_gate_start")
        ln(xs((a + b) / 2), ly - 3, xs((a + b) / 2), ly + lh + 3, INK, sw=1.5)
    fit1 = tl["r1_gate_start"] - tl["r1_merge"]
    stext(xs(m("r1_merge")) - 3, ly - 5, f"train: {fit1:.0f} s", size=TICK, anchor="end", maxw=70)
    for mins, tot, anchor in ((0, totals[0], "start"), (m("r1_gate_done"), totals[1], "middle"),
                              (m("r2_gate_done"), totals[2], "end")):
        x = xs(mins)
        marker(x, ly - 6.5, "v", INK, s=3)
        dx = {"start": -3.5, "middle": 0, "end": 3.5}[anchor]
        stext(x + dx, ly - 13, f"{tot}/40", size=LAB, weight=700, anchor=anchor, maxw=40)
    for r, a, b in ((1, 0, m("r1_done")), (2, m("r2_start"), m("r2_done"))):
        yb = ly + lh + 5
        out.append(f'<path d="M{xs(a)} {yb} V{yb + 3} H{xs(b)} V{yb}" fill="none" stroke="{INK}" stroke-width="0.8"/>')
        stext((xs(a) + xs(b)) / 2, yb + 14, f"Round {r} · {b - a:.0f} min", size=TICK + 0.5,
              anchor="middle", maxw=xs(b) - xs(a) + 30)
    legend(x0, round(121 + EX * 0.62, 1), [(("bar", ORANGE), "student episodes"), (("bar", BLUE), "teacher labels")], w=CW)
    legend(x0, round(134 + EX * 0.62, 1), [(("bar", PEACH), "test episodes"), (("bar", IDLE), "waiting on other jobs")], w=CW)
    calls = sum(r["pear_calls"] for r in rounds)
    demo_calls = sum(r["demo_pear_calls"] for r in rounds)
    demos = sum(r["demos_attempted"] for r in rounds)
    ok = sum(r["demos_clean_succeeded"] for r in rounds)
    fail = "all failed" if ok == 0 else f"{demos - ok} failed"
    return notes(x0, 153 + EX, f"{demo_calls} of the {calls} teacher calls went to {demos} full demos that {fail} "
                          f"and were not used.", CW)


def build() -> str:
    out.clear()
    checks.clear()
    cs.schecks.clear()
    rounds, tl, stress = load()
    ends = [panel_a(0, rounds), panel_b(CW + G, stress), panel_c(2 * (CW + G), rounds),
            panel_d(3 * (CW + G), rounds, tl)]
    for i, e in enumerate(ends):
        if e > H:
            checks.append((f"panel {'abcd'[i]} ends at y={e:.0f}, past the figure height {H}", 1.0, -1))
    print("panel bottoms:", [round(e) for e in ends], "of", H)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            + "\n".join(out) + "\n</svg>\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "docs/poster/fig5-results.svg"))
    ap.add_argument("--fonts", help="directory with SourceSans3.ttf and STIXTwoText.ttf, to check text widths")
    ap.add_argument("--height", type=int, default=176, help="figure height; the extra over 176 goes to the plots")
    ap.add_argument("--sans", action="store_true", help="chart text in Source Sans 3 (the poster's other charts) instead of STIX")
    a = ap.parse_args()
    global H, EX
    H, EX = a.height, a.height - 176
    if a.fonts:
        from fontTools.ttLib import TTFont
        from fontTools.varLib.instancer import instantiateVariableFont
        path = Path(a.fonts) / "SourceSans3.ttf"
        f4._metrics = (TTFont(path).getBestCmap(), TTFont(path)["head"].unitsPerEm,
                       {w: instantiateVariableFont(TTFont(path), {"wght": w})["hmtx"] for w in (400, 700)})
        cs.load(a.fonts)
        if a.sans:
            cs.use_sans(a.fonts)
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
