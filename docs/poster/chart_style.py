#!/usr/bin/env python3
"""Shared chart style for the poster's data figures (FIG 2, FIG 3 c-e, FIG 4b, FIG 5).

Modelled on the reference results page the user supplied on 2026-12-03 (a matplotlib-paper look):
- Chart text (tick, row and value labels, legends, panel titles) is STIX Two Text, a serif like the example
  poster's plot font (STIXGeneral). Headings, subtitles and takeaways stay Source Sans 3.
- A heading has a hairline rule under it. Panel titles are bold serif, centred over their axes.
- Colour by role: orange family = our system, blue family = baselines and the teacher,
  plum / mauve = failure modes and candidates not deployed.
- Square-ended bars, thin dark spines with short outward ticks, light gridlines behind the data,
  filled markers with distinct shapes, legend rows of sample + label.
Every <text> carries one style, because Figma's SVG import gives a text layer its first run's style.
Validated with the dataviz palette script: CVD and normal-vision separation pass for every set used here;
the two light tints are below 3:1 contrast, so every mark in them is labelled directly.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from make_fig1_svg import MUTED, NAVY, WHITE, out, text

SERIF = "'STIX Two Text', serif"
INK = NAVY
GRIDC = "#E0DCD3"
RULE = "#BEC3C5"
BLUE_L, BLUE = "#86BCE6", "#2F6DB0"
PEACH, ORANGE, DARK_ORANGE = "#EAAA7E", "#D0682A", "#A9501C"
PLUM, MAUVE = "#6B2C53", "#B47AA9"
IDLE = "#E6E2DA"

_m = None                                        # STIX Two Text metrics: (cmap, upm, {weight: hmtx})
schecks: list[tuple[str, float, bool, float]] = []


def load(fonts_dir) -> None:
    global _m
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    p = Path(fonts_dir) / "STIXTwoText.ttf"
    f = TTFont(p)
    _m = (f.getBestCmap(), f["head"].unitsPerEm,
          {w: instantiateVariableFont(TTFont(p), {"wght": w})["hmtx"] for w in (400, 700)})


def use_sans(fonts_dir) -> None:
    """Chart text in Source Sans 3 instead of STIX Two Text (to match the poster's older charts)."""
    global SERIF, _m
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    SERIF = "'Source Sans 3', 'Source Sans Pro', sans-serif"
    p = Path(fonts_dir) / "SourceSans3.ttf"
    f = TTFont(p)
    _m = (f.getBestCmap(), f["head"].unitsPerEm,
          {w: instantiateVariableFont(TTFont(p), {"wght": w})["hmtx"] for w in (400, 700)})


def swidth(s: str, size: float, bold: bool = False) -> float:
    if _m is None:
        return len(s) * size * (0.5 if bold else 0.46)
    cmap, upm, adv = _m
    a = adv[700 if bold else 400]
    return sum(a[cmap[ord(c)]][0] if ord(c) in cmap else upm * 0.5 for c in s) * size / upm


def problems() -> list[str]:
    bad = [f"{s!r} ({swidth(s, size, b):.0f} > {maxw:.0f})" for s, size, b, maxw in schecks
           if swidth(s, size, b) > maxw + 0.3]
    if _m is not None:
        cmap = _m[0]
        miss = sorted({c for s, *_ in schecks for c in s if ord(c) not in cmap and not c.isspace()})
        if miss:
            bad.append("STIX Two Text lacks: " + " ".join(miss))
    return bad


def r1(v: float) -> float:
    return round(v, 1)


def stext(x, y, s, size=10.0, weight=400, fill=INK, anchor="start", maxw=None, italic=False) -> float:
    """One serif text run; returns its width."""
    it = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{r1(x)}" y="{r1(y)}" font-family="{SERIF}" font-size="{size:g}" font-weight="{weight}" '
               f'fill="{fill}" text-anchor="{anchor}"{it}>{escape(s)}</text>')
    schecks.append((s, size, weight >= 600, maxw if maxw is not None else 1e9))
    return swidth(s, size, weight >= 600)


def ln(x1, y1, x2, y2, color=INK, sw=0.8, dash=None) -> None:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{r1(x1)}" y1="{r1(y1)}" x2="{r1(x2)}" y2="{r1(y2)}" stroke="{color}" '
               f'stroke-width="{sw}"{d}/>')


def heading(x, y, w, title, sub=None, tsize=14.5, ssize=11.0) -> float:
    """Sans bold title at baseline y, hairline rule, muted sans subtitle; returns the subtitle baseline."""
    text(r1(x), r1(y), title, size=tsize, weight=700, maxw=w)
    ry = r1(y + 5.5)
    ln(x, ry, x + w, ry, RULE, sw=0.7)
    sy = r1(ry + ssize + 2)
    if sub:
        text(r1(x), sy, sub, size=ssize, fill=MUTED, maxw=w)
    return sy


def frame(x0, y0, x1, y1, sides="lb", color=INK, sw=0.8) -> None:
    if "t" in sides:
        ln(x0, y0, x1, y0, color, sw)
    if "r" in sides:
        ln(x1, y0, x1, y1, color, sw)
    if "l" in sides:
        ln(x0, y0, x0, y1, color, sw)
    if "b" in sides:
        ln(x0, y1, x1, y1, color, sw)


def ytick(x, y, label, size=10.0, bold=False, fill=INK) -> None:
    ln(x - 3, y, x, y)
    stext(x - 5, y + size * 0.33, label, size=size, weight=700 if bold else 400, fill=fill, anchor="end")


def xtick(x, y, label, size=10.0, bold=False, fill=INK, anchor="middle", tick=True) -> None:
    if tick:
        ln(x, y, x, y + 3)
    stext(x, y + 3 + size * 0.95, label, size=size, weight=700 if bold else 400, fill=fill, anchor=anchor)


def hbar(x0, x1, y, h, color) -> None:
    out.append(f'<rect x="{r1(x0)}" y="{r1(y)}" width="{r1(max(x1 - x0, 1.4))}" height="{h:g}" fill="{color}"/>')


def vbar(x, w, ybase, ytop, color) -> None:
    out.append(f'<rect x="{r1(x)}" y="{r1(min(ytop, ybase - 1.4))}" width="{w:g}" '
               f'height="{r1(max(ybase - ytop, 1.4))}" fill="{color}"/>')


def marker(x, y, kind, color, s=3.3, hollow=False) -> None:
    fill, st = (WHITE, f' stroke="{color}" stroke-width="1.3"') if hollow else (color, "")
    x, y = r1(x), r1(y)
    if kind == "o":
        out.append(f'<circle cx="{x}" cy="{y}" r="{s}" fill="{fill}"{st}/>')
    elif kind == "s":
        q = s * 0.9
        out.append(f'<rect x="{r1(x - q)}" y="{r1(y - q)}" width="{r1(2 * q)}" height="{r1(2 * q)}" fill="{fill}"{st}/>')
    elif kind in ("^", "v"):
        k = 1.15 * s
        if kind == "^":
            d = f"M{x} {r1(y - k)} L{r1(x + k)} {r1(y + 0.7 * k)} L{r1(x - k)} {r1(y + 0.7 * k)} Z"
        else:
            d = f"M{x} {r1(y + k)} L{r1(x + k)} {r1(y - 0.7 * k)} L{r1(x - k)} {r1(y - 0.7 * k)} Z"
        out.append(f'<path d="{d}" fill="{fill}"{st}/>')
    elif kind == "D":
        k = 1.2 * s
        out.append(f'<path d="M{x} {r1(y - k)} L{r1(x + k)} {y} L{x} {r1(y + k)} L{r1(x - k)} {y} Z" fill="{fill}"{st}/>')


def sample(x, y, item) -> float:
    """Legend sample at left x, centre y; returns its width. item = (kind, colour[, dash[, hollow]])."""
    kind, color = item[0], item[1]
    dash = item[2] if len(item) > 2 else None
    hollow = item[3] if len(item) > 3 else False
    if kind == "bar":
        out.append(f'<rect x="{r1(x)}" y="{r1(y - 4.5)}" width="9" height="9" fill="{color}"/>')
        return 9
    if kind.startswith("line"):
        ln(x, y, x + 20, y, color, sw=1.6, dash=dash)
        if kind.startswith("line-"):
            marker(x + 10, y, kind[5:], color, hollow=hollow)
        return 20
    if kind == "dash":
        ln(x + 4, y - 6, x + 4, y + 6, INK, sw=1.1, dash=dash or "3 2")
        return 8
    marker(x + 4, y, kind, color, hollow=hollow)
    return 8


def legend(x, y, items, size=10.0, w=None, gap=12.0) -> float:
    """A row of (sample item, label); centred in [x, x + w] when w is given. Returns the row width."""
    widths = []
    for it, lab in items:
        sw = 20 if it[0].startswith("line") else 9 if it[0] == "bar" else 8
        widths.append(sw + 4 + swidth(lab, size))
    total = sum(widths) + gap * (len(items) - 1)
    cx = x + (w - total) / 2 if w else x
    if w and total > w:
        schecks.append((f"legend row at y={y} ({total:.0f} wide)", 1, False, -1))
    for (it, lab), wd in zip(items, widths):
        sw = sample(cx, y - size * 0.33, it)
        stext(cx + sw + 4, y, lab, size=size)
        cx += wd + gap
    return total
