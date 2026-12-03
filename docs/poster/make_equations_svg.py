#!/usr/bin/env python3
"""Display equations for the poster's equation boxes (sections 2-4), in the example poster's style.

    .venv/bin/python docs/poster/make_equations_svg.py --fonts DIR [--outdir docs/poster/equations]

Style (after the example poster, docs: ~/Downloads/poster (1).pdf): its math sets variables in Computer Modern
math italic (CMMI12) and symbols in CMSY10, with digits, brackets and words in Source Sans 3. Figma has no
Computer Modern, so variables use STIX Two Text Italic and symbols (− | ‖ ≈ ∼ < Σ ⁄ …) STIX Two Math; digits,
brackets, = + and words stay Source Sans 3. Centred, with labelled underbraces in muted Source Sans 3. Every glyph run is its own <text> element, because Figma's SVG
import gives a whole text layer the style of its first run.

At most two equations per box:
  S2  two-draw forward-KL loss on student-visited states; the student's action density
  S3  Laplace uncertainty u(x)
  S4  deadline-safe admission; front-loaded learning-budget cap
Width 556 = the 588-wide box minus its 16 + 16 padding.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

NAVY, MUTED = "#14242B", "#5B676D"
W = 556
SIZE, SMALL, LAB = 20.0, 14.0, 11.5      # main glyphs, sub/superscripts, brace labels
SUB_DY, SUP_DY = 4.5, -8.0
SANS, MATH, MITAL = "Source Sans 3", "STIX Two Math", "STIX Two Text"
SYMBOLS = set("−|‖≈∼<≤≥×·∈⁄Σ")             # CMSY-style symbols -> STIX Two Math

_fonts = {}                              # key -> (cmap, upm, hmtx)


def load(dirp: Path) -> None:
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    for key, fn in (("r", "SourceSans3.ttf"), ("i", "STIXTwoText-Italic.ttf"), ("s", "STIXTwoMath.ttf")):
        f = TTFont(dirp / fn)
        cmap, upm = f.getBestCmap(), f["head"].unitsPerEm
        if "fvar" in f:
            f = instantiateVariableFont(f, {"wght": 400})
        _fonts[key] = (cmap, upm, f["hmtx"])


def has(key, ch):
    return ord(ch) in _fonts[key][0]


def adv(key, s, size):
    cmap, upm, hmtx = _fonts[key]
    return sum(hmtx[cmap[ord(c)]][0] for c in s) * size / upm


# ---------------------------------------------------------------- tiny math DSL
def R(s): return ("run", "r", s)
def I(s): return ("run", "i", s)
def sub(*t): return ("sub", list(t))
def sup(*t): return ("sup", list(t))
def subsup(b, p): return ("subsup", list(b), list(p))
def brace(label, *t): return ("brace", label, list(t))
def gap(em): return ("gap", em)


class Layout:
    def __init__(self):
        self.glyphs = []                 # (x, baseline, size, key, text)
        self.braces = []                 # (x0, x1, label)

    def runs(self, key, s, x, y, size):
        """Emit s split at spaces and by glyph coverage (fallback to STIX); returns the new x."""
        seg, segkey = "", None
        def flush(x):
            if seg:
                self.glyphs.append((x - adv(segkey, seg, size), y, size, segkey, seg))
            return x
        for ch in s:
            if ch == " ":
                x = flush(x)
                seg, segkey = "", None
                x += 0.26 * size
                continue
            k = "s" if (key == "r" and ch in SYMBOLS) else key if has(key, ch) else "s"
            if segkey not in (None, k):
                x = flush(x)
                seg = ""
            segkey = k
            seg += ch
            x += adv(k, ch, size)
        return flush(x)

    def items(self, toks, x, y, size, small):
        for t in toks:
            kind = t[0]
            if kind == "run":
                x = self.runs(t[1], t[2], x, y, size)
            elif kind == "gap":
                x += t[1] * size
            elif kind in ("sub", "sup"):
                dy = SUB_DY if kind == "sub" else SUP_DY
                x = self.items(t[1], x + 0.5, y + dy, small, small * 0.8) + 0.5
            elif kind == "subsup":
                xb = self.items(t[1], x + 0.5, y + SUB_DY, small, small * 0.8)
                xp = self.items(t[2], x + 0.5, y + SUP_DY, small, small * 0.8)
                x = max(xb, xp) + 0.5
            elif kind == "brace":
                x0 = x
                x = self.items(t[2], x, y, size, small)
                self.braces.append((x0, x, t[1]))
        return x


def brace_path(x0, x1, y, h=6.0):
    xm, r = (x0 + x1) / 2, min(5.0, (x1 - x0) / 4)
    f = lambda v: f"{v:.1f}"
    return (f'<path d="M{f(x0)} {f(y)} Q{f(x0)} {f(y + h / 2)} {f(x0 + r)} {f(y + h / 2)} H{f(xm - r)} '
            f'Q{f(xm)} {f(y + h / 2)} {f(xm)} {f(y + h)} Q{f(xm)} {f(y + h / 2)} {f(xm + r)} {f(y + h / 2)} '
            f'H{f(x1 - r)} Q{f(x1)} {f(y + h / 2)} {f(x1)} {f(y)}" fill="none" stroke="{MUTED}" stroke-width="1"/>')


def render(toks) -> tuple[str, int, int, list, dict]:
    lay = Layout()
    width = lay.items(toks, 0.0, 0.0, SIZE, SMALL)
    off = (W - width) / 2
    top = min(y - (0.80 if s == SIZE else 0.74) * s for _, y, s, _, _ in lay.glyphs)
    low = max(y + 0.24 * s for _, y, s, _, _ in lay.glyphs)
    # brace labels: centred under each brace, pushed apart if they collide, kept inside the box
    labs = []
    for x0, x1, lab in lay.braces:
        w = adv("r", lab, LAB)
        labs.append([off + (x0 + x1) / 2 - w / 2, w, lab])
    for _ in range(50):
        moved = False
        labs.sort(key=lambda l: l[0])
        for a, b in zip(labs, labs[1:]):
            over = a[0] + a[1] + 14 - b[0]
            if over > 0.1:
                a[0] -= over / 2
                b[0] += over / 2
                moved = True
        for l in labs:
            l[0] = min(max(l[0], 0), W - l[1])
        if not moved:
            break
    for a, b in zip(labs, labs[1:]):
        assert a[0] + a[1] <= b[0] + 0.5, f"brace labels collide: {a[2]!r} / {b[2]!r}"
    by = low + 2.0
    ly = by + 6.0 + LAB * 0.95
    bottom = (ly + LAB * 0.28) if lay.braces else low
    pad = 2.0
    dy = -top + pad
    H = round(bottom - top + 2 * pad)
    family = {"r": (SANS, "normal"), "i": (MITAL, "italic"), "s": (MATH, "normal")}
    out, styles = [], []
    spec = {"H": H, "t": [], "b": [], "l": []}           # compact form; the Figma script rebuilds the same SVG
    for x, y, s, k, t in lay.glyphs:
        fam, st = family[k]
        out.append(f'<text x="{off + x:.1f}" y="{y + dy:.1f}" font-family="{fam}" font-size="{s:g}" '
                   f'font-weight="400" font-style="{st}" fill="{NAVY}">{escape(t)}</text>')
        styles.append([t, fam, "Italic" if st == "italic" else "Regular", s])
        spec["t"].append([f"{off + x:.1f}", f"{y + dy:.1f}", f"{s:g}", k, t])
    for x0, x1, _ in lay.braces:
        out.append(brace_path(off + x0 + 1, off + x1 - 1, by + dy))
        spec["b"].append([round(off + x0 + 1, 3), round(off + x1 - 1, 3), round(by + dy, 3)])
    for x, w, lab in labs:
        out.append(f'<text x="{x:.1f}" y="{ly + dy:.1f}" font-family="{SANS}" font-size="{LAB:g}" font-weight="400" '
                   f'font-style="normal" fill="{MUTED}">{escape(lab)}</text>')
        styles.append([lab, SANS, "Regular", LAB])
        spec["l"].append([f"{x:.1f}", f"{ly + dy:.1f}", lab])
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
           + "".join(out) + "</svg>")
    spec["len"] = len(svg)
    return svg, round(width), H, styles, spec


th = sub(I("θ"))
EQS = {
    # S2: how the two-draw loss uses KL (forward KL to PEAR on the states the student visits)
    "s2-1": [I("ℒ"), R("("), I("θ"), R(") = "),
             brace("states the student visits (on-policy)", R("𝔼"), sub(I("x"), R(" ∼ "), R("student"))),
             R(" [ "),
             brace("≈ KL(q ‖ p) + const, from PEAR’s two sampled actions a₁, a₂",
                   R("−½ Σ"), sub(I("k"), R("=1,2")), R(" log "), I("p"), th, R("("), I("a"), sub(I("k")),
                   R(" | "), I("x"), R(")")),
             R(" ]")],
    "s2-2": [I("p"), th, R("("), I("a"), R(" | "), I("x"), R(") = "),
             brace("gripper open / close", I("p"), th, R("("), I("g"), R(" | "), I("x"), R(")")),
             R(" "),
             brace("Gaussian mixture over the arm’s motion",
                   R("Σ"), sub(I("m")), R(" "), I("π"), sub(I("m")), R("("), I("x"), R(") 𝒩("), I("a"), R("; "),
                   I("μ"), sub(I("m")), R("("), I("x"), R("), "), I("σ"), subsup([I("m")], [R("2")]), R("("),
                   I("x"), R("))"))],
    # S3: Laplace uncertainty
    "s3-1": [I("u"), R("("), I("x"), R(") = "), I("φ"), R("("), I("x"), R(")"), sup(R("T")), R(" "),
             brace("covariance of the last layer after every label so far (κ: head precision)",
                   R("("), I("λI"), R(" + Σ"), sub(I("i")), R(" "), I("κ"), sub(I("i")), R(" "), I("φ"), sub(I("i")),
                   R(" "), I("φ"), subsup([I("i")], [R("T")]), R(")"), sup(R("−1"))),
             R(" "),
             brace("last hidden layer", I("φ"), R("("), I("x"), R(")"))],
    # S4: admission and budget
    "s4-1": [brace("start + padded runtime of job o + 10 ms margin",
                   I("t"), R(" + "), I("Û"), R("("), I("o"), R(") + "), I("g")),
             R(" < "),
             brace("next live decision", I("t"), sub(R("next")))],
    "s4-2": [R("cap("), I("t"), R(") = "), I("B"), R(" [ "),
             brace("80% usable at once", R("(1 − "), I("ρ"), sub(R("r")), R(")")),
             R(" + "),
             brace("the rest, released linearly", I("ρ"), sub(R("r")), R(" "), I("t"), R(" ⁄ "), I("H")),
             R(" ],   "), I("ρ"), sub(R("r")), R(" = 0.2")],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fonts", required=True, help="directory with SourceSans3.ttf, STIXTwoText-Italic.ttf, STIXTwoMath.ttf")
    ap.add_argument("--outdir", default="docs/poster/equations")
    a = ap.parse_args()
    load(Path(a.fonts))
    od = Path(a.outdir)
    od.mkdir(parents=True, exist_ok=True)
    import json
    meta, specs = {}, {}
    for name, toks in EQS.items():
        svg, w, h, styles, spec = render(toks)
        specs[name] = spec
        (od / f"eq-{name}.svg").write_text(svg + "\n")
        meta[name] = {"w": w, "h": h, "len": len(svg), "styles": styles}
        print(f"eq-{name}.svg  equation width {w} of {W}, height {h}, {len(styles)} text runs")
    (od / "equations.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    (od / "spec.min.json").write_text(json.dumps(specs, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
