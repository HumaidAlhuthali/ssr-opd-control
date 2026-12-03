#!/usr/bin/env python3
"""Generate a clean, publication-grade LIBERO robot filmstrip hero figure comparing
warm18 (FAIL) vs distilled 2.2B student (SUCCESS) on the exact same held-out Object1 start 30.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

NAVY, GOLD, TAN, MUTED, LINE, WHITE, RED, TEAL = (
    "#14242B", "#E0A100", "#F1ECDF", "#5B676D", "#B4BBBE", "#FFFFFF", "#B23A2E", "#2A6F7B"
)
FRAME_DIR = Path("/Users/surajrdy/.gemini/antigravity/brain/d6edbfb4-1f37-4097-b8dc-5ccc9c203ba7/scratch/robot_frames")
OUT = Path("docs/poster")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Source Sans 3", "Source Sans Pro", "DejaVu Sans", "Arial"],
    "text.color": NAVY,
})

# Crop cleanly to the camera panel (excluding top/bottom dark caption bars and extra bottom table space)
# Original frame: 1024 x 692 -> left half x=0..512, right half x=512..1024, video band y=112..624
# Zoom slightly to y=112..540 to emphasize the Franka Panda, basket, and blue box!
Y0, Y1 = 112, 540
PICKS = [
    ("f02.png", "1. Descend & Grasp", "Misses box by ~2 cm", "Clean grasp on target"),
    ("f03.png", "2. Lift", "Empty gripper rises", "Box lifted cleanly"),
    ("f04.png", "3. Transport", "Empty arm over basket", "Carries box to basket"),
    ("f05.png", "4. Place & Release", "FAIL · Timeout (280 steps)", "SUCCESS · Step 114 ✓"),
]


def load_crop(fname: str, side: str) -> np.ndarray:
    im = Image.open(FRAME_DIR / fname).convert("RGB")
    x0, x1 = (4, 508) if side == "left" else (516, 1020)
    return np.asarray(im.crop((x0, Y0, x1, Y1)))


def main():
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.2), facecolor=TAN)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.83, bottom=0.09, wspace=0.07, hspace=0.26)

    fig.suptitle("Closed-Loop LIBERO-Object Rollout on RTX 4090 (100% Student-Only, 77 ms/decision)",
                 fontsize=14, fontweight="bold", y=0.955, color=NAVY)
    fig.text(0.56, 0.895,
             "Identical held-out start (Object1 start 30) · Task: pick up the cream cheese box and place it in the basket",
             ha="center", fontsize=10, color=MUTED)

    row_meta = [
        ("left",  "Before\n(warm18)", "18 states\n10/40 (25%)", RED,  "FAIL ✗"),
        ("right", "After\nDistillation", "32 states (NLL)\n25.7/40 (64%)", TEAL, "SUCCESS ✓"),
    ]

    for r, (side, rtitle, rsub, col, badge) in enumerate(row_meta):
        # Row label card on the left margin
        y_center = 0.65 if r == 0 else 0.27
        box = FancyBboxPatch((0.012, y_center - 0.145), 0.118, 0.29,
                             boxstyle="round,pad=0.008,rounding_size=0.012",
                             transform=fig.transFigure, facecolor=WHITE, edgecolor=col, linewidth=2.2)
        fig.patches.append(box)
        fig.text(0.071, y_center + 0.065, rtitle, ha="center", va="center",
                 fontsize=11.5, fontweight="bold", color=NAVY)
        fig.text(0.071, y_center - 0.025, rsub, ha="center", va="center",
                 fontsize=9.0, color=MUTED)
        fig.text(0.071, y_center - 0.10, badge, ha="center", va="center",
                 fontsize=9.5, fontweight="bold", color=WHITE,
                 bbox=dict(boxstyle="round,pad=0.28", fc=col, ec="none"))

        for c, (fname, step_title, cap_left, cap_right) in enumerate(PICKS):
            ax = axes[r, c]
            img = load_crop(fname, side)
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(col if c == 3 else LINE)
                sp.set_linewidth(2.6 if c == 3 else 1.2)
            if r == 0:
                ax.set_title(step_title, fontsize=10.5, fontweight="bold", color=NAVY, pad=6)
            cap = cap_left if side == "left" else cap_right
            ax.set_xlabel(cap, fontsize=9.0, fontweight="bold" if c == 3 else "normal",
                          color=col if c == 3 else NAVY, labelpad=4)

    fig.text(0.56, 0.02,
             "Real LIBERO-Object closed-loop rollouts (agent-view camera). Distillation from PEAR-27B demonstrations raises 2.2B student from 10/40 (warm18) → 25.7/40 (3-seed NLL) and live Round 1 closed-loop OPD from 10/40 → 24/40.",
             ha="center", fontsize=8.4, color=MUTED, style="italic")

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig-robot-hero-strip.{ext}", dpi=300, bbox_inches="tight", facecolor=TAN)
    plt.close(fig)
    print("Generated docs/poster/fig-robot-hero-strip.{png,pdf} OK!")


if __name__ == "__main__":
    main()
