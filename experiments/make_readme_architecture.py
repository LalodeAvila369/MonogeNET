"""Draw the architecture figure for the README (docs/images/architecture.png).

The thumbnails are real outputs of ``MonogenicFrontEnd`` on a BreastMNIST test image
(needs ``~/.medmnist/breastmnist_224.npz``; falls back to a synthetic image).
Run from the repository root:  python experiments/make_readme_architecture.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from monogenet.layers import MonogenicFrontEnd

OUT = Path("docs/images/architecture.png")

# Colours (shared by the legend and the diagrams)
C_BANK, C_RIESZ, C_FEAT = "#2a9d8f", "#f2c230", "#70ad47"
C_CONV, C_BN, C_ARROW = "#4472c4", "#e8833a", "#5a9e4b"
C_BOX, C_BOX_EDGE, C_FRAME = "#efefef", "#9a9a9a", "#6f94d0"


def sample_image() -> np.ndarray:
    try:
        from monogenet.data import MedMNISTDataset

        return MedMNISTDataset("breastmnist", "test", 224)[3][0][0].numpy()
    except Exception:  # no dataset on this machine: synthetic fallback
        yy, xx = np.mgrid[:224, :224]
        return np.exp(-((xx - 112) ** 2 + (yy - 120) ** 2) / 900.0) + 0.05 * np.random.default_rng(0).random((224, 224))


def front_end_maps(img: np.ndarray, scale: int = 1) -> dict[str, np.ndarray]:
    torch.manual_seed(0)
    layer = MonogenicFrontEnd((4.0, 8.0, 16.0)).eval()
    with torch.no_grad():
        out = layer(torch.from_numpy(img)[None, None])[0]
    return {name: out[scale * 4 + k].numpy() for k, name in enumerate(("energy", "phase", "ps", "pa"))}


# ---------------------------------------------------------------- drawing helpers


def box(ax, x, y, w, h, fc=C_BOX, ec=C_BOX_EDGE, lw=1.0, r=0.6, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def label(ax, x, y, s, size=8, color="#222", ha="center", va="center", weight="normal", z=5):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, linespacing=1.15)


def arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.3, ms=9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=4,
                                 shrinkA=0, shrinkB=0))


def thumb(ax, img, x, y, w, h, cmap="gray", vmin=None, vmax=None):
    ax.imshow(img, cmap=cmap, extent=(x, x + w, y, y + h), vmin=vmin, vmax=vmax, zorder=3, interpolation="bilinear")
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#555", lw=0.6, zorder=4))


def chip(ax, x, y, w, h, color, text="", size=7, tc="white"):
    """Small coloured rounded box with centred text."""
    box(ax, x, y, w, h, fc=color, ec="none", r=0.35, z=3)
    if text:
        label(ax, x + w / 2, y + h / 2, text, size=size, color=tc, weight="bold")


def bn_bar(ax, x, y, h=2.4):
    ax.add_patch(Rectangle((x, y), 0.45, h, fc=C_BN, ec="none", zorder=3))
    ax.add_patch(Rectangle((x + 0.75, y), 0.45, h, fc=C_BN, ec="none", zorder=3))


def concat_circle(ax, x, y, r=0.9):
    ax.add_patch(Circle((x, y), r, fc="#dbe4f3", ec="#7a8fb5", lw=0.8, zorder=3))
    for dx in (-0.25, 0.25):
        ax.add_patch(Rectangle((x + dx - 0.1, y - 0.45), 0.2, 0.9, fc="#5a6f98", ec="none", zorder=4))


def flow(ax, x0, y0, steps, h=3.0, gap=1.2, size=7.2):
    """Left-to-right row of chips joined by arrows. Returns the x where the row ends."""
    x = x0
    for k, (text, color, tc, w) in enumerate(steps):
        if text == "o":  # concatenation circle
            concat_circle(ax, x + w / 2, y0 + h / 2, r=w / 2)
        else:
            chip(ax, x, y0, w, h, color, text, size=size, tc=tc)
        x += w
        if k < len(steps) - 1:
            arrow(ax, x + 0.1, y0 + h / 2, x + gap - 0.1, y0 + h / 2, lw=1.0, ms=7)
            x += gap
    return x


# ---------------------------------------------------------------- figure


def main() -> None:
    img = sample_image()
    maps = front_end_maps(img)
    fig, ax = plt.subplots(figsize=(14, 9.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---- legend -----------------------------------------------------------------
    box(ax, 0.5, 60.8, 99, 4.7, fc="white", ec="#c8c8c8")
    items = [
        (C_BANK, "Learnable log-Gabor bank"),
        (C_RIESZ, "Riesz transform"),
        (C_FEAT, "Phase features (PS, PA, ...)"),
        (C_CONV, "Convolution"),
        (None, "Batch norm"),
        ("#cfd8e8", "Concatenation"),
    ]
    xs = [2.0, 20.5, 34.5, 53.5, 66.5, 78.5]
    for (c, t), x in zip(items, xs):
        if c is None:
            bn_bar(ax, x, 61.9)
        else:
            chip(ax, x, 62.0, 1.8, 2.2, c)
        label(ax, x + 2.7, 63.1, t, size=8.5, ha="left")

    # ---- A: MonogenicResNet18 -----------------------------------------------------
    label(ax, 1.0, 58.4, "A   MonogenicResNet18", size=11, ha="left", weight="bold")
    ya = 41.5
    thumb(ax, img, 1.0, ya + 1.5, 10.5, 10.5)
    label(ax, 6.25, ya - 0.5, "image  1×224×224", size=7.5)
    arrow(ax, 12.0, ya + 6.75, 14.5, ya + 6.75)

    box(ax, 14.5, ya - 2.5, 33.0, 15.7)
    label(ax, 31.0, ya + 11.4, "MonogenicFrontEnd  (S = 3 scales, 4·S channels)", size=8.5, weight="bold")
    label(ax, 31.0, ya + 9.0, "per scale: [energy, phase, PS, PA]   (λ = 4, 8, 16 px; scale 2 shown)", size=7.0, color="#444")
    for name, key, cmap, tx in [("energy", "energy", "magma", 16.2), ("phase", "phase", "viridis", 24.0),
                                ("PS", "ps", "gray", 31.8), ("PA", "pa", "gray", 39.6)]:
        for d in (1.2, 0.6):  # stack of scales behind the shown one
            ax.add_patch(Rectangle((tx + d, ya + 0.6 + d), 6.2, 6.2, fc="#dcdcdc", ec="#777", lw=0.5, zorder=2))
        m = maps[key]
        vmax = float(np.percentile(m, 99.5)) or None
        thumb(ax, m, tx, ya + 0.6, 6.2, 6.2, cmap=cmap, vmin=float(m.min()), vmax=vmax)
        label(ax, tx + 3.6, ya - 1.2, name, size=8)
    arrow(ax, 47.8, ya + 6.75, 50.2, ya + 6.75)
    bn_bar(ax, 50.4, ya + 5.5)
    arrow(ax, 52.2, ya + 6.75, 54.0, ya + 6.75)

    x = 54.0
    for i, (wch, hh) in enumerate([("64", 14.5), ("128", 12.5), ("256", 10.5), ("512", 8.5)]):
        yy = ya + 6.75 - hh / 2 - 0.2
        box(ax, x, yy, 7.4, hh)
        for j in range(2):
            chip(ax, x + 0.9 + j * 3.0, yy + hh / 2 - 1.0, 2.2, 3.2, C_CONV)
        label(ax, x + 3.7, yy + hh - 1.2, wch, size=8)
        label(ax, x + 3.7, yy + 1.1, "2 blocks", size=6.5, color="#555")
        if i < 3:
            arrow(ax, x + 7.5, ya + 6.75, x + 8.9, ya + 6.75)
        x += 9.0
    label(ax, 71.5, ya + 15.2, "ResNet-18 backbone", size=8.5, weight="bold")
    arrow(ax, 90.2, ya + 6.75, 91.4, ya + 6.75)
    box(ax, 91.4, ya + 2.2, 7.8, 9.0)
    chip(ax, 92.4, ya + 5.0, 5.8, 2.8, C_CONV, "FC", size=7)
    label(ax, 95.3, ya + 9.6, "GAP", size=7.5)
    label(ax, 95.3, ya + 0.8, "classes", size=7)

    # ---- B: PhaseCNN ---------------------------------------------------------------
    label(ax, 1.0, 35.0, "B   PhaseCNN  (a PhaseBlock replaces every Conv2d)", size=11, ha="left", weight="bold")
    yb = 23.0
    thumb(ax, img, 1.0, yb + 0.5, 8.0, 8.0)
    arrow(ax, 9.6, yb + 4.5, 12.0, yb + 4.5)
    x = 12.0
    for i, wch in enumerate(("16", "32", "64", "128")):
        box(ax, x, yb - 1.0, 17.5, 11.0)
        chip(ax, x + 0.8, yb + 3.2, 6.3, 3.0, C_FEAT, "PhaseBlock", size=6.5)
        bn_bar(ax, x + 8.0, yb + 3.4)
        label(ax, x + 11.9, yb + 4.7, "ReLU", size=6.5, color=C_BN, weight="bold")
        chip(ax, x + 13.6, yb + 3.2, 3.2, 3.0, "#8f8f8f", "↓2", size=7)
        label(ax, x + 8.75, yb + 8.3, f"stage {i + 1}:  C = {wch}", size=8)
        if i == 0:
            label(ax, x + 8.75, yb + 0.4, "(or Conv2d 3×3 in any stage)", size=6.3, color="#555")
        if i < 3:
            arrow(ax, x + 17.6, yb + 4.5, x + 19.0, yb + 4.5)
        x += 19.0
    arrow(ax, 88.2, yb + 4.5, 90.0, yb + 4.5)
    box(ax, 90.0, yb + 0.2, 9.2, 8.6)
    chip(ax, 91.2, yb + 3.2, 6.8, 2.8, C_CONV, "GAP + FC", size=7)
    label(ax, 94.6, yb + 7.4, "classes", size=7)

    # ---- details ---------------------------------------------------------------------
    yd = 2.2
    for x0, w0, title in ((0.8, 49.0, "MonogenicFrontEnd"), (51.4, 47.8, "PhaseBlock  (depthwise filtering, then 1×1 mixing)")):
        ax.add_patch(FancyBboxPatch((x0, yd - 1.2), w0, 18.2, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=C_FRAME, lw=1.2, zorder=1))
        label(ax, x0 + 1.2, yd + 15.0, title, size=9, ha="left", weight="bold")

    fft, gab = ("FFT", "#c9d3e6", "#222", 3.2), ("× G_s", C_BANK, "white", 4.2)
    rz, ifft = ("× H₁, H₂", C_RIESZ, "#222", 5.6), ("IFFT", "#c9d3e6", "#222", 3.6)

    # Front end detail
    py = yd + 9.2
    xe = flow(ax, 2.2, py, [fft, gab, rz, ifft])
    arrow(ax, xe + 0.1, py + 1.5, xe + 1.3, py + 1.5, lw=1.0, ms=7)
    box(ax, xe + 1.4, py - 1.2, 8.8, 5.6, fc="#f7f7f7", ec="#bbb", r=0.4)
    label(ax, xe + 5.8, py + 3.0, "even", size=7.2)
    label(ax, xe + 5.8, py + 1.6, "odd₁, odd₂", size=7.2)
    label(ax, xe + 5.8, py + 0.1, "(per scale)", size=6.2, color="#555")
    label(ax, 4.9, py - 1.6, "learnable\nf₀, σ_onf", size=6.3, color=C_BANK, weight="bold")
    label(ax, 13.9, py - 1.6, "fixed\nRiesz", size=6.3, color="#a07a00", weight="bold")
    label(ax, xe + 11.2, py + 2.3, "A = √(even² + odd₁² + odd₂²)\nφ = atan2(‖odd‖, even)", size=6.4, ha="left", color="#333")
    for i, t in enumerate(("energy  A", "phase  φ", "PS", "PA")):
        chip(ax, 4.2 + i * 11.6, yd + 1.8, 10.2, 3.0, C_FEAT, t, size=7.5)
    arrow(ax, xe + 5.8, py - 1.3, xe + 5.8, yd + 4.9, lw=1.0, ms=7)
    label(ax, 25.0, yd + 0.1, "PS, PA = ⌊±(|even| − ‖odd‖) − T⌋ / (A + ε),   T = softplus(κ)·mean(A)  (learnable gain)", size=6.2, color="#333")

    # PhaseBlock detail: one row
    q0, qy = 52.6, yd + 8.2
    flow(ax, q0, qy, [fft, gab, rz, ifft, ("PS, PA", C_FEAT, "white", 4.8), ("o", None, None, 1.9),
                      ("1×1 conv", C_CONV, "white", 6.4), ("out  C'", "#c9d3e6", "#222", 4.4)], size=6.8)
    label(ax, q0 + 4.8, qy - 1.5, "learnable bank", size=6.3, color=C_BANK, weight="bold")
    label(ax, 80.4, qy - 1.5, "concat  C·S·F", size=6.3, color="#555")
    label(ax, q0, yd + 3.3, "Every input channel c has its own bank (f₀, σ_onf) and gain κ.", size=6.6, ha="left", color="#444")
    label(ax, q0, yd + 1.3, "params:  3·S·C (filtering)  +  C·S·F·C' (mixing)    [S scales, F features]", size=6.6, ha="left", color="#444")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
