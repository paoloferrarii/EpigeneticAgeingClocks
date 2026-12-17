"""fig_architecture: how the transformer reads a panel and writes the whole universe.

A schematic: it reads no result file. Its numbers (blocks, heads, group size, parameters) are written
here by hand: if config.TRANSFORMER_CONFIG changes, change them too.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from style import GREY, INK, save_figure, use_style

BLUE, GREEN, SAND, PALE = "#0072B2", "#009E73", "#EFE6D5", "#DCDCDC"
N_CELLS = 40                      # cells of a strip: the universe, drawn small
X0, WIDTH = 14, 78
PANEL_CELLS = {2, 3, 9, 14, 15, 21, 27, 28, 33, 38}      # the cells drawn as measured


def fig_architecture(out_dir: Path):
    """The grouped-attention imputer: input strip, encoder, decoder, output strip."""
    use_style()
    fig, ax = plt.subplots(figsize=(3.5, 3.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    cell = WIDTH / N_CELLS

    def strip(y, height, filled, label, note=None, other=GREEN):
        """A row of cells standing for the universe: `filled` are the measured panel CpGs."""
        for i in range(N_CELLS):
            ax.add_patch(Rectangle((X0 + i * cell, y), cell * 0.86, height, lw=0.3,
                                   edgecolor="#FFFFFF",
                                   facecolor=BLUE if i in filled else other))
        ax.text(X0 - 2, y + height / 2, label, fontsize=5.5, ha="right", va="center")
        if note:
            ax.text(X0 + WIDTH, y + height + 1.5, note, fontsize=4.8, ha="right", color=GREY)

    def box(x, y, w, h, text, face, fontsize=5.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
                                    lw=0.6, edgecolor="#B9B9B9", facecolor=face))
        ax.text(x + w / 2, y + h / 2, text, fontsize=fontsize, ha="center", va="center")

    def arrow(y1, y2, x=50):
        ax.add_patch(FancyArrowPatch((x, y1), (x, y2), lw=0.7, color=INK, arrowstyle="-|>",
                                     mutation_scale=5, shrinkA=0, shrinkB=0))

    strip(88, 5, PANEL_CELLS, "input", "485,505 CpGs; blue = measured panel (25-100k)", other=PALE)
    arrow(87, 84)

    box(X0, 50, WIDTH, 33, "", SAND)
    ax.text(50, 79.5, r"Encoder $\times\,3$   (panel CpGs only)", fontsize=6, ha="center")
    box(X0 + 4, 69, WIDTH - 8, 7, "local self-attention inside groups of 128", "#FFFFFF")
    box(X0 + 4, 60, WIDTH - 8, 7, "global attention: group summaries + 5 meta tokens", "#FFFFFF")
    box(X0 + 4, 51, WIDTH - 8, 7, "each CpG cross-attends to the group summaries", "#FFFFFF")
    arrow(68.5, 67.5)
    arrow(59.5, 58.5)
    arrow(49.5, 44)

    strip(36, 5, PANEL_CELLS, "decoder\ninput",
          "green = learned [MASK]; blue = encoder output at panel positions")
    arrow(35, 34)
    box(X0, 25, WIDTH, 8, r"Decoder $\times\,1$  (all 485,505 CpGs) + linear head", SAND, 6)
    arrow(24.5, 20.5)
    strip(14, 5, set(range(N_CELLS)), "output", r"one $z$-score per CpG $\rightarrow$ beta")

    ax.text(50, 7.5, "Loss: squared error in $z$-space on measured CpGs outside the panel",
            fontsize=5.5, ha="center", color=INK)
    ax.text(50, 2.5, r"$d{=}16$, 2 heads $\rightarrow$ 7.8 M parameters, dominated by "
                     r"the per-CpG embedding table", fontsize=4.8, ha="center", color=GREY)
    ax.set_title("Grouped-attention imputer", fontsize=7.5, y=1.0)
    return save_figure(fig, "fig_architecture", out_dir)
