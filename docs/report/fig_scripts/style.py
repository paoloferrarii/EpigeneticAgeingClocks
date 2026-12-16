"""Look shared by every figure of the report: colours, labels and saving.

Colours are a subset of Okabe-Ito, readable with the common colour vision deficiencies. Every
series also carries its own marker, so two series are never told apart by colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                  # no window: the scripts only write files
import matplotlib.pyplot as plt        # noqa: E402

GREY, INK, GRID = "#9A9A9A", "#2B2B2B", "#E3E3E3"
TRUE_COLOUR = "#7A7A7A"                # the true vector, in the clock figures

CLOCKS = ["horvath2013", "hannum", "dnamphenoage"]
CLOCK_LABEL = {"horvath2013": "Horvath", "hannum": "Hannum", "dnamphenoage": "PhenoAge"}

PANELS = ["mi_mrmr_diff_lam2.0", "variance_na20", "svd_qr", "cluster_hybrid_complete"]
PANEL_LABEL = {"mi_mrmr_diff_lam2.0": "mi-mRMR", "variance_na20": "variance",
               "svd_qr": "SVD/QR", "cluster_hybrid_complete": "cluster-hybrid"}
PANEL_COLOUR = {"mi_mrmr_diff_lam2.0": "#0072B2", "variance_na20": "#E69F00",
                "svd_qr": "#009E73", "cluster_hybrid_complete": "#D55E00"}
PANEL_MARKER = {"mi_mrmr_diff_lam2.0": "o", "variance_na20": "s",
                "svd_qr": "^", "cluster_hybrid_complete": "D"}

METHODS = ["meta", "ridge", "mlp", "transformer"]
METHOD_LABEL = {"meta": "Meta", "ridge": "Ridge", "mlp": "MLP (width 16)",
                "transformer": r"Transformer $d{=}16$"}
METHOD_COLOUR = {"meta": "#7A5195", "ridge": "#E69F00", "mlp": "#009E73",
                 "transformer": "#0072B2"}

RC = {
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
    "grid.color": GRID, "grid.linewidth": 0.5, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 1.4,
}


def use_style() -> None:
    """Applies RC to matplotlib. Every figure function calls it."""
    plt.rcParams.update(RC)


def tidy(ax, grid: str = "y") -> None:
    """Removes the top and right frame and puts the grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, alpha=0.9)
    ax.set_axisbelow(True)


def save_figure(fig, name: str, out_dir: Path) -> Path:
    """Writes <out-dir>/<name>.pdf (for the report) and .png (to look at), and closes the figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {out_dir / name}.pdf", flush=True)
    return out_dir / f"{name}.pdf"
