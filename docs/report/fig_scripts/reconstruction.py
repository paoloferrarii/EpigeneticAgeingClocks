"""The reconstruction figure: how the error changes with the number of CpGs in input.

Every model is scored on the CpGs outside its panel, so the targets change with the ranking and
with K. Meta is scored on the same targets: the gain over Meta is the fairer comparison.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data import KS, RESULTS_DIR, read_metrics, result_name
from style import (GREY, METHOD_LABEL, PANEL_COLOUR, PANEL_LABEL, PANEL_MARKER, PANELS,
                   save_figure, tidy, use_style)

METHODS = ["ridge", "mlp", "transformer"]          # one column each; Meta is the reference


def beta_rmse(method: str, panel: str, results_dir: Path) -> np.ndarray:
    """Beta RMSE on the test split at each K of KS, NaN where the result is missing."""
    rows = [read_metrics(result_name(method, panel, k), results_dir) for k in KS]
    return np.array([np.nan if row is None else row["beta_rmse"] for row in rows], dtype=float)


def fig_error_vs_k(out_dir: Path, results_dir: Path = RESULTS_DIR) -> Path | None:
    """Beta RMSE (top) and its reduction against Meta (bottom) at each panel size: one column per
    method, one curve per ranking. None if no result is there yet."""
    rmse = {(m, p): beta_rmse(m, p, results_dir) for m in ["meta", *METHODS] for p in PANELS}
    missing = [f"{m} {PANEL_LABEL[p]} {k}k" for (m, p), y in rmse.items()
               for k, v in zip(KS, y) if np.isnan(v)]
    if all(np.isnan(rmse[m, p]).all() for m in METHODS for p in PANELS):
        print("skip fig_error_vs_k: no metrics", flush=True)
        return None
    if missing:
        print(f"fig_error_vs_k, missing results: {', '.join(missing)}", flush=True)

    use_style()
    fig, axes = plt.subplots(2, len(METHODS), figsize=(7.1, 3.7), sharex=True, sharey="row")
    for j, method in enumerate(METHODS):
        for panel in PANELS:
            error = rmse[method, panel]
            gain = 100 * (1 - error / rmse["meta", panel])
            for ax, y in zip(axes[:, j], (error, gain)):
                ax.plot(KS, y, color=PANEL_COLOUR[panel], marker=PANEL_MARKER[panel],
                        markersize=3.5, label=PANEL_LABEL[panel])
        axes[0, j].set_title(METHOD_LABEL[method])
        axes[1, j].axhline(0, color=GREY, lw=0.8, ls="--", zorder=1)       # same error as Meta
        axes[1, j].set_xticks(KS, [f"{k}k" for k in KS])
        axes[1, j].set_xlabel("CpGs in input")
        for ax in axes[:, j]:
            tidy(ax)
    axes[0, 0].set_ylabel("beta RMSE")
    axes[1, 0].set_ylabel("gain over Meta (%)")
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=len(PANELS),
               frameon=False)
    return save_figure(fig, "fig_error_vs_k", out_dir)
