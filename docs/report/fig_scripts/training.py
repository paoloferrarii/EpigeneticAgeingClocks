"""fig_training_curves: what the single-factor ablations of the transformer change."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from data import RUNS_DIR, read_log
from style import save_figure, tidy, use_style

# the runs of table tab:diag, in the order of the report
ABLATIONS = [("mi_mrmr_diff_lam2.0_d16", "baseline (batch 4, lr 1e-4)", "#0072B2", "o"),
             ("diag_A_opt", "A: batch 16, lr 3e-4, no dropout", "#E69F00", "s"),
             ("diag_B_d64", "B: $d{=}64$", "#009E73", "^"),
             ("diag_C_g32", "C: groups of 32", "#D55E00", "D")]


def fig_training_curves(out_dir: Path, runs_dir: Path = RUNS_DIR):
    """Validation beta RMSE per epoch of the baseline and the three ablations (mi-mRMR, K=50k)."""
    use_style()
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    drawn = 0
    for run, label, colour, marker in ABLATIONS:
        log = read_log(run, runs_dir)
        if log is None:
            continue
        ax.plot(log["epoch"], log["val_beta_rmse"], color=colour, label=label,
                marker=marker, ms=2.5)
        drawn += 1
    if not drawn:
        print("skip fig_training_curves: no log.tsv", flush=True)
        plt.close(fig)
        return None
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation beta RMSE")
    ax.legend(frameon=False, loc="upper right")
    tidy(ax)
    ax.set_title("Single-factor ablations (mi-mRMR, $K{=}50$k)", fontsize=7.5)
    return save_figure(fig, "fig_training_curves", out_dir)
