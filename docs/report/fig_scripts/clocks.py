"""The clock figures: what reconstructing the CpGs of a clock does to the age it predicts.

Both figures put the clock age against the chronological age. The first column is the age on the
true vector; the others are the age after reconstruction, with the mean absolute difference to
the true one, the number the report compares.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data import KS, RESULTS_DIR, read_clock_ages, result_name
from style import (CLOCK_LABEL, GREY, METHOD_COLOUR, METHOD_LABEL, METHODS, PANEL_LABEL,
                   TRUE_COLOUR, save_figure, tidy, use_style)

AGE_LIM = (-3, 100)         # chronological age
CLOCK_LIM = (-10, 155)      # clock age: the clocks go well outside the real range


def scatter_panel(ax, age, clock_age, colour, title, true_age=None) -> int:
    """One panel: clock age against chronological age, with the identity line. true_age: the age
    on the true vector, if this panel is a reconstruction. Returns the number of samples drawn."""
    ok = ~(np.isnan(age) | np.isnan(clock_age))
    age, clock_age = age[ok], clock_age[ok]
    ax.plot(AGE_LIM, AGE_LIM, ls="--", lw=0.8, color=GREY, zorder=1)
    ax.scatter(age, clock_age, s=2.5, alpha=0.35, color=colour, linewidths=0, zorder=2)
    r = np.corrcoef(age, clock_age)[0, 1]
    note = f"$r$ = {r:.2f}"
    if true_age is not None:
        note = f"MAE vs true {np.mean(np.abs(clock_age - true_age[ok])):.1f} y\n" + note
    ax.text(0.04, 0.96, note, transform=ax.transAxes, va="top", fontsize=6.5)
    ax.set_title(title, fontsize=7, pad=3)
    ax.set_xlim(*AGE_LIM)
    ax.set_ylim(*CLOCK_LIM)
    tidy(ax, grid="both")
    return int(ok.sum())


def draw_method(ax, ages, method, clock, title):
    """Draws the reconstruction of one method in ax, or says that its result is missing."""
    if ages is None:
        ax.text(0.5, 0.5, "missing", transform=ax.transAxes, ha="center", va="center",
                color="#D00000", fontsize=7)
        ax.set_title(title, fontsize=7, pad=3)
        ax.set_xlim(*AGE_LIM)
        ax.set_ylim(*CLOCK_LIM)
        tidy(ax, grid="both")
        return
    scatter_panel(ax, ages["age"].to_numpy(float), ages[f"{clock}_recon"].to_numpy(float),
                  METHOD_COLOUR[method], title, ages[f"{clock}_complete"].to_numpy(float))


def fig_clock_methods_100k(out_dir: Path, results_dir: Path = RESULTS_DIR,
                           panel: str = "mi_mrmr_diff_lam2.0", clock: str = "horvath2013",
                           k: int = 100):
    """One panel size: the true vector and the reconstruction of each imputer, in one row."""
    ages = {m: read_clock_ages(result_name(m, panel, k), results_dir) for m in METHODS}
    reference = next((a for a in ages.values() if a is not None), None)
    if reference is None:
        print(f"skip fig_clock_methods_{k}k: no clock ages", flush=True)
        return None
    use_style()
    fig, axes = plt.subplots(1, len(METHODS) + 1, figsize=(7.2, 1.85), sharex=True, sharey=True)
    n = scatter_panel(axes[0], reference["age"].to_numpy(float),
                      reference[f"{clock}_complete"].to_numpy(float), TRUE_COLOUR, "true vector")
    for ax, method in zip(axes[1:], METHODS):
        draw_method(ax, ages[method], method, clock, METHOD_LABEL[method])
    axes[0].set_ylabel(f"{CLOCK_LABEL[clock]} age (years)")
    for ax in axes:
        ax.set_xlabel("chronological age (years)")
    fig.suptitle(f"{CLOCK_LABEL[clock]} on the true vector and after reconstruction from the "
                 f"{PANEL_LABEL[panel]} panel of ${k}$k sites (test, $n={n}$)", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.3)
    return save_figure(fig, f"fig_clock_methods_{k}k", out_dir)


def fig_clock_methods(out_dir: Path, results_dir: Path = RESULTS_DIR,
                      panel: str = "mi_mrmr_diff_lam2.0", clock: str = "horvath2013"):
    """Every panel size: one row per imputer, the true vector and then K = 25k, 50k, 100k."""
    ages = {(m, k): read_clock_ages(result_name(m, panel, k), results_dir)
            for m in METHODS for k in KS}
    reference = next((a for a in ages.values() if a is not None), None)
    if reference is None:
        print("skip fig_clock_methods: no clock ages", flush=True)
        return None
    use_style()
    fig, axes = plt.subplots(len(METHODS), len(KS) + 1,
                             figsize=(7.2, 1.75 * len(METHODS) + 0.4), sharex=True, sharey=True)
    n = 0
    for row, method in zip(axes, METHODS):
        first = next((ages[(method, k)] for k in KS if ages[(method, k)] is not None), reference)
        n = max(n, scatter_panel(row[0], first["age"].to_numpy(float),
                                 first[f"{clock}_complete"].to_numpy(float), TRUE_COLOUR,
                                 "true vector"))
        for ax, k in zip(row[1:], KS):
            draw_method(ax, ages[(method, k)], method, clock, f"{METHOD_LABEL[method]}, {k}k")
        row[0].set_ylabel(f"{CLOCK_LABEL[clock]} age (years)")
    for ax in axes[-1]:
        ax.set_xlabel("chronological age (years)")
    fig.suptitle(f"{CLOCK_LABEL[clock]} on the true vector and after reconstruction from the "
                 f"{PANEL_LABEL[panel]} panel (test, $n={n}$)", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.6, w_pad=0.4)
    return save_figure(fig, "fig_clock_methods", out_dir)
