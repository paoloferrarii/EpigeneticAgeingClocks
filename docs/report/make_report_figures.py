#!/usr/bin/env python3
"""Generate IEEE-style figures for the CS-433 ML4Science report.

Reads imputation / ranking CSVs and existing eval PNGs; writes assets under
docs/report/figures/. Does not modify experiment CSVs or trained models.

Run on a compute node (e.g. interactive job on kl009), NOT the login node (kuma2).

Preferred (attach to existing interactive allocation):
  srun --jobid=<JOBID> --overlap bash -lc \\
    'cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry && \\
     mkdir -p /tmp/mplconfig && export MPLCONFIGDIR=/tmp/mplconfig && \\
     /home/sommarug/miniconda3/envs/MLproject1/bin/python docs/report/make_report_figures.py'

Or from an interactive shell already on kl009:
  cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry
  MPLCONFIGDIR=/tmp/mplconfig \\
    /home/sommarug/miniconda3/envs/MLproject1/bin/python docs/report/make_report_figures.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(__file__).resolve().parent / "figures"
IMPUTATION_CSV = REPO_ROOT / "05_imputation" / "risultati_25k_50k_100k.csv"
PROXY_CSV = REPO_ROOT / "data" / "feature_rankings_v2" / "proxy_eval_val.csv"
COVERAGE_CSV = REPO_ROOT / "results" / "eval" / "coverage_clock_gse.csv"
FILL_CSV = REPO_ROOT / "results" / "eval" / "incomplete_fill_summary.csv"
EVAL_PNGS = {
    "coverage": REPO_ROOT / "results" / "eval" / "coverage_heatmap.png",
    "incomplete_fills": REPO_ROOT / "results" / "eval" / "incomplete_fills_mae_GSE157131.png",
    "pred_vs_age": REPO_ROOT / "results" / "eval" / "pred_vs_age_GSE40279.png",
}
RIDGE_DIAG_DIR = (
    REPO_ROOT / "results" / "eval" / "ridge_weight_diagnostics_cluster50k"
)

# Four ranking lists shared by all primary methods (excludes top50k).
SHARED_LISTS = [
    "cluster_hybrid_complete",
    "mi_mrmr_diff_lam2.0",
    "svd_qr",
    "variance_na20",
]

# Display order and CSV method names for the comparison bar chart.
METHOD_SPECS = [
    ("ridge", "Ridge"),
    ("knn", "KNN"),
    ("modello_paolo_d32", "Neural"),
    ("meta", "Meta-only"),
]
K_ORDER = ["25K", "50K", "100K"]

# Grayscale-friendly fills + hatches (print-safe, no purple aesthetic).
BAR_STYLES = [
    {"facecolor": "0.25", "hatch": "", "edgecolor": "black"},
    {"facecolor": "0.55", "hatch": "//", "edgecolor": "black"},
    {"facecolor": "0.80", "hatch": "xx", "edgecolor": "black"},
    {"facecolor": "1.00", "hatch": "..", "edgecolor": "black"},
]


def apply_ieee_style() -> None:
    """Large fonts, clean axes, suitable for ~3.5in / ~7in IEEE figures."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            # Keep axis labels from being clipped in PDF/PNG exports.
            "savefig.pad_inches": 0.15,
        }
    )


def save_fig(fig: mpl.figure.Figure, stem: str) -> list[Path]:
    """Write PDF and PNG for a figure stem; return created paths."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.2)
        paths.append(out)
        print(f"  wrote {out}")
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_fair_imputation(csv_path: Path = IMPUTATION_CSV) -> pd.DataFrame:
    """Filter to fair comparison: confronto=comuni, cpg=random, 4 shared lists."""
    df = pd.read_csv(csv_path)
    mask = (
        (df["confronto"] == "comuni")
        & (df["cpg"] == "random")
        & (df["lista"].isin(SHARED_LISTS))
    )
    return df.loc[mask].copy()


def aggregate_method_rmse(df: pd.DataFrame) -> pd.DataFrame:
    """Mean RMSE over the four shared lists, per method and panel size K."""
    method_ids = [m for m, _ in METHOD_SPECS]
    sub = df[df["metodo"].isin(method_ids)]
    agg = (
        sub.groupby(["metodo", "K"], as_index=False)["rmse"]
        .mean()
        .rename(columns={"rmse": "mean_rmse"})
    )
    # Sanity print for the report numbers.
    print("Mean RMSE over 4 shared lists (confronto=comuni, cpg=random):")
    for mid, label in METHOD_SPECS:
        row = agg[agg["metodo"] == mid].set_index("K")["mean_rmse"]
        vals = [f"{row.get(k, float('nan')):.4f}" for k in K_ORDER]
        print(f"  {label:10s} 25/50/100K: {' / '.join(vals)}")
    return agg


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_model_comparison(agg: pd.DataFrame) -> list[Path]:
    """Grouped bar chart: Ridge / KNN / Neural / Meta-only at 25/50/100K."""
    # Full-width IEEE (~7 in); grouped bars need horizontal room.
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    n_methods = len(METHOD_SPECS)
    n_k = len(K_ORDER)
    x = np.arange(n_k, dtype=float)
    width = 0.18
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * width

    for i, (mid, label) in enumerate(METHOD_SPECS):
        style = BAR_STYLES[i]
        means = []
        for k in K_ORDER:
            hit = agg[(agg["metodo"] == mid) & (agg["K"] == k)]
            means.append(float(hit["mean_rmse"].iloc[0]) if len(hit) else np.nan)
        bars = ax.bar(
            x + offsets[i],
            means,
            width=width * 0.95,
            label=label,
            linewidth=0.8,
            **style,
        )
        # Value labels above bars (compact).
        for bar, val in zip(bars, means):
            if np.isnan(val):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.00035,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["K = 25k", "K = 50k", "K = 100k"])
    ax.set_ylabel("Mean RMSE (β-value)")
    ax.set_xlabel("Observed CpG panel size")
    ax.set_ylim(0.025, 0.039)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        "Imputation RMSE on held-out CpGs (mean over 4 ranking lists)",
        pad=18,
    )
    fig.tight_layout()
    return save_fig(fig, "fig_model_comparison")


def fig_pipeline() -> list[Path]:
    """Simple schematic: incomplete panel → impute → epigenetic clocks."""
    fig, ax = plt.subplots(figsize=(7.0, 2.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    boxes = [
        (0.4, 0.7, 2.6, 1.6, "Incomplete\nmethylation panel\n(K observed CpGs)"),
        (3.7, 0.7, 2.6, 1.6, "Imputation\n(Ridge / KNN /\nNeural / Meta)"),
        (7.0, 0.7, 2.6, 1.6, "Epigenetic clocks\n(Hannum, Horvath)\nage prediction"),
    ]
    for x, y, w, h, text in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.15",
            facecolor="0.92",
            edgecolor="black",
            linewidth=1.0,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=9,
            linespacing=1.25,
        )

    for x0, x1 in ((3.0, 3.7), (6.3, 7.0)):
        ax.add_patch(
            FancyArrowPatch(
                (x0, 1.5),
                (x1, 1.5),
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.2,
                color="black",
            )
        )

    ax.set_title("Pipeline overview", fontsize=10, pad=4)
    fig.tight_layout()
    return save_fig(fig, "fig_pipeline")


def fig_proxy_ranking(csv_path: Path = PROXY_CSV) -> list[Path]:
    """Optional panel: validation RMSE vs panel size for selected ranking methods."""
    if not csv_path.is_file():
        print(f"  skip proxy fig (missing {csv_path})")
        return []

    df = pd.read_csv(csv_path)
    # Highlight methods used in the main imputation comparison (+ variance baseline).
    keep = [
        "cluster_hybrid_complete",
        "mi_mrmr_diff_lam2.0",
        "svd_qr",
        "variance_na20",
        "mean_r2",
    ]
    labels = {
        "cluster_hybrid_complete": "Cluster-hybrid",
        "mi_mrmr_diff_lam2.0": "MI-mRMR",
        "svd_qr": "SVD-QR",
        "variance_na20": "Variance",
        "mean_r2": "Mean R²",
    }
    # Colorblind-friendly + distinct markers (5 series need color here).
    styles = [
        {"color": "#0072B2", "linestyle": "-", "marker": "o"},   # blue
        {"color": "#E69F00", "linestyle": "--", "marker": "s"},  # orange
        {"color": "#009E73", "linestyle": "-.", "marker": "^"},  # green
        {"color": "#CC79A7", "linestyle": ":", "marker": "D"},   # pink
        {"color": "#D55E00", "linestyle": "-", "marker": "x"},   # vermillion
    ]

    fig, ax = plt.subplots(figsize=(3.7, 3.0))
    for method, style in zip(keep, styles):
        sub = df[df["method"] == method].sort_values("k")
        if sub.empty:
            continue
        # Selection metric (matches Table panels / primary-list claim).
        ax.plot(
            sub["k"] / 1000.0,
            sub["val_z_mse"],
            label=labels.get(method, method),
            linewidth=1.6,
            markersize=5.0,
            **style,
        )

    ax.set_xlabel("Panel size K (×1000 CpGs)", labelpad=6)
    ax.set_ylabel(r"Val. $z$-MSE (ridge proxy)", labelpad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_title("Feature-ranking proxy evaluation")
    fig.tight_layout(pad=1.2)
    fig.subplots_adjust(left=0.22, bottom=0.18, right=0.98, top=0.88)
    return save_fig(fig, "fig_proxy_ranking")


def fig_clock_coverage(csv_path: Path = COVERAGE_CSV) -> list[Path]:
    """Restyle missing-CpG coverage heatmap in grayscale."""
    if not csv_path.is_file():
        print(f"  skip coverage restyle (missing {csv_path})")
        return []

    df = pd.read_csv(csv_path)
    clocks = ["hannum", "horvath2013"]
    gses = ["GSE157131", "GSE40279", "GSE42861"]
    mat = np.zeros((len(clocks), len(gses)))
    trust = [[""] * len(gses) for _ in clocks]
    for i, clock in enumerate(clocks):
        for j, gse in enumerate(gses):
            hit = df[(df["clock"] == clock) & (df["gse"] == gse)]
            if len(hit):
                mat[i, j] = float(hit["frac_missing"].iloc[0])
                trust[i][j] = str(hit["trust"].iloc[0])

    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    im = ax.imshow(mat, cmap="Greys", vmin=0.0, vmax=0.10, aspect="auto")
    ax.set_xticks(range(len(gses)))
    ax.set_xticklabels(gses, rotation=20, ha="right")
    ax.set_yticks(range(len(clocks)))
    ax.set_yticklabels(clocks)
    for i in range(len(clocks)):
        for j in range(len(gses)):
            # Dark cells get white text; light cells get black.
            txt_color = "white" if mat[i, j] > 0.05 else "black"
            ax.text(
                j,
                i,
                f"{100 * mat[i, j]:.1f}%\n{trust[i][j]}",
                ha="center",
                va="center",
                fontsize=8,
                color=txt_color,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Frac. missing", fontsize=8)
    fig.tight_layout()
    # PDF for report + PNG overwrite of the copied original.
    paths = save_fig(fig, "fig_clock_coverage")
    return paths


def fig_clock_incomplete_fills(csv_path: Path = FILL_CSV) -> list[Path]:
    """Restyle GSE157131 incomplete-fill MAE bars in grayscale + hatch."""
    if not csv_path.is_file():
        print(f"  skip incomplete-fill restyle (missing {csv_path})")
        return []

    df = pd.read_csv(csv_path)
    fills = ["packaged_median", "zero", "donor_median"]
    fill_labels = {
        "packaged_median": "Packaged median",
        "zero": "Zero fill",
        "donor_median": "Donor median",
    }
    clocks = ["hannum", "horvath2013"]
    styles = [
        {"facecolor": "0.35", "hatch": "", "edgecolor": "black"},
        {"facecolor": "0.75", "hatch": "//", "edgecolor": "black"},
        {"facecolor": "1.00", "hatch": "..", "edgecolor": "black"},
    ]

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    x = np.arange(len(clocks), dtype=float)
    width = 0.25
    offsets = (np.arange(len(fills)) - (len(fills) - 1) / 2.0) * width

    for i, fill in enumerate(fills):
        means, yerr = [], []
        for clock in clocks:
            hit = df[
                (df["gse"] == "GSE157131")
                & (df["clock"] == clock)
                & (df["fill"] == fill)
                & (df["label"] == "incomplete_feature")
            ]
            if len(hit):
                mae = float(hit["mae"].iloc[0])
                lo = float(hit["mae_lo"].iloc[0])
                hi = float(hit["mae_hi"].iloc[0])
                means.append(mae)
                # Asymmetric CI → approximate symmetric error for bar.
                yerr.append(max(mae - lo, hi - mae))
            else:
                means.append(np.nan)
                yerr.append(0.0)
        ax.bar(
            x + offsets[i],
            means,
            width=width * 0.95,
            yerr=yerr,
            label=fill_labels[fill],
            linewidth=0.8,
            capsize=2.5,
            error_kw={"linewidth": 0.8, "ecolor": "black"},
            **styles[i],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(clocks)
    ax.set_ylabel("MAE vs chronological age (y)")
    ax.set_xlabel("Clock")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("GSE157131: incomplete fills")
    fig.tight_layout()
    return save_fig(fig, "fig_clock_incomplete_fills")


def fig_ridge_weight_ablation(
    diag_dir: Path = RIDGE_DIAG_DIR,
) -> list[Path]:
    """Primal L1 mass + query-side ablation (cluster_hybrid 50k ridge)."""
    primal_path = diag_dir / "primal_cpg_cumulative.csv"
    ablate_path = diag_dir / "ablation_mae_vs_complete.csv"
    if not primal_path.is_file() or not ablate_path.is_file():
        print(f"  skip ridge diagnostics (missing CSVs under {diag_dir})")
        return []

    primal = pd.read_csv(primal_path)
    ablate = pd.read_csv(ablate_path)
    pivot = (
        ablate[ablate["setting"] != "full_panel"]
        .groupby("setting", as_index=False)["delta_mae_vs_complete"]
        .mean()
    )
    order = ["zero_top100", "zero_top10", "zero_random100", "zero_random10"]
    pivot["setting"] = pd.Categorical(pivot["setting"], categories=order, ordered=True)
    pivot = pivot.sort_values("setting")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))

    ax = axes[0]
    ax.plot(primal["rank"], primal["cum_mass"], color="0.2", lw=1.4)
    ax.set_xscale("log")
    ax.set_xlim(1, max(float(primal["rank"].max()), 1e4))
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Panel CpG rank (log)", labelpad=6)
    ax.set_ylabel("Cumulative L1 mass", labelpad=6)
    ax.set_title(r"Primal mean $|w|$ (clock targets)")
    # Fixed heights: mass at small k is ~0, so offsetting from the curve piles labels.
    label_y = {10: 0.22, 100: 0.40, 1000: 0.58}
    for k in (10, 100, 1000):
        if k <= len(primal):
            y = float(primal.loc[k - 1, "cum_mass"])
            ax.axvline(k, color="0.55", ls="--", lw=0.7)
            ax.text(
                k * 1.15,
                label_y[k],
                f"$k$={k}: {100 * y:.1f}%",
                fontsize=7,
                clip_on=False,
            )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    ax.barh(
        pivot["setting"].astype(str),
        pivot["delta_mae_vs_complete"],
        color="0.45",
        edgecolor="black",
        linewidth=0.6,
        height=0.65,
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(r"$\Delta$ mae_vs_complete (y)", labelpad=6)
    ax.set_title("Query-side panel ablation (ridge @ 50k)")
    ax.invert_yaxis()  # largest effect (top100) at the top
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.2)
    fig.subplots_adjust(left=0.12, bottom=0.20, right=0.98, top=0.88, wspace=0.50)
    return save_fig(fig, "fig_ridge_weight_ablation")


def copy_clock_pngs() -> list[Path]:
    """Copy clearest eval PNGs into figures/ (pred-vs-age kept as original)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        "pred_vs_age": "fig_clock_pred_vs_age.png",
        # coverage / incomplete_fills are regenerated in grayscale when CSVs exist;
        # still copy as fallback if restyle is skipped.
        "coverage": "fig_clock_coverage.png",
        "incomplete_fills": "fig_clock_incomplete_fills.png",
    }
    paths: list[Path] = []
    for key, dest_name in mapping.items():
        src = EVAL_PNGS[key]
        dest = FIG_DIR / dest_name
        if not src.is_file():
            print(f"  skip copy (missing {src})")
            continue
        # Always refresh pred_vs_age from source; for others, copy only if
        # restyled PDF/PNG will not overwrite immediately after.
        if key == "pred_vs_age" or not dest.exists():
            shutil.copy2(src, dest)
            print(f"  copied {src.name} -> {dest}")
        paths.append(dest)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-proxy",
        action="store_true",
        help="Do not write fig_proxy_ranking.*",
    )
    parser.add_argument(
        "--copy-only-clocks",
        action="store_true",
        help="Only copy eval PNGs; skip regenerating coverage/fills.",
    )
    args = parser.parse_args()

    apply_ieee_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    print("== Model comparison ==")
    fair = load_fair_imputation()
    agg = aggregate_method_rmse(fair)
    created.extend(fig_model_comparison(agg))

    print("== Pipeline schematic ==")
    created.extend(fig_pipeline())

    if not args.skip_proxy:
        print("== Proxy ranking (optional) ==")
        created.extend(fig_proxy_ranking())

    print("== Clock figures ==")
    created.extend(copy_clock_pngs())
    if not args.copy_only_clocks:
        # Restyle coverage / incomplete fills (overwrites copied PNGs + adds PDF).
        created.extend(fig_clock_coverage())
        created.extend(fig_clock_incomplete_fills())

    print("== Ridge weight / ablation ==")
    created.extend(fig_ridge_weight_ablation())

    # Deduplicate while preserving order.
    seen = set()
    unique = []
    for p in created:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)

    print("\nCreated / refreshed:")
    for p in unique:
        print(f"  {p}")


if __name__ == "__main__":
    main()
