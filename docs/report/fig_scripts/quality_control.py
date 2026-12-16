"""fig_qc_before_after: the quality control that decides which samples enter the study."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from data import EXPLORE_DIR, read_sample_qc
from style import INK, save_figure, tidy, use_style

CORR_MIN = 0.5          # config.EWAS_CORR_MIN: samples below this are dropped
KEPT, DROPPED = "#0072B2", "#D55E00"
# the two studies the threshold removes, annotated in the figure
BROKEN = [("GSE105420", "inverted betas", -1.05, 4e3), ("GSE79237", "misaligned probes", -0.3, 250)]


def fig_qc_before_after(out_dir: Path, explore_dir: Path = EXPLORE_DIR):
    """Correlation of each sample with the mean profile, and PCA of the samples, before cleaning.
    Needs the sample_qc.tsv that explore_ewas.py writes for samples.tsv (before the filters)."""
    qc = read_sample_qc(explore_dir)
    if qc is None:
        print("skip fig_qc_before_after: no sample_qc.tsv", flush=True)
        return None
    use_style()
    fig, (hist, scatter) = plt.subplots(1, 2, figsize=(3.5, 1.75), constrained_layout=True)
    dropped = qc["corr_mean"] < CORR_MIN

    hist.hist(qc.loc[~dropped, "corr_mean"], bins=60, color=KEPT, label="kept")
    hist.hist(qc.loc[dropped, "corr_mean"], bins=60, color=DROPPED, label="dropped")
    hist.axvline(CORR_MIN, color=INK, ls="--", lw=0.8)
    hist.set_yscale("log")
    hist.set_ylim(0.7, 3e4)
    hist.set_xlim(-1.15, 1.15)
    hist.set_xlabel("corr. with mean profile")
    hist.set_ylabel("samples")
    hist.text(CORR_MIN - 0.04, 1.0, f"threshold {CORR_MIN}", rotation=90, va="bottom",
              ha="right", fontsize=5, color=INK)
    for gse, reason, text_x, text_y in BROKEN:
        study = qc[qc["project_id"] == gse]
        if len(study):
            hist.annotate(f"{gse}\n{reason}",
                          xy=(float(study["corr_mean"].median()), len(study) * 1.3),
                          xytext=(text_x, text_y), fontsize=5, ha="left", color=DROPPED,
                          arrowprops=dict(arrowstyle="->", lw=0.5, color=DROPPED))
    tidy(hist)

    scatter.scatter(qc.loc[~dropped, "pc1"], qc.loc[~dropped, "pc2"], s=1.5, c=KEPT,
                    linewidths=0, alpha=0.4, label="kept")
    scatter.scatter(qc.loc[dropped, "pc1"], qc.loc[dropped, "pc2"], s=6, c=DROPPED,
                    marker="x", linewidths=0.6, label="dropped")
    scatter.set_xlabel("PC1")
    scatter.set_ylabel("PC2")
    tidy(scatter, grid="both")

    handles, labels = scatter.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="outside lower center",
               handlelength=1.0, columnspacing=1.2, handletextpad=0.3)
    fig.suptitle("Sample quality control before cleaning", fontsize=7.5)
    return save_figure(fig, "fig_qc_before_after", out_dir)
