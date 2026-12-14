"""Exploratory plots of the EWAS blood dataset, to find anomalous samples.

Uses every sample of split.tsv (train + val + test). Two passes over beta.npy, by blocks of samples:
  pass 1: per sample mean / variance / fraction of betas in (0.2, 0.8); per CpG mean / variance
  pass 2: per sample anomaly score = z-MSE against the per-CpG mean and sd (sd floored at SD_FLOOR,
          as in training) and Pearson correlation with the mean profile; the columns of the
          most variable CpGs are kept for a PCA of the samples

Outputs in <data-dir>/explore/:
  sample_mean_var.png   one point per sample: mean vs variance of its betas, colored by tissue
  cpg_mean_var.png      one point per CpG: mean vs variance over the samples (hexbin)
  anomaly.png           histograms of the z-MSE and of the correlation with the mean profile
  beta_mid.png          fraction of betas in (0.2, 0.8) per sample, and against the z-MSE
  pca.png               PCA of the samples on the most variable CpGs, colored by GSE and by tissue
  anomaly_by_gse.png    z-MSE per GSE (boxplot), GSEs sorted by median
  sample_qc.tsv         all the per-sample values, sorted by z-MSE (worst first)

Usage: python 05_imputation/explore_ewas.py [--data-dir ...] [--n-pca-cpgs 10000]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ewas import load_ewas  # noqa: E402
from config import EWAS_BLOOD  # noqa: E402
from data import SD_FLOOR  # noqa: E402

BLOCK = 512          # sample rows per block
MID = (0.2, 0.8)     # "intermediate" beta range: a healthy array is mostly near 0 or 1
N_TOP_GSE = 10       # GSEs with their own color in the PCA, the rest in grey
N_PRINT = 30         # worst samples printed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=EWAS_BLOOD)
    p.add_argument("--n-pca-cpgs", type=int, default=10_000, help="most variable CpGs used by the PCA")
    return p.parse_args()


def blocks(rows):
    for a in range(0, len(rows), BLOCK):
        yield a, rows[a:a + BLOCK]


def pass1(beta, rows):
    """Per sample: mean, var, mid fraction, n measured. Per CpG: mean, var."""
    n_cpg = beta.shape[1]
    s, ss, n = np.zeros(n_cpg), np.zeros(n_cpg), np.zeros(n_cpg)
    out = {k: np.empty(len(rows)) for k in ["mean", "var", "mid_frac", "n_meas"]}
    for a, r in blocks(rows):
        x = np.asarray(beta[r], dtype=np.float32)
        ok = ~np.isnan(x)
        cnt = ok.sum(1)
        x0 = np.where(ok, x, 0.0)
        m = x0.sum(1) / cnt
        out["mean"][a:a + len(r)] = m
        out["var"][a:a + len(r)] = (np.where(ok, (x - m[:, None]) ** 2, 0.0)).sum(1) / cnt
        out["mid_frac"][a:a + len(r)] = ((x > MID[0]) & (x < MID[1])).sum(1) / cnt
        out["n_meas"][a:a + len(r)] = cnt
        s += x0.sum(0)
        ss += (x0.astype(np.float64) ** 2).sum(0)
        n += ok.sum(0)
        print(f"  pass 1: {a + len(r)}/{len(rows)}", flush=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        cmean = s / n
        cvar = np.maximum(ss / n - cmean ** 2, 0.0)
    return out, cmean, cvar


def pass2(beta, rows, cmean, csd, top):
    """Per sample z-MSE and correlation with the mean profile; columns `top` for the PCA."""
    zmse, corr = np.empty(len(rows)), np.empty(len(rows))
    sdz = np.maximum(np.nan_to_num(csd, nan=0.0), SD_FLOOR).astype(np.float32)
    mu = np.nan_to_num(cmean, nan=0.5).astype(np.float32)
    P = np.empty((len(rows), len(top)), dtype=np.float32)
    for a, r in blocks(rows):
        x = np.asarray(beta[r], dtype=np.float32)
        ok = ~np.isnan(x)
        cnt = ok.sum(1)
        z = np.where(ok, (x - mu) / sdz, 0.0)
        zmse[a:a + len(r)] = (z ** 2).sum(1) / cnt
        # Pearson correlation of each sample with the mean profile, on its measured CpGs
        xm = np.where(ok, x, 0.0).sum(1) / cnt
        mm = np.where(ok, mu, 0.0).sum(1) / cnt
        dx = np.where(ok, x - xm[:, None], 0.0)
        dm = np.where(ok, mu - mm[:, None], 0.0)
        corr[a:a + len(r)] = (dx * dm).sum(1) / np.sqrt((dx ** 2).sum(1) * (dm ** 2).sum(1))
        p = x[:, top]
        P[a:a + len(r)] = np.where(np.isnan(p), mu[top], p)       # NaN -> CpG mean
        print(f"  pass 2: {a + len(r)}/{len(rows)}", flush=True)
    return zmse, corr, P


def pca(A, k=2, n_iter=4, seed=0):
    """Randomized PCA of the rows of A (centered here): scores and explained variance fraction."""
    A = A - A.mean(0)
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(A @ rng.standard_normal((A.shape[1], k + 10)).astype(np.float32))[0]
    for _ in range(n_iter):
        Q = np.linalg.qr(A @ (A.T @ Q))[0]
    U, S, _ = np.linalg.svd(Q.T @ A, full_matrices=False)
    return (Q @ U[:, :k]) * S[:k], S[:k] ** 2 / float((A ** 2).sum())


def scatter_by(ax, x, y, labels, groups, title):
    """Scatter colored by label; labels not in `groups` in grey, drawn first."""
    other = ~np.isin(labels, groups)
    ax.scatter(x[other], y[other], s=3, c="lightgrey", label="other", rasterized=True)
    cmap = plt.get_cmap("tab20")
    for i, g in enumerate(groups):
        m = labels == g
        ax.scatter(x[m], y[m], s=3, color=cmap(i % 20), label=f"{g} ({m.sum()})", rasterized=True)
    ax.set_title(title)
    ax.legend(fontsize=6, markerscale=3, loc="best")


def main():
    args = parse_args()
    out_dir = args.data_dir / "explore"
    out_dir.mkdir(exist_ok=True)
    t0 = time.time()
    ewas, _ = load_ewas(args.data_dir)
    s = pd.read_csv(args.data_dir / "split.tsv", sep="\t", low_memory=False)
    s = s.sort_values("row").reset_index(drop=True)          # read the memmap in row order
    rows = s["row"].to_numpy()
    s["tissue"] = s["tissue"].fillna("unknown")
    print(f"{len(s)} samples x {ewas.beta.shape[1]} CpGs", flush=True)

    st, cmean, cvar = pass1(ewas.beta, rows)
    for k, v in st.items():
        s[k] = v
    csd = np.sqrt(cvar)
    top = np.argsort(np.nan_to_num(csd, nan=-1.0))[::-1][:args.n_pca_cpgs]
    top = np.sort(top)
    s["zmse"], s["corr_mean"], P = pass2(ewas.beta, rows, cmean, csd, top)
    scores, expl = pca(P)
    s["pc1"], s["pc2"] = scores[:, 0], scores[:, 1]
    print(f"passes done in {time.time() - t0:.0f}s", flush=True)

    tissues = s["tissue"].value_counts().index.tolist()
    tis = s["tissue"].to_numpy()

    # 1. per sample mean vs variance
    fig, ax = plt.subplots(figsize=(7, 6))
    scatter_by(ax, s["mean"].to_numpy(), s["var"].to_numpy(), tis, tissues[:20],
               "one point per sample: mean vs variance of its betas")
    ax.set_xlabel("mean beta"), ax.set_ylabel("variance of beta")
    fig.tight_layout(), fig.savefig(out_dir / "sample_mean_var.png", dpi=150), plt.close(fig)

    # 2. per CpG mean vs variance
    ok = ~np.isnan(cmean)
    fig, ax = plt.subplots(figsize=(7, 6))
    hb = ax.hexbin(cmean[ok], cvar[ok], gridsize=150, bins="log", cmap="viridis", mincnt=1)
    ax.axhline(SD_FLOOR ** 2, color="red", lw=1, label=f"sd = SD_FLOOR ({SD_FLOOR})")
    n_low = int((csd[ok] < SD_FLOOR).sum())
    ax.set_title(f"one point per CpG ({ok.sum()}): mean vs variance over samples\n"
                 f"{n_low} CpGs with sd < {SD_FLOOR}")
    ax.set_xlabel("mean beta"), ax.set_ylabel("variance of beta"), ax.legend()
    fig.colorbar(hb, label="CpGs (log)")
    fig.tight_layout(), fig.savefig(out_dir / "cpg_mean_var.png", dpi=150), plt.close(fig)

    # 3. anomaly score histograms
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(np.log10(s["zmse"]), bins=100)
    axes[0].set_xlabel("log10 z-MSE vs mean profile"), axes[0].set_ylabel("samples")
    axes[0].set_title("anomaly score (training-loss scale)")
    axes[1].hist(s["corr_mean"], bins=100)
    axes[1].set_xlabel("Pearson correlation with the mean profile"), axes[1].set_yscale("log")
    axes[1].set_title("correlation with the mean profile")
    fig.tight_layout(), fig.savefig(out_dir / "anomaly.png", dpi=150), plt.close(fig)

    # 4. intermediate betas
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(s["mid_frac"], bins=100)
    axes[0].set_xlabel(f"fraction of betas in {MID}"), axes[0].set_ylabel("samples")
    axes[1].scatter(s["mid_frac"], s["zmse"], s=3, rasterized=True)
    axes[1].set_yscale("log"), axes[1].set_xlabel(f"fraction of betas in {MID}")
    axes[1].set_ylabel("z-MSE vs mean profile")
    fig.tight_layout(), fig.savefig(out_dir / "beta_mid.png", dpi=150), plt.close(fig)

    # 5. PCA
    gse = s["project_id"].to_numpy()
    top_gse = s["project_id"].value_counts().index[:N_TOP_GSE].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, lab, grp, name in [(axes[0], gse, top_gse, f"GSE (largest {N_TOP_GSE})"),
                               (axes[1], tis, tissues[:20], "tissue")]:
        scatter_by(ax, s["pc1"].to_numpy(), s["pc2"].to_numpy(), lab, grp,
                   f"PCA on the {len(top)} most variable CpGs, colored by {name}")
        ax.set_xlabel(f"PC1 ({100 * expl[0]:.1f}%)"), ax.set_ylabel(f"PC2 ({100 * expl[1]:.1f}%)")
    fig.tight_layout(), fig.savefig(out_dir / "pca.png", dpi=150), plt.close(fig)

    # 6. anomaly per GSE
    order = s.groupby("project_id")["zmse"].median().sort_values().index.tolist()
    data = [s.loc[s["project_id"] == g, "zmse"].to_numpy() for g in order]
    labels = [f"{g} ({len(d)})" for g, d in zip(order, data)]
    fig, ax = plt.subplots(figsize=(8, 2 + 0.14 * len(order)))
    ax.boxplot(data, vert=False, flierprops={"markersize": 2})
    ax.set_yticks(range(1, len(labels) + 1), labels)
    ax.set_xscale("log"), ax.set_xlabel("z-MSE vs mean profile"), ax.tick_params(axis="y", labelsize=5)
    ax.set_title("anomaly score per GSE (sorted by median)")
    fig.tight_layout(), fig.savefig(out_dir / "anomaly_by_gse.png", dpi=150), plt.close(fig)

    # table + summary
    cols = ["row", "sample_id", "project_id", "split", "tissue", "tissue_raw", "disease", "na_frac",
            "mean", "var", "mid_frac", "zmse", "corr_mean", "pc1", "pc2"]
    s = s.sort_values("zmse", ascending=False)
    s[cols].to_csv(out_dir / "sample_qc.tsv", sep="\t", index=False)
    q = s["zmse"].quantile([0.5, 0.9, 0.99, 0.999]).round(3).to_dict()
    print(f"z-MSE quantiles {q} | max {s['zmse'].max():.2f}")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 30):
        print(f"\nworst {N_PRINT} samples by z-MSE:")
        print(s[["sample_id", "project_id", "split", "tissue_raw", "disease", "na_frac",
                 "mid_frac", "zmse", "corr_mean"]].head(N_PRINT).to_string(index=False))
    print(f"\ndone in {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
