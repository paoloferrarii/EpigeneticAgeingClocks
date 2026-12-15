"""Incomplete-clock knn scores + bootstrap uncertainty (with vs without knn).

Incomplete pairs (trust != ok): still run knn as incomplete_feature scores.
Also: on a complete GSE, punch random holes in clock CpGs and compare knn vs
no-knn (mean / drop) with bootstrap CIs on MAE and r.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_eval import FEAT, OUT, _prepare, compare, coverage, load_mat, predict

OUT = Path(OUT)


def incomplete_rows(cov: pd.DataFrame) -> pd.DataFrame:
    return cov.loc[cov["trust"] != "ok"].copy()


def metrics_vs_age(pred: pd.Series, age: pd.Series) -> dict:
    d = pd.concat([pred.rename("y"), age.rename("x")], axis=1).dropna()
    if len(d) < 3:
        return {"n": len(d), "mae": np.nan, "r": np.nan, "median_abs_err": np.nan}
    m = compare(d["y"], d["x"])
    m["median_abs_err"] = float((d["y"] - d["x"]).abs().median())
    return m


def bootstrap_metrics(
    pred: pd.Series,
    age: pd.Series,
    n_boot: int = 500,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Bootstrap percentile CI for MAE, r, median |err| (resample samples)."""
    d = pd.concat([pred.rename("y"), age.rename("x")], axis=1).dropna()
    n = len(d)
    point = metrics_vs_age(d["y"], d["x"])
    if n < 10:
        return {**point, "n_boot": 0, "mae_lo": np.nan, "mae_hi": np.nan,
                "r_lo": np.nan, "r_hi": np.nan}

    rng = np.random.default_rng(seed)
    maes, rs, meds = [], [], []
    idx = np.arange(n)
    for _ in range(n_boot):
        b = d.iloc[rng.choice(idx, size=n, replace=True)]
        err = b["y"] - b["x"]
        maes.append(float(err.abs().mean()))
        rs.append(float(b["y"].corr(b["x"])))
        meds.append(float(err.abs().median()))

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        **point,
        "n_boot": n_boot,
        "mae_lo": float(np.percentile(maes, lo)),
        "mae_hi": float(np.percentile(maes, hi)),
        "r_lo": float(np.percentile(rs, lo)),
        "r_hi": float(np.percentile(rs, hi)),
        "median_abs_err_lo": float(np.percentile(meds, lo)),
        "median_abs_err_hi": float(np.percentile(meds, hi)),
    }


def run_incomplete_knn(
    gses: list[str],
    clocks: list[str],
    out_dir: Path | None = None,
    n_boot: int = 500,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """fail vs knn on incomplete pairs; bootstrap CIs on knn scores."""
    out_dir = Path(out_dir or OUT)
    out_dir.mkdir(parents=True, exist_ok=True)

    cov = coverage(gses, clocks)
    inc = incomplete_rows(cov)
    if inc.empty:
        print("no incomplete clock×GSE pairs")
        return pd.DataFrame(), cov

    rows = []
    for gse, sub in inc.groupby("gse"):
        clocks_g = sub["clock"].tolist()
        for pol in ("fail", "knn"):
            preds = predict(gse, clocks_g, policy=pol)
            tag = "incomplete_feature" if pol == "knn" else "fail_no_score"
            preds = preds.copy()
            preds["label"] = tag
            path = out_dir / f"preds_{gse}_{pol}_incomplete.csv"
            preds.to_csv(path)
            print("wrote", path)

            for clock in clocks_g:
                n = int(preds[clock].notna().sum()) if clock in preds else 0
                frac = float(sub.loc[sub["clock"] == clock, "frac_missing"].iloc[0])
                row = {
                    "gse": gse, "clock": clock, "frac_missing": frac,
                    "policy": pol, "label": tag, "n_scored": n, "official": False,
                }
                if n and pol == "knn":
                    row.update(bootstrap_metrics(
                        preds[clock], preds["age"], n_boot=n_boot, seed=seed,
                    ))
                rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "incomplete_knn_summary.csv", index=False)
    print("wrote", out_dir / "incomplete_knn_summary.csv")
    return summary, cov


def _predict_masked(
    gse: str,
    clocks: list[str],
    policy: str,
    mask_frac: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Like predict(), but randomly set mask_frac of clock CpG cells to NaN first."""
    import pyaging as pya

    cpg, meta = load_mat(gse)
    feat = pd.read_csv(FEAT)
    preds = meta[["age"]].copy()
    preds["policy"] = policy
    preds["gse"] = gse
    preds["mask_frac"] = mask_frac

    for clock in clocks:
        cgs = [
            x for x in feat.loc[feat["clock"] == clock, "feature"].astype(str)
            if x.startswith("cg") and x in cpg.index
        ]
        mat = cpg.loc[cgs].copy()
        if mask_frac > 0 and len(cgs):
            flat = mat.to_numpy(dtype=float, copy=True)
            n_mask = int(round(mask_frac * flat.size))
            if n_mask:
                ij = rng.choice(flat.size, size=n_mask, replace=False)
                flat.ravel()[ij] = np.nan
                mat = pd.DataFrame(flat, index=mat.index, columns=mat.columns)
        X, err = _prepare(mat, meta, cgs, policy)
        if err is not None:
            preds[clock] = np.nan
            continue
        adata = pya.pp.df_to_adata(
            X, metadata_cols=["age", "female"],
            imputer_strategy=("knn" if policy == "knn" else "mean"),
            verbose=False,
        )
        pya.pred.predict_age(adata, [clock], verbose=False)
        preds.loc[adata.obs.index, clock] = adata.obs[clock].values
    return preds


def compare_imputation_bootstrap(
    gse: str,
    clocks: list[str],
    mask_frac: float = 0.05,
    n_boot: int = 500,
    seed: int = 0,
    out_dir: Path | None = None,
) -> pd.DataFrame:
    """Punch holes in a complete matrix; knn vs mean; bootstrap MAE/r (+ Δ)."""
    out_dir = Path(out_dir or OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    # same random holes for both policies (re-seed)
    preds_knn = _predict_masked(
        gse, clocks, "knn", mask_frac, np.random.default_rng(seed),
    )
    preds_mean = _predict_masked(
        gse, clocks, "median_baseline", mask_frac, np.random.default_rng(seed),
    )

    preds_knn.to_csv(out_dir / f"preds_{gse}_mask{mask_frac}_knn.csv")
    preds_mean.to_csv(out_dir / f"preds_{gse}_mask{mask_frac}_no_knn.csv")

    rows = []
    for clock in clocks:
        for name, preds in (("knn", preds_knn), ("no_knn", preds_mean)):
            b = bootstrap_metrics(preds[clock], preds["age"], n_boot=n_boot, seed=seed + 1)
            rows.append({"gse": gse, "clock": clock, "imputer": name,
                         "mask_frac": mask_frac, **b})

        # bootstrap ΔMAE and Δr (knn - no_knn) on paired resamples
        d = pd.concat([
            preds_knn[clock].rename("knn"),
            preds_mean[clock].rename("no_knn"),
            preds_knn["age"].rename("age"),
        ], axis=1).dropna()
        n = len(d)
        rng2 = np.random.default_rng(seed + 2)
        d_mae, d_r = [], []
        idx = np.arange(n)
        for _ in range(n_boot):
            b = d.iloc[rng2.choice(idx, size=n, replace=True)]
            e_k = (b["knn"] - b["age"]).abs().mean()
            e_n = (b["no_knn"] - b["age"]).abs().mean()
            d_mae.append(float(e_k - e_n))
            r_k = float(b["knn"].corr(b["age"]))
            r_n = float(b["no_knn"].corr(b["age"]))
            d_r.append(float(r_k - r_n))
        lo, hi = 2.5, 97.5
        rows.append({
            "gse": gse, "clock": clock, "imputer": "delta_knn_minus_no_knn",
            "mask_frac": mask_frac, "n": n, "n_boot": n_boot,
            "mae": float(np.mean(d_mae)),
            "mae_lo": float(np.percentile(d_mae, lo)),
            "mae_hi": float(np.percentile(d_mae, hi)),
            "r": float(np.mean(d_r)),
            "r_lo": float(np.percentile(d_r, lo)),
            "r_hi": float(np.percentile(d_r, hi)),
        })

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / f"bootstrap_imputer_{gse}_mask{mask_frac}.csv", index=False)
    print("wrote", out_dir / f"bootstrap_imputer_{gse}_mask{mask_frac}.csv")
    return out


def plot_fail_vs_knn(summary: pd.DataFrame, out_path: Path | None = None) -> None:
    if summary.empty:
        return
    for gse in summary["gse"].unique():
        sub = summary[summary["gse"] == gse]
        clocks = sub["clock"].unique().tolist()
        x = np.arange(len(clocks))
        w = 0.35
        fail_n = [
            int(sub[(sub.clock == c) & (sub.policy == "fail")]["n_scored"].iloc[0])
            for c in clocks
        ]
        knn_n = [
            int(sub[(sub.clock == c) & (sub.policy == "knn")]["n_scored"].iloc[0])
            for c in clocks
        ]
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.bar(x - w / 2, fail_n, w, label="fail (no primary age)", color="#b35806")
        ax.bar(x + w / 2, knn_n, w, label="knn incomplete-feature", color="#2c6eab")
        ax.set_xticks(x)
        ax.set_xticklabels(clocks)
        ax.set_ylabel("# samples with a predicted age")
        ax.set_title(f"{gse}: fail vs knn on incomplete clocks")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = OUT / f"policy_n_scored_{gse}.png"
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.show()
        print("wrote", path)


def plot_bootstrap_imputer(boot: pd.DataFrame, out_path: Path | None = None) -> None:
    """Error bars: MAE (± CI) for knn vs no_knn; separate panel for ΔMAE."""
    if boot.empty:
        return
    clocks = [c for c in boot["clock"].unique() if c]
    base = boot[boot["imputer"].isin(["knn", "no_knn"])]
    delta = boot[boot["imputer"] == "delta_knn_minus_no_knn"]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(len(clocks))
    w = 0.35
    for i, imp in enumerate(("no_knn", "knn")):
        sub = base[base["imputer"] == imp].set_index("clock").reindex(clocks)
        y = sub["mae"].values
        yerr = np.vstack([y - sub["mae_lo"].values, sub["mae_hi"].values - y])
        axes[0].bar(
            x + (i - 0.5) * w, y, w, yerr=yerr, capsize=3,
            label=imp, color=("#6b6b6b" if imp == "no_knn" else "#2c6eab"),
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(clocks)
    axes[0].set_ylabel("MAE vs chronological age (y)")
    axes[0].set_title("With vs without knn (95% bootstrap CI)")
    axes[0].legend(fontsize=8)

    d = delta.set_index("clock").reindex(clocks)
    axes[1].axhline(0, color="0.3", lw=1)
    axes[1].errorbar(
        x, d["mae"], yerr=[d["mae"] - d["mae_lo"], d["mae_hi"] - d["mae"]],
        fmt="o", color="#b35806", capsize=4,
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(clocks)
    axes[1].set_ylabel("ΔMAE (knn − no_knn)")
    axes[1].set_title("Does knn change error? (CI crosses 0 → no)")
    fig.tight_layout()
    gse = boot["gse"].iloc[0]
    mf = boot["mask_frac"].iloc[0]
    path = out_path or (OUT / f"bootstrap_imputer_{gse}_mask{mf}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.show()
    print("wrote", path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gse", nargs="+", default=["GSE157131"])
    p.add_argument("--clocks", nargs="+", default=["hannum", "horvath2013"])
    p.add_argument("--complete-gse", default="GSE40279",
                   help="complete matrix used for punch-hole knn vs no_knn")
    p.add_argument("--mask-frac", type=float, default=0.05)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-mask", action="store_true")
    args = p.parse_args()

    summary, _ = run_incomplete_knn(
        args.gse, args.clocks, n_boot=args.n_boot, seed=args.seed,
    )
    print(summary.to_string(index=False))
    plot_fail_vs_knn(summary)

    if not args.skip_mask:
        boot = compare_imputation_bootstrap(
            args.complete_gse, args.clocks,
            mask_frac=args.mask_frac, n_boot=args.n_boot, seed=args.seed,
        )
        print(boot.to_string(index=False))
        plot_bootstrap_imputer(boot)


if __name__ == "__main__":
    main()
