"""Incomplete-clock fills + bootstrap imputer stress test.

Platform gaps (EPIC vs 450K clocks): compare fill strategies that still produce
ages (packaged pyaging medians, zeros, donor medians from a complete GSE).

Cell imputers: punch holes on a complete GSE, compare knn vs median with
bootstrap CIs on MAE / r.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_eval import FEAT, OUT, compare, coverage, load_mat

OUT = Path(OUT)

# Fills that still return an age when clock CpGs are absent as rows.
INCOMPLETE_FILLS = ("packaged_median", "zero", "donor_median")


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


def _clock_cpgs(clock: str, present: pd.Index | None = None) -> list[str]:
    feat = pd.read_csv(FEAT)
    cgs = [
        x for x in feat.loc[feat["clock"] == clock, "feature"].astype(str)
        if x.startswith("cg")
    ]
    if present is not None:
        return [c for c in cgs if c in present]
    return cgs


def _meta_frame(meta: pd.DataFrame) -> pd.DataFrame:
    out = meta[["age"]].copy()
    out["female"] = meta["sex"].astype(str).str.lower().eq("female").astype(float)
    return out


def _donor_medians(donor_gse: str, cgs: list[str]) -> pd.Series:
    """Per CpG median beta from a complete donor matrix (NaN if CpG absent)."""
    cpg, _ = load_mat(donor_gse)
    have = [c for c in cgs if c in cpg.index]
    if not have:
        return pd.Series(dtype=float)
    return cpg.loc[have].median(axis=1)


def predict_incomplete(
    gse: str,
    clocks: list[str],
    fill: str,
    donor_gse: str = "GSE40279",
) -> pd.DataFrame:
    """Score incomplete clocks; fill missing *features* so ages are comparable.

    packaged_median: omit missing rows; pyaging inserts packaged CpG medians.
    zero: insert missing CpGs as 0.
    donor_median: insert missing CpGs as medians from donor_gse.
    """
    import pyaging as pya

    if fill not in INCOMPLETE_FILLS:
        raise ValueError(f"fill must be one of {INCOMPLETE_FILLS}, got {fill!r}")

    cpg, meta = load_mat(gse)
    meta_x = _meta_frame(meta)
    preds = meta[["age"]].copy()
    preds["gse"] = gse
    preds["fill"] = fill
    preds["label"] = "incomplete_feature"
    preds["official"] = False

    all_needed: list[str] = []
    for clock in clocks:
        all_needed.extend(_clock_cpgs(clock))
    donor = (
        _donor_medians(donor_gse, sorted(set(all_needed)))
        if fill == "donor_median" else None
    )

    for clock in clocks:
        cgs = _clock_cpgs(clock)
        have = [c for c in cgs if c in cpg.index]
        miss = [c for c in cgs if c not in cpg.index]
        X = cpg.loc[have].T.join(meta_x, how="inner")

        if fill == "zero":
            for c in miss:
                X[c] = 0.0
        elif fill == "donor_median":
            for c in miss:
                X[c] = float(donor[c]) if c in donor.index and np.isfinite(donor[c]) else 0.0
        # packaged_median: leave miss out; predict_age fills from packaged medians

        adata = pya.pp.df_to_adata(
            X, metadata_cols=["age", "female"],
            imputer_strategy="median",
            verbose=False,
        )
        pya.pred.predict_age(adata, [clock], verbose=False)
        preds.loc[adata.obs.index, clock] = adata.obs[clock].values
    return preds


def run_incomplete_fills(
    gses: list[str],
    clocks: list[str],
    fills: tuple[str, ...] = INCOMPLETE_FILLS,
    donor_gse: str = "GSE40279",
    out_dir: Path | None = None,
    n_boot: int = 500,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare fill strategies on incomplete clock×GSE pairs (all return ages)."""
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
        pred_by_fill = {}
        for fill in fills:
            preds = predict_incomplete(gse, clocks_g, fill=fill, donor_gse=donor_gse)
            pred_by_fill[fill] = preds
            path = out_dir / f"preds_{gse}_{fill}_incomplete.csv"
            preds.to_csv(path)
            print("wrote", path)

            for clock in clocks_g:
                n = int(preds[clock].notna().sum()) if clock in preds else 0
                frac = float(sub.loc[sub["clock"] == clock, "frac_missing"].iloc[0])
                row = {
                    "gse": gse, "clock": clock, "frac_missing": frac,
                    "fill": fill, "label": "incomplete_feature",
                    "n_scored": n, "official": False,
                }
                if n:
                    row.update(bootstrap_metrics(
                        preds[clock], preds["age"], n_boot=n_boot, seed=seed,
                    ))
                rows.append(row)

        # paired Δ vs packaged_median (baseline continue policy)
        base = "packaged_median"
        if base in pred_by_fill:
            for fill in fills:
                if fill == base:
                    continue
                for clock in clocks_g:
                    d = pd.concat([
                        pred_by_fill[fill][clock].rename("alt"),
                        pred_by_fill[base][clock].rename("base"),
                        pred_by_fill[base]["age"].rename("age"),
                    ], axis=1).dropna()
                    n = len(d)
                    rng = np.random.default_rng(seed + 3)
                    d_mae, d_r = [], []
                    idx = np.arange(n)
                    for _ in range(n_boot):
                        b = d.iloc[rng.choice(idx, size=n, replace=True)]
                        d_mae.append(float(
                            (b["alt"] - b["age"]).abs().mean()
                            - (b["base"] - b["age"]).abs().mean()
                        ))
                        d_r.append(float(
                            b["alt"].corr(b["age"]) - b["base"].corr(b["age"])
                        ))
                    rows.append({
                        "gse": gse, "clock": clock,
                        "frac_missing": float(
                            sub.loc[sub["clock"] == clock, "frac_missing"].iloc[0]
                        ),
                        "fill": f"delta_{fill}_minus_{base}",
                        "label": "incomplete_delta",
                        "n_scored": n, "official": False, "n": n, "n_boot": n_boot,
                        "mae": float(np.mean(d_mae)),
                        "mae_lo": float(np.percentile(d_mae, 2.5)),
                        "mae_hi": float(np.percentile(d_mae, 97.5)),
                        "r": float(np.mean(d_r)),
                        "r_lo": float(np.percentile(d_r, 2.5)),
                        "r_hi": float(np.percentile(d_r, 97.5)),
                    })

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "incomplete_fill_summary.csv", index=False)
    print("wrote", out_dir / "incomplete_fill_summary.csv")
    return summary, cov


def _mask_cells(mat: pd.DataFrame, mask_frac: float, rng: np.random.Generator) -> pd.DataFrame:
    """Set a random fraction of cells to NaN (writes in place on a contiguous copy)."""
    vals = np.ascontiguousarray(mat.to_numpy(dtype=np.float64, copy=True))
    n_mask = int(round(mask_frac * vals.size))
    if n_mask <= 0:
        return mat.copy()
    idx = rng.choice(vals.size, size=n_mask, replace=False)
    vals.flat[idx] = np.nan
    return pd.DataFrame(vals, index=mat.index, columns=mat.columns)


def _predict_masked(
    gse: str,
    clocks: list[str],
    imputer: str,
    mask_frac: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Score after punching holes; imputer is pyaging knn|median|mean."""
    import pyaging as pya

    if imputer not in ("knn", "median", "mean"):
        raise ValueError(f"imputer must be knn|median|mean, got {imputer!r}")

    cpg, meta = load_mat(gse)
    meta_x = _meta_frame(meta)
    preds = meta[["age"]].copy()
    preds["imputer"] = imputer
    preds["gse"] = gse
    preds["mask_frac"] = mask_frac

    for clock in clocks:
        cgs = _clock_cpgs(clock, present=cpg.index)
        mat = _mask_cells(cpg.loc[cgs], mask_frac, rng) if mask_frac > 0 else cpg.loc[cgs].copy()
        n_nan = int(np.isnan(mat.to_numpy()).sum())
        if mask_frac > 0 and n_nan == 0:
            raise RuntimeError(
                f"mask_frac={mask_frac} produced 0 NaNs for {clock}; mask write failed"
            )
        X = mat.T.join(meta_x, how="inner")
        adata = pya.pp.df_to_adata(
            X, metadata_cols=["age", "female"],
            imputer_strategy=imputer,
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
    imputers: tuple[str, str] = ("knn", "median"),
) -> pd.DataFrame:
    """Punch holes in a complete matrix; compare imputers; bootstrap MAE/r (+ Δ)."""
    out_dir = Path(out_dir or OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    a, b = imputers
    preds_a = _predict_masked(gse, clocks, a, mask_frac, np.random.default_rng(seed))
    preds_b = _predict_masked(gse, clocks, b, mask_frac, np.random.default_rng(seed))

    preds_a.to_csv(out_dir / f"preds_{gse}_mask{mask_frac}_{a}.csv")
    preds_b.to_csv(out_dir / f"preds_{gse}_mask{mask_frac}_{b}.csv")

    rows = []
    for clock in clocks:
        for name, preds in ((a, preds_a), (b, preds_b)):
            met = bootstrap_metrics(preds[clock], preds["age"], n_boot=n_boot, seed=seed + 1)
            rows.append({"gse": gse, "clock": clock, "imputer": name,
                         "mask_frac": mask_frac, **met})

        d = pd.concat([
            preds_a[clock].rename("a"),
            preds_b[clock].rename("b"),
            preds_a["age"].rename("age"),
        ], axis=1).dropna()
        n = len(d)
        rng2 = np.random.default_rng(seed + 2)
        d_mae, d_r = [], []
        idx = np.arange(n)
        for _ in range(n_boot):
            samp = d.iloc[rng2.choice(idx, size=n, replace=True)]
            e_a = (samp["a"] - samp["age"]).abs().mean()
            e_b = (samp["b"] - samp["age"]).abs().mean()
            d_mae.append(float(e_a - e_b))
            d_r.append(float(samp["a"].corr(samp["age"]) - samp["b"].corr(samp["age"])))
        rows.append({
            "gse": gse, "clock": clock, "imputer": f"delta_{a}_minus_{b}",
            "mask_frac": mask_frac, "n": n, "n_boot": n_boot,
            "mae": float(np.mean(d_mae)),
            "mae_lo": float(np.percentile(d_mae, 2.5)),
            "mae_hi": float(np.percentile(d_mae, 97.5)),
            "r": float(np.mean(d_r)),
            "r_lo": float(np.percentile(d_r, 2.5)),
            "r_hi": float(np.percentile(d_r, 97.5)),
        })

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / f"bootstrap_imputer_{gse}_mask{mask_frac}.csv", index=False)
    print("wrote", out_dir / f"bootstrap_imputer_{gse}_mask{mask_frac}.csv")
    return out


def plot_incomplete_fills(summary: pd.DataFrame, out_path: Path | None = None) -> None:
    """MAE (± CI) per fill strategy on incomplete clocks."""
    if summary.empty:
        return
    base = summary[summary["fill"].isin(INCOMPLETE_FILLS)]
    if base.empty:
        return
    for gse in base["gse"].unique():
        sub = base[base["gse"] == gse]
        clocks = sub["clock"].unique().tolist()
        fills = [f for f in INCOMPLETE_FILLS if f in sub["fill"].values]
        x = np.arange(len(clocks))
        w = 0.8 / max(len(fills), 1)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        colors = {"packaged_median": "#2c6eab", "zero": "#b35806", "donor_median": "#1b9e77"}
        for i, fill in enumerate(fills):
            s = sub[sub["fill"] == fill].set_index("clock").reindex(clocks)
            y = s["mae"].to_numpy(dtype=float)
            yerr = np.vstack([y - s["mae_lo"].to_numpy(dtype=float),
                              s["mae_hi"].to_numpy(dtype=float) - y])
            ax.bar(x + (i - (len(fills) - 1) / 2) * w, y, w, yerr=yerr, capsize=3,
                   label=fill, color=colors.get(fill, "#6b6b6b"))
        ax.set_xticks(x)
        ax.set_xticklabels(clocks)
        ax.set_ylabel("MAE vs chronological age (y)")
        ax.set_title(f"{gse}: incomplete fills (not official ages)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = out_path or (OUT / f"incomplete_fills_mae_{gse}.png")
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.show()
        print("wrote", path)


def plot_bootstrap_imputer(boot: pd.DataFrame, out_path: Path | None = None) -> None:
    """MAE (± CI) for two imputers; panel for paired ΔMAE."""
    if boot.empty:
        return
    clocks = [c for c in boot["clock"].unique() if c]
    delta = boot[boot["imputer"].astype(str).str.startswith("delta_")]
    base = boot[~boot["imputer"].astype(str).str.startswith("delta_")]
    imps = [i for i in base["imputer"].unique().tolist() if i]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(len(clocks))
    w = 0.35
    colors = {"knn": "#2c6eab", "median": "#6b6b6b", "mean": "#b35806"}
    for i, imp in enumerate(imps[:2]):
        sub = base[base["imputer"] == imp].set_index("clock").reindex(clocks)
        y = sub["mae"].values
        yerr = np.vstack([y - sub["mae_lo"].values, sub["mae_hi"].values - y])
        axes[0].bar(
            x + (i - 0.5) * w, y, w, yerr=yerr, capsize=3,
            label=imp, color=colors.get(imp, "#444444"),
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(clocks)
    axes[0].set_ylabel("MAE vs chronological age (y)")
    axes[0].set_title("Cell imputers after random mask (95% CI)")
    axes[0].legend(fontsize=8)

    if not delta.empty:
        d = delta.set_index("clock").reindex(clocks)
        axes[1].axhline(0, color="0.3", lw=1)
        axes[1].errorbar(
            x, d["mae"], yerr=[d["mae"] - d["mae_lo"], d["mae_hi"] - d["mae"]],
            fmt="o", color="#b35806", capsize=4,
        )
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(clocks)
        axes[1].set_ylabel(f"ΔMAE ({delta['imputer'].iloc[0]})")
        axes[1].set_title("Does imputer choice change error?")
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
                   help="complete matrix for punch-hole knn vs median")
    p.add_argument("--donor-gse", default="GSE40279",
                   help="donor for donor_median fill on incomplete clocks")
    p.add_argument("--mask-frac", type=float, default=0.05)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-mask", action="store_true")
    p.add_argument("--skip-incomplete", action="store_true")
    args = p.parse_args()

    if not args.skip_incomplete:
        summary, _ = run_incomplete_fills(
            args.gse, args.clocks, donor_gse=args.donor_gse,
            n_boot=args.n_boot, seed=args.seed,
        )
        print(summary.to_string(index=False))
        plot_incomplete_fills(summary)

    if not args.skip_mask:
        boot = compare_imputation_bootstrap(
            args.complete_gse, args.clocks,
            mask_frac=args.mask_frac, n_boot=args.n_boot, seed=args.seed,
        )
        print(boot.to_string(index=False))
        plot_bootstrap_imputer(boot)


if __name__ == "__main__":
    main()
