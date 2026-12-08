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

from run_eval import OUT, clock_probe_features, compare, coverage, load_mat

OUT = Path(OUT)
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


def _pct(vals: list[float], alpha: float = 0.05) -> tuple[float, float]:
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return float(np.percentile(vals, lo)), float(np.percentile(vals, hi))


def bootstrap_metrics(
    pred: pd.Series, age: pd.Series, n_boot: int = 500, seed: int = 0, alpha: float = 0.05,
) -> dict:
    d = pd.concat([pred.rename("y"), age.rename("x")], axis=1).dropna()
    n, point = len(d), metrics_vs_age(d["y"], d["x"])
    if n < 10:
        return {**point, "n_boot": 0, "mae_lo": np.nan, "mae_hi": np.nan,
                "r_lo": np.nan, "r_hi": np.nan}
    rng, idx = np.random.default_rng(seed), np.arange(n)
    maes, rs, meds = [], [], []
    for _ in range(n_boot):
        b = d.iloc[rng.choice(idx, size=n, replace=True)]
        err = b["y"] - b["x"]
        maes.append(float(err.abs().mean()))
        rs.append(float(b["y"].corr(b["x"])))
        meds.append(float(err.abs().median()))
    mae_lo, mae_hi = _pct(maes, alpha)
    r_lo, r_hi = _pct(rs, alpha)
    med_lo, med_hi = _pct(meds, alpha)
    return {
        **point, "n_boot": n_boot,
        "mae_lo": mae_lo, "mae_hi": mae_hi, "r_lo": r_lo, "r_hi": r_hi,
        "median_abs_err_lo": med_lo, "median_abs_err_hi": med_hi,
    }


def _boot_paired_delta(
    alt: pd.Series, base: pd.Series, age: pd.Series, n_boot: int, seed: int,
) -> dict:
    """Bootstrap mean(MAE_alt - MAE_base) and mean(r_alt - r_base)."""
    d = pd.concat([alt.rename("alt"), base.rename("base"), age.rename("age")], axis=1).dropna()
    n = len(d)
    rng, idx = np.random.default_rng(seed), np.arange(n)
    d_mae, d_r = [], []
    for _ in range(n_boot):
        b = d.iloc[rng.choice(idx, size=n, replace=True)]
        d_mae.append(float(
            (b["alt"] - b["age"]).abs().mean() - (b["base"] - b["age"]).abs().mean()
        ))
        d_r.append(float(b["alt"].corr(b["age"]) - b["base"].corr(b["age"])))
    mae_lo, mae_hi = _pct(d_mae)
    r_lo, r_hi = _pct(d_r)
    return {
        "n": n, "n_boot": n_boot,
        "mae": float(np.mean(d_mae)), "mae_lo": mae_lo, "mae_hi": mae_hi,
        "ci_excludes_0": bool(mae_lo > 0 or mae_hi < 0),
        "r": float(np.mean(d_r)), "r_lo": r_lo, "r_hi": r_hi,
    }


def _clock_cpgs(clock: str, present: pd.Index | None = None) -> list[str]:
    cgs = clock_probe_features(clock)
    return [c for c in cgs if c in present] if present is not None else cgs


def _meta_frame(meta: pd.DataFrame) -> pd.DataFrame:
    out = meta[["age"]].copy()
    out["female"] = meta["sex"].astype(str).str.lower().eq("female").astype(float)
    return out


def _donor_medians(donor_gse: str, cgs: list[str]) -> pd.Series:
    cpg, _ = load_mat(donor_gse)
    have = [c for c in cgs if c in cpg.index]
    return cpg.loc[have].median(axis=1) if have else pd.Series(dtype=float)


def _score(X: pd.DataFrame, clock: str, imputer: str) -> pd.Series:
    import pyaging as pya
    adata = pya.pp.df_to_adata(
        X, metadata_cols=["age", "female"], imputer_strategy=imputer, verbose=False,
    )
    pya.pred.predict_age(adata, [clock], verbose=False)
    return adata.obs[clock]


def _log(verbose: bool, *args) -> None:
    if verbose:
        print(*args)


def predict_incomplete(
    gse: str, clocks: list[str], fill: str, donor_gse: str = "GSE40279",
) -> pd.DataFrame:
    """Score incomplete clocks; fill missing features so ages are comparable."""
    if fill not in INCOMPLETE_FILLS:
        raise ValueError(f"fill must be one of {INCOMPLETE_FILLS}, got {fill!r}")

    cpg, meta = load_mat(gse)
    meta_x = _meta_frame(meta)
    preds = meta[["age"]].copy()
    preds["gse"], preds["fill"] = gse, fill
    preds["label"], preds["official"] = "incomplete_feature", False

    needed = sorted({c for clock in clocks for c in _clock_cpgs(clock)})
    donor = _donor_medians(donor_gse, needed) if fill == "donor_median" else None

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
        scored = _score(X, clock, "median")
        preds.loc[scored.index, clock] = scored.values
    return preds


def run_incomplete_fills(
    gses: list[str],
    clocks: list[str],
    fills: tuple[str, ...] = INCOMPLETE_FILLS,
    donor_gse: str = "GSE40279",
    out_dir: Path | None = None,
    n_boot: int = 500,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = Path(out_dir or OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    cov = coverage(gses, clocks)
    inc = incomplete_rows(cov)
    if inc.empty:
        _log(verbose, "no incomplete clock×GSE pairs")
        return pd.DataFrame(), cov

    rows, base = [], "packaged_median"
    for gse, sub in inc.groupby("gse"):
        clocks_g = sub["clock"].tolist()
        pred_by_fill = {}
        for fill in fills:
            preds = predict_incomplete(gse, clocks_g, fill=fill, donor_gse=donor_gse)
            pred_by_fill[fill] = preds
            path = out_dir / f"preds_{gse}_{fill}_incomplete.csv"
            preds.to_csv(path)
            _log(verbose, "wrote", path)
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

        if base not in pred_by_fill:
            continue
        for fill in fills:
            if fill == base:
                continue
            for clock in clocks_g:
                delta = _boot_paired_delta(
                    pred_by_fill[fill][clock], pred_by_fill[base][clock],
                    pred_by_fill[base]["age"], n_boot=n_boot, seed=seed + 3,
                )
                rows.append({
                    "gse": gse, "clock": clock,
                    "frac_missing": float(sub.loc[sub["clock"] == clock, "frac_missing"].iloc[0]),
                    "fill": f"delta_{fill}_minus_{base}",
                    "label": "incomplete_delta",
                    "n_scored": delta["n"], "official": False, **delta,
                })

    summary = pd.DataFrame(rows)
    path = out_dir / "incomplete_fill_summary.csv"
    summary.to_csv(path, index=False)
    _log(verbose, "wrote", path)
    return summary, cov


def _mask_cells(mat: pd.DataFrame, mask_frac: float, rng: np.random.Generator) -> pd.DataFrame:
    vals = np.ascontiguousarray(mat.to_numpy(dtype=np.float64, copy=True))
    n_mask = int(round(mask_frac * vals.size))
    if n_mask <= 0:
        return mat.copy()
    vals.flat[rng.choice(vals.size, size=n_mask, replace=False)] = np.nan
    return pd.DataFrame(vals, index=mat.index, columns=mat.columns)


def _predict_masked(
    gse: str, clocks: list[str], imputer: str, mask_frac: float, rng: np.random.Generator,
) -> pd.DataFrame:
    if imputer not in ("knn", "median", "mean"):
        raise ValueError(f"imputer must be knn|median|mean, got {imputer!r}")
    cpg, meta = load_mat(gse)
    meta_x = _meta_frame(meta)
    preds = meta[["age"]].copy()
    preds["imputer"], preds["gse"], preds["mask_frac"] = imputer, gse, mask_frac
    for clock in clocks:
        cgs = _clock_cpgs(clock, present=cpg.index)
        mat = _mask_cells(cpg.loc[cgs], mask_frac, rng) if mask_frac > 0 else cpg.loc[cgs].copy()
        if mask_frac > 0 and int(np.isnan(mat.to_numpy()).sum()) == 0:
            raise RuntimeError(f"mask_frac={mask_frac} produced 0 NaNs for {clock}")
        scored = _score(mat.T.join(meta_x, how="inner"), clock, imputer)
        preds.loc[scored.index, clock] = scored.values
    return preds


def compare_imputation_bootstrap(
    gse: str,
    clocks: list[str],
    mask_frac: float = 0.05,
    n_boot: int = 500,
    seed: int = 0,
    out_dir: Path | None = None,
    imputers: tuple[str, str] = ("knn", "median"),
    write_preds: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    out_dir = Path(out_dir or OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    a, b = imputers
    preds_a = _predict_masked(gse, clocks, a, mask_frac, np.random.default_rng(seed))
    preds_b = _predict_masked(gse, clocks, b, mask_frac, np.random.default_rng(seed))
    if write_preds:
        preds_a.to_csv(out_dir / f"preds_{gse}_mask{mask_frac}_seed{seed}_{a}.csv")
        preds_b.to_csv(out_dir / f"preds_{gse}_mask{mask_frac}_seed{seed}_{b}.csv")

    rows = []
    for clock in clocks:
        for name, preds in ((a, preds_a), (b, preds_b)):
            met = bootstrap_metrics(preds[clock], preds["age"], n_boot=n_boot, seed=seed + 1)
            rows.append({
                "gse": gse, "clock": clock, "imputer": name,
                "mask_frac": mask_frac, "seed": seed, **met,
            })
        delta = _boot_paired_delta(
            preds_a[clock], preds_b[clock], preds_a["age"], n_boot=n_boot, seed=seed + 2,
        )
        rows.append({
            "gse": gse, "clock": clock, "imputer": f"delta_{a}_minus_{b}",
            "mask_frac": mask_frac, "seed": seed, **delta,
        })

    out = pd.DataFrame(rows)
    path = out_dir / f"bootstrap_imputer_{gse}_mask{mask_frac}_seed{seed}.csv"
    out.to_csv(path, index=False)
    _log(verbose, "wrote", path)
    return out


def _grid_agg(sub: pd.DataFrame, clock: str, mask_frac: float | None, imputer: str) -> dict:
    mae = sub["mae"].astype(float)
    excludes = sub["ci_excludes_0"].astype(bool) if "ci_excludes_0" in sub else (
        (sub["mae_lo"].astype(float) > 0) | (sub["mae_hi"].astype(float) < 0)
    )
    return {
        "clock": clock,
        "mask_frac": np.nan if mask_frac is None else float(mask_frac),
        "n_runs": int(len(sub)),
        "mean_delta_mae": float(mae.mean()),
        "sd_delta_mae": float(mae.std(ddof=0)) if len(sub) > 1 else 0.0,
        "frac_ci_excludes_0": float(excludes.mean()),
        "frac_mean_delta_neg": float((mae < 0).mean()),
        "imputer": imputer,
    }


def summarize_imputer_grid(detail: pd.DataFrame) -> pd.DataFrame:
    if detail.empty:
        return detail
    delta = detail[detail["imputer"].astype(str).str.startswith("delta_")].copy()
    if delta.empty:
        return pd.DataFrame()
    rows = []
    for (clock, mask_frac), sub in delta.groupby(["clock", "mask_frac"], sort=True):
        rows.append(_grid_agg(sub, clock, float(mask_frac), sub["imputer"].iloc[0]))
    for clock, sub in delta.groupby("clock", sort=True):
        rows.append(_grid_agg(sub, clock, None, sub["imputer"].iloc[0]))
    return pd.DataFrame(rows)


def compare_imputation_grid(
    gse: str,
    clocks: list[str],
    mask_fracs: list[float] | tuple[float, ...] = (0.05, 0.10, 0.20),
    seeds: list[int] | tuple[int, ...] = (0, 1, 2, 3, 4),
    n_boot: int = 200,
    out_dir: Path | None = None,
    imputers: tuple[str, str] = ("knn", "median"),
    write_preds: bool = False,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = Path(out_dir or OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = [
        compare_imputation_bootstrap(
            gse, clocks, mask_frac=float(mf), n_boot=n_boot, seed=int(seed),
            out_dir=out_dir, imputers=imputers, write_preds=write_preds, verbose=verbose,
        )
        for seed in seeds for mf in mask_fracs
    ]
    detail = pd.concat(parts, ignore_index=True)
    detail_path = out_dir / f"bootstrap_imputer_grid_{gse}.csv"
    detail.to_csv(detail_path, index=False)
    _log(verbose, "wrote", detail_path)
    summary = summarize_imputer_grid(detail)
    summary_path = out_dir / f"bootstrap_imputer_grid_summary_{gse}.csv"
    summary.to_csv(summary_path, index=False)
    _log(verbose, "wrote", summary_path)
    return detail, summary


def plot_incomplete_fills(
    summary: pd.DataFrame, out_path: Path | None = None, verbose: bool = True,
) -> None:
    if summary.empty:
        return
    base = summary[summary["fill"].isin(INCOMPLETE_FILLS)]
    if base.empty:
        return
    colors = {"packaged_median": "#2c6eab", "zero": "#b35806", "donor_median": "#1b9e77"}
    for gse in base["gse"].unique():
        sub = base[base["gse"] == gse]
        clocks = sub["clock"].unique().tolist()
        fills = [f for f in INCOMPLETE_FILLS if f in sub["fill"].values]
        x, w = np.arange(len(clocks)), 0.8 / max(len(fills), 1)
        fig, ax = plt.subplots(figsize=(7, 3.6))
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
        _log(verbose, "wrote", path)


def plot_bootstrap_imputer(
    boot: pd.DataFrame, out_path: Path | None = None, verbose: bool = True,
) -> None:
    if boot.empty:
        return
    clocks = [c for c in boot["clock"].unique() if c]
    is_delta = boot["imputer"].astype(str).str.startswith("delta_")
    delta, base = boot[is_delta], boot[~is_delta]
    imps = [i for i in base["imputer"].unique().tolist() if i]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x, w = np.arange(len(clocks)), 0.35
    colors = {"knn": "#2c6eab", "median": "#6b6b6b", "mean": "#b35806"}
    for i, imp in enumerate(imps[:2]):
        s = base[base["imputer"] == imp].set_index("clock").reindex(clocks)
        y = s["mae"].values
        yerr = np.vstack([y - s["mae_lo"].values, s["mae_hi"].values - y])
        axes[0].bar(x + (i - 0.5) * w, y, w, yerr=yerr, capsize=3,
                    label=imp, color=colors.get(imp, "#444444"))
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
        axes[1].set_ylabel(f"delta MAE ({delta['imputer'].iloc[0]})")
        axes[1].set_title("Does imputer choice change error?")
    fig.tight_layout()
    path = out_path or (
        OUT / f"bootstrap_imputer_{boot['gse'].iloc[0]}_mask{boot['mask_frac'].iloc[0]}.png"
    )
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.show()
    _log(verbose, "wrote", path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gse", nargs="+", default=["GSE157131"])
    p.add_argument("--clocks", nargs="+", default=["hannum", "horvath2013"])
    p.add_argument("--complete-gse", default="GSE40279")
    p.add_argument("--donor-gse", default="GSE40279")
    p.add_argument("--mask-frac", type=float, default=None)
    p.add_argument("--mask-fracs", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--write-preds", action="store_true")
    p.add_argument("--skip-mask", action="store_true")
    p.add_argument("--skip-incomplete", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.skip_incomplete:
        summary, _ = run_incomplete_fills(
            args.gse, args.clocks, donor_gse=args.donor_gse,
            n_boot=args.n_boot, seed=args.seed,
        )
        print(summary.to_string(index=False))
        plot_incomplete_fills(summary)

    if args.skip_mask:
        return
    if args.mask_frac is not None and args.mask_fracs is None and args.seeds is None:
        boot = compare_imputation_bootstrap(
            args.complete_gse, args.clocks,
            mask_frac=args.mask_frac, n_boot=args.n_boot, seed=args.seed, write_preds=True,
        )
        print(boot.to_string(index=False))
        plot_bootstrap_imputer(boot)
        return

    mask_fracs = (
        [float(v) for v in args.mask_fracs] if args.mask_fracs
        else ([args.mask_frac] if args.mask_frac is not None else [0.05, 0.10, 0.20])
    )
    seeds = [int(v) for v in args.seeds] if args.seeds else [0, 1, 2, 3, 4]
    detail, grid_summary = compare_imputation_grid(
        args.complete_gse, args.clocks,
        mask_fracs=mask_fracs, seeds=seeds, n_boot=args.n_boot,
        write_preds=args.write_preds,
    )
    print(grid_summary.to_string(index=False))
    mid = mask_fracs[len(mask_fracs) // 2]
    one = detail[(detail["seed"] == seeds[0]) & (detail["mask_frac"] == mid)]
    if not one.empty:
        plot_bootstrap_imputer(one)


if __name__ == "__main__":
    main()
