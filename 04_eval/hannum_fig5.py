#!/usr/bin/env python3
"""Replicate Hannum et al. 2013 Figure 5 panels A–E on GSE40279.

Paper definitions (Mol Cell 2013; Fig 5 / Experimental Procedures):
- Expected methylation mean: population fit of beta vs age (we use OLS mean).
- Deviance: squared distance of an individual from that expected mean.
- Young / old: bottom / top 10% of chronological age.
- Association: nested linear models + F-test. Paper covariates included gender,
  BMI, diabetes, ethnicity, batch. Public GSE40279 has age, gender, ethnicity,
  plate (batch) only — BMI/diabetes are not deposited; we use what is available
  and label the gap.

Example marker in the paper figure: cg24724428.
"""
from __future__ import annotations

import gzip
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHARED = Path("/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry")
DATA = SHARED / "data"
STD = DATA / "02_standardized"
OUT = SHARED / "results" / "eval"
LOCAL_RAW = ROOT / "data" / "01_raw"

EXAMPLE_CPG = "cg24724428"
AGE_TAIL = 0.10  # young / old = bottom / top 10%


def _series_matrix_path(gse: str = "GSE40279") -> Path:
    for base in (DATA / "01_raw", LOCAL_RAW, SHARED / "data" / "01_raw"):
        p = base / gse / f"{gse}_series_matrix.txt.gz"
        if p.exists():
            return p
    raise FileNotFoundError(f"No series matrix for {gse}")


def load_geo_sample_meta(gse: str = "GSE40279") -> pd.DataFrame:
    """Parse age / gender / ethnicity / plate from the GEO series-matrix header."""
    path = _series_matrix_path(gse)
    rows: dict[str, list[str]] = {}
    ids: list[str] | None = None
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                ids = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                key = vals[0].split(":", 1)[0].strip().lower() if vals else ""
                rows[key] = [v.split(":", 1)[-1].strip() if ":" in v else v for v in vals]
            elif line.startswith("!series_matrix_table_begin"):
                break
    if not ids:
        raise ValueError("Missing Sample_geo_accession in series matrix")
    meta = pd.DataFrame({"ID": ids})
    if "age (y)" in rows:
        meta["age"] = pd.to_numeric(rows["age (y)"], errors="coerce")
    elif "age" in rows:
        meta["age"] = pd.to_numeric(rows["age"], errors="coerce")
    else:
        raise ValueError("No age characteristic in series matrix")
    if "gender" in rows:
        meta["sex"] = pd.Series(rows["gender"]).str.lower().map({"f": "female", "m": "male",
                                                                "female": "female", "male": "male"})
    if "ethnicity" in rows:
        meta["ethnicity"] = rows["ethnicity"]
    if "plate" in rows:
        meta["plate"] = rows["plate"]
    return meta.set_index("ID")


def load_beta_and_meta(gse: str = "GSE40279") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prefer standardized pickle; fall back to full series-matrix table."""
    pkl = STD / gse / "methylation.pkl"
    meta_csv = STD / gse / "std_meta.csv"
    if pkl.exists() and meta_csv.exists():
        with open(pkl, "rb") as f:
            cpg = pickle.load(f)["CpG"]
        meta = pd.read_csv(meta_csv).set_index("ID")
        meta["age"] = pd.to_numeric(meta["age"], errors="coerce")
        # Enrich with plate/ethnicity from GEO if missing (needed for covariates).
        geo = load_geo_sample_meta(gse)
        for col in ("plate", "ethnicity", "sex"):
            if col not in meta.columns and col in geo.columns:
                meta[col] = geo[col]
            elif col in meta.columns and meta[col].isna().all() and col in geo.columns:
                meta[col] = geo[col]
        return cpg, meta

    path = _series_matrix_path(gse)
    meta = load_geo_sample_meta(gse)
    # Full table load (≈2–3 GB float); OK on a compute node.
    table = pd.read_csv(path, sep="\t", compression="gzip", comment="!", skiprows=0)
    # pandas still reads ! lines if skip fails; locate ID_REF header manually if needed.
    if "ID_REF" not in table.columns:
        with gzip.open(path, "rt") as f:
            for i, line in enumerate(f):
                if line.startswith("!series_matrix_table_begin"):
                    table = pd.read_csv(path, sep="\t", compression="gzip", skiprows=i + 1)
                    break
    table = table.rename(columns={table.columns[0]: "ID_REF"}).set_index("ID_REF")
    # Drop footer row if present.
    table = table.apply(pd.to_numeric, errors="coerce")
    table = table.dropna(how="all")
    return table, meta


def extract_cpg_from_series(cpg_id: str, gse: str = "GSE40279") -> pd.Series:
    """Stream one CpG row from the gzipped series matrix (no full load)."""
    path = _series_matrix_path(gse)
    with gzip.open(path, "rt") as f:
        header = None
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                header = next(f).rstrip("\n").split("\t")
                ids = [h.strip().strip('"') for h in header[1:]]
                break
        if header is None:
            raise ValueError("table begin not found")
        target = cpg_id.strip().strip('"')
        for line in f:
            if line.startswith("!series_matrix_table_end"):
                break
            parts = line.rstrip("\n").split("\t")
            rid = parts[0].strip().strip('"')
            if rid == target:
                vals = pd.to_numeric(parts[1:], errors="coerce")
                return pd.Series(vals, index=ids, name=target)
    raise KeyError(f"{cpg_id} not found in {path}")


def young_old_masks(age: pd.Series, tail: float = AGE_TAIL) -> tuple[pd.Series, pd.Series]:
    lo = age.quantile(tail)
    hi = age.quantile(1.0 - tail)
    return age <= lo, age >= hi


def fit_mean_and_deviance(beta: pd.Series, age: pd.Series) -> pd.DataFrame:
    """OLS mean vs age; deviance = (beta - mu_hat)^2. Returns aligned frame."""
    d = pd.concat([beta.rename("beta"), age.rename("age")], axis=1).dropna()
    x = d["age"].to_numpy(dtype=float)
    y = d["beta"].to_numpy(dtype=float)
    coef = np.polyfit(x, y, 1)
    mu = coef[0] * x + coef[1]
    d = d.copy()
    d["mu"] = mu
    d["deviance"] = (y - mu) ** 2
    d["sqrt_deviance"] = np.sqrt(d["deviance"])
    return d


def _design_matrix(
    meta: pd.DataFrame, include_age: bool, use_batch_ethnicity: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Build covariate design.

    Default: intercept + age + sex. Plate/ethnicity dummies are optional — they
    are numerically fragile on some probes and GEO lacks BMI/diabetes anyway.
    """
    n = len(meta)
    cols = [np.ones(n)]
    names = ["intercept"]
    if include_age:
        cols.append(meta["age"].to_numpy(dtype=float))
        names.append("age")
    if "sex" in meta.columns:
        female = meta["sex"].astype(str).str.lower().eq("female").astype(float).to_numpy()
        cols.append(female)
        names.append("female")
    if use_batch_ethnicity:
        for col in ("plate", "ethnicity"):
            if col not in meta.columns:
                continue
            vc = meta[col].astype(str).value_counts()
            keep = set(vc[vc >= 5].index)
            cleaned = meta[col].astype(str).where(meta[col].astype(str).isin(keep), other="__other__")
            dummies = pd.get_dummies(cleaned, drop_first=True, prefix=col)
            for c in dummies.columns:
                v = dummies[c].to_numpy(dtype=float)
                if float(np.std(v)) < 1e-12:
                    continue
                cols.append(v)
                names.append(c)
    X = np.column_stack(cols)
    good = [0]
    for j in range(1, X.shape[1]):
        col = X[:, j]
        if not np.isfinite(col).all():
            continue
        if float(np.std(col)) < 1e-12:
            continue
        good.append(j)
    X = X[:, good]
    names = [names[j] for j in good]
    return X, names


def _ols_rss(y: np.ndarray, X: np.ndarray) -> tuple[float, np.ndarray]:
    if not np.isfinite(y).all() or not np.isfinite(X).all():
        return np.nan, np.full(X.shape[1], np.nan)
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < X.shape[1]:
        # Fall back to age+intercept only if the full design is rank-deficient.
        return np.nan, beta
    resid = y - X @ beta
    rss = float(np.dot(resid, resid))
    if not np.isfinite(rss):
        return np.nan, beta
    return rss, beta


def _f_sf(f_stat: float, df1: float, df2: float) -> float:
    """Survival function of F(df1, df2). Prefer scipy; else regularized incomplete beta."""
    try:
        from scipy.stats import f as f_dist

        return float(f_dist.sf(f_stat, df1, df2))
    except Exception:
        pass
    # F_{d1,d2}(f) = 1 - I_{x}(d2/2, d1/2), x = d2/(d2 + d1*f)
    # Use continued-fraction betainc via numpy if available as scipy.special; else
    # a coarse chi2 tail for large df2 (association ranking still usable).
    try:
        from scipy.special import betainc

        x = df2 / (df2 + df1 * f_stat)
        return float(betainc(df2 / 2.0, df1 / 2.0, x))
    except Exception:
        # Chi-square approximation: d1*F ~ chi2(d1) for large df2.
        z = df1 * f_stat
        # Chernoff-style upper bound / erfc approx for chi2 right tail (df=1 special-cases).
        if df1 == 1:
            from math import erfc, sqrt

            return float(erfc(sqrt(z / 2.0)))
        # Wilson–Hilferty approximation → normal, then erfc
        from math import erfc, sqrt

        h = 2.0 / (9.0 * df1)
        mean = 1.0 - h
        sd = sqrt(h)
        if sd <= 0:
            return np.nan
        w = ((z / df1) ** (1.0 / 3.0) - mean) / sd
        return float(0.5 * erfc(w / sqrt(2.0)))


def nested_f_pvalue(y: np.ndarray, X_full: np.ndarray, X_red: np.ndarray) -> tuple[float, float, float]:
    """Return (F, p, age_coef_guess). age_coef_guess assumes age is column 1 if present."""
    rss_f, beta_f = _ols_rss(y, X_full)
    rss_r, _ = _ols_rss(y, X_red)
    if not np.isfinite(rss_f) or not np.isfinite(rss_r) or rss_f <= 0:
        return np.nan, np.nan, np.nan
    df1 = X_full.shape[1] - X_red.shape[1]
    df2 = X_full.shape[0] - X_full.shape[1]
    if df1 <= 0 or df2 <= 0:
        return np.nan, np.nan, np.nan
    f_stat = ((rss_r - rss_f) / df1) / (rss_f / df2)
    if not np.isfinite(f_stat) or f_stat < 0:
        f_stat = 0.0
    age_coef = float(beta_f[1]) if len(beta_f) > 1 else np.nan
    p = _f_sf(f_stat, float(df1), float(df2))
    return float(f_stat), p, age_coef


def associate_vector(y: pd.Series, meta: pd.DataFrame) -> dict:
    """Age association for one outcome vector (beta or deviance)."""
    d = meta.reindex(y.index).copy()
    d["y"] = y
    d = d.dropna(subset=["y", "age"])
    if len(d) < 30:
        return {"n": len(d), "f": np.nan, "p": np.nan, "age_coef": np.nan}
    yv = d["y"].to_numpy(dtype=float)
    if np.nanstd(yv) < 1e-12:
        return {"n": len(d), "f": np.nan, "p": np.nan, "age_coef": 0.0}
    X_full, names_f = _design_matrix(d, include_age=True)
    if "age" not in names_f:
        return {"n": len(d), "f": np.nan, "p": np.nan, "age_coef": np.nan}
    age_idx = names_f.index("age")
    # Nested model = full design without the age column (same covariates).
    X_red = np.delete(X_full, age_idx, axis=1)
    f_stat, p, _ = nested_f_pvalue(yv, X_full, X_red)
    if not np.isfinite(f_stat):
        X_simple = np.column_stack([np.ones(len(d)), d["age"].to_numpy(dtype=float)])
        X_red_s = np.ones((len(d), 1))
        f_stat, p, age_coef = nested_f_pvalue(yv, X_simple, X_red_s)
        return {"n": len(d), "f": f_stat, "p": p, "age_coef": age_coef}
    _, beta_f = _ols_rss(yv, X_full)
    age_coef = float(beta_f[age_idx]) if np.isfinite(beta_f[age_idx]) else np.nan
    return {"n": len(d), "f": f_stat, "p": p, "age_coef": age_coef}


def signed_p(p: float, age_coef: float) -> float:
    """Map to signed p used in Hannum Fig 5C/E: negative = decreasing with age."""
    if not np.isfinite(p) or not np.isfinite(age_coef):
        return np.nan
    return -p if age_coef < 0 else p


def genome_wide_associations(
    cpg: pd.DataFrame,
    meta: pd.DataFrame,
    out_csv: Path | None = None,
    max_cpgs: int | None = None,
    drop_sex_chr_prefix: bool = True,
) -> pd.DataFrame:
    """Scan CpGs for age association of beta and of deviance.

    Sex-chromosome probes are skipped when IDs look like cg on chrX/Y is unknown
    from ID alone; paper discarded sex-chromosome markers via annotation. Without
    an annotation table we keep all cg*/ch* rows (document the gap).
    """
    ages = meta["age"]
    sample_ids = [c for c in cpg.columns if c in meta.index]
    meta_u = meta.loc[sample_ids]
    rows = []
    ids = list(cpg.index.astype(str))
    if max_cpgs is not None:
        ids = ids[:max_cpgs]
    for i, cid in enumerate(ids):
        if drop_sex_chr_prefix and cid.startswith(("ch.X", "ch.Y")):
            continue
        y = pd.to_numeric(cpg.loc[cid, sample_ids], errors="coerce")
        fit = fit_mean_and_deviance(y, ages)
        # Align deviance back to sample index from fit frame
        beta_assoc = associate_vector(fit["beta"], meta_u)
        dev_assoc = associate_vector(fit["deviance"], meta_u)
        rows.append({
            "cpg": cid,
            "beta_p": beta_assoc["p"],
            "beta_coef": beta_assoc["age_coef"],
            "beta_signed_p": signed_p(beta_assoc["p"], beta_assoc["age_coef"]),
            "dev_p": dev_assoc["p"],
            "dev_coef": dev_assoc["age_coef"],
            "dev_signed_p": signed_p(dev_assoc["p"], dev_assoc["age_coef"]),
        })
        if (i + 1) % 5000 == 0:
            print(f"  scanned {i + 1}/{len(ids)} CpGs", flush=True)
    out = pd.DataFrame(rows)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_csv, index=False)
    return out


def _fast_age_assoc(y: np.ndarray, age: np.ndarray, sex: np.ndarray | None) -> tuple[float, float]:
    """Age coef + p for y ~ age [+ sex]. Returns (age_coef, p)."""
    mask = np.isfinite(y) & np.isfinite(age)
    if sex is not None:
        mask &= np.isfinite(sex)
    y = y[mask]
    age = age[mask]
    if len(y) < 30 or float(np.std(y)) < 1e-12:
        return np.nan, np.nan
    if sex is None:
        X_full = np.column_stack([np.ones(len(y)), age])
        X_red = np.ones((len(y), 1))
        age_idx = 1
    else:
        s = sex[mask]
        X_full = np.column_stack([np.ones(len(y)), age, s])
        X_red = np.column_stack([np.ones(len(y)), s])
        age_idx = 1
    f_stat, p, _ = nested_f_pvalue(y, X_full, X_red)
    _, beta = _ols_rss(y, X_full)
    coef = float(beta[age_idx]) if np.isfinite(beta[age_idx]) else np.nan
    return coef, p


def genome_wide_from_series_stream(
    meta: pd.DataFrame,
    gse: str = "GSE40279",
    out_csv: Path | None = None,
    max_cpgs: int | None = None,
) -> pd.DataFrame:
    """Stream series matrix rows; no full matrix in RAM. Uses age+sex F-tests."""
    path = _series_matrix_path(gse)
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                header = next(f).rstrip("\n").split("\t")
                ids = [h.strip().strip('"') for h in header[1:]]
                break
        else:
            raise ValueError("table begin not found")
        meta_u = meta.reindex(ids)
        age = meta_u["age"].to_numpy(dtype=float)
        sex = None
        if "sex" in meta_u.columns:
            sex = meta_u["sex"].astype(str).str.lower().eq("female").astype(float).to_numpy()
        n_done = 0
        for line in f:
            if line.startswith("!series_matrix_table_end"):
                break
            parts = line.rstrip("\n").split("\t")
            cid = parts[0].strip().strip('"')
            try:
                y = np.asarray(parts[1:], dtype=float)
            except ValueError:
                y = pd.to_numeric(parts[1:], errors="coerce").to_numpy(dtype=float)
            # Expected mean from age-only OLS; deviance = (y - mu)^2
            m = np.isfinite(y) & np.isfinite(age)
            if int(m.sum()) < 30:
                continue
            with np.errstate(all="ignore"):
                coef = np.polyfit(age[m], y[m], 1)
                mu = coef[0] * age + coef[1]
                dev = (y - mu) ** 2
                b_coef, b_p = _fast_age_assoc(y, age, sex)
                d_coef, d_p = _fast_age_assoc(dev, age, sex)
            rows.append({
                "cpg": cid,
                "beta_p": b_p,
                "beta_coef": b_coef,
                "beta_signed_p": signed_p(b_p, b_coef),
                "dev_p": d_p,
                "dev_coef": d_coef,
                "dev_signed_p": signed_p(d_p, d_coef),
            })
            n_done += 1
            if n_done % 5000 == 0:
                print(f"  streamed {n_done} CpGs", flush=True)
            if max_cpgs is not None and n_done >= max_cpgs:
                break
    out = pd.DataFrame(rows)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_csv, index=False)
    return out


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _density_xy(vals: np.ndarray, grid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Histogram density (no scipy)."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return np.array([]), np.array([])
    if grid is None:
        lo, hi = np.percentile(v, [1, 99])
        if hi <= lo:
            lo, hi = float(v.min()), float(v.max() + 1e-6)
        grid = np.linspace(lo, hi, 200)
    hist, edges = np.histogram(v, bins=40, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # Piecewise-linear interpolate onto a fine grid for a smooth look.
    dens = np.interp(grid, centers, hist, left=0.0, right=0.0)
    return grid, dens


def plot_fig5(
    fit: pd.DataFrame,
    assoc: pd.DataFrame | None,
    example_cpg: str = EXAMPLE_CPG,
    out_path: Path | None = None,
) -> plt.Figure:
    """Draw panels A–E. `assoc` may be None → C/E show a placeholder message."""
    age = fit["age"]
    young, old = young_old_masks(age)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    # layout: A spans conceptually top-left; B C on top; D E bottom. Use 2x3 with A large.
    # Simpler fixed grid matching paper: A | B | C / (empty) | D | E — use gridspec.
    fig.clf()
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1.0, 1.0], hspace=0.35, wspace=0.35)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[1, 2])

    # --- A: scatter + mean + variance band ---
    ax_a.scatter(fit["age"], fit["beta"], s=10, c="0.55", alpha=0.35, edgecolors="none")
    order = np.argsort(fit["age"].to_numpy())
    x = fit["age"].to_numpy()[order]
    mu = fit["mu"].to_numpy()[order]
    # Smooth variance band: running mean of deviance → ± sqrt
    win = max(31, len(fit) // 20 | 1)
    dev_s = pd.Series(fit["deviance"].to_numpy()[order]).rolling(win, center=True, min_periods=10).mean()
    band = np.sqrt(np.clip(dev_s.to_numpy(), 0, None))
    ax_a.plot(x, mu, color="#1f4e79", lw=2.0, label="Methylation Mean (population)")
    ax_a.plot(x, mu + band, color="#d4a017", ls="--", lw=1.3, label="Methylation Variance (population)")
    ax_a.plot(x, mu - band, color="#d4a017", ls="--", lw=1.3)
    # Callouts: one typical point near mid-age, one high-deviance old point
    mid = fit.iloc[(fit["age"] - fit["age"].median()).abs().argmin()]
    old_hi = fit.loc[fit["age"] >= fit["age"].quantile(0.9)].sort_values("sqrt_deviance").iloc[-1]
    ax_a.scatter([mid["age"]], [mid["beta"]], s=40, facecolors="none", edgecolors="#1f4e79", lw=1.5, zorder=5)
    ax_a.scatter([old_hi["age"]], [old_hi["beta"]], s=40, facecolors="none", edgecolors="#d4a017", lw=1.5, zorder=5)
    ax_a.plot([old_hi["age"], old_hi["age"]], [old_hi["mu"], old_hi["beta"]], color="0.2", ls=":", lw=1.0)
    ax_a.annotate(
        "Methylation Fraction\n(single individual)",
        xy=(mid["age"], mid["beta"]), xytext=(mid["age"] - 25, mid["beta"] + 0.12),
        fontsize=8, color="#1f4e79",
        arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.0),
    )
    ax_a.annotate(
        "Sqrt. Methylation Deviance\n(single individual)",
        xy=(old_hi["age"], (old_hi["mu"] + old_hi["beta"]) / 2),
        xytext=(old_hi["age"] - 35, old_hi["beta"] + 0.05),
        fontsize=8, color="#d4a017",
        arrowprops=dict(arrowstyle="->", color="#d4a017", lw=1.0),
    )
    ax_a.set_xlabel("Age")
    ax_a.set_ylabel("Methylation Fraction")
    ax_a.set_title(f"A  {example_cpg}")
    ax_a.legend(loc="upper left", fontsize=7, frameon=False)
    _style_ax(ax_a)

    # --- B: density of beta, young vs old ---
    for mask, color, label in (
        (young, "#2ca02c", "Young"),
        (old, "#1f77b4", "Old"),
    ):
        gx, gy = _density_xy(fit.loc[mask, "beta"].to_numpy())
        if len(gx):
            ax_b.plot(gx, gy, color=color, lw=2.0, label=label)
    ax_b.set_xlabel("Methylation Fraction")
    ax_b.set_ylabel("Density")
    ax_b.set_title("B")
    ax_b.legend(fontsize=8, frameon=False)
    _style_ax(ax_b)

    # --- D: density of deviance (paper: change in methylation deviance with age)
    for mask, color, label in (
        (young, "#2ca02c", "Young"),
        (old, "#1f77b4", "Old"),
    ):
        gx, gy = _density_xy(fit.loc[mask, "deviance"].to_numpy())
        if len(gx):
            ax_d.plot(gx, gy, color=color, lw=2.0, label=label)
    ax_d.set_xlabel("Methylation deviance")
    ax_d.set_ylabel("Density")
    ax_d.set_title("D  deviance (young/old 10%)")
    ax_d.legend(fontsize=8, frameon=False)
    _style_ax(ax_d)

    def _signed_hist(ax, signed: pd.Series, title: str):
        s = signed.dropna()
        if s.empty:
            ax.text(0.5, 0.5, "run genome-wide scan\n(needs scipy)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)
            ax.set_title(title)
            _style_ax(ax)
            return
        # log-like bins on (0,1] then mirror
        edges = np.concatenate([[0], np.logspace(-8, 0, 40)])
        neg = s[s < 0].abs()
        pos = s[s > 0]
        n_neg, _ = np.histogram(neg, bins=edges)
        n_pos, _ = np.histogram(pos, bins=edges)
        # plot from left (decreasing) to right (increasing)
        left_x = -np.arange(len(n_neg))[::-1] - 0.5
        right_x = np.arange(len(n_pos)) + 0.5
        scale = 1000.0 if max(n_neg.max(initial=0), n_pos.max(initial=0)) >= 500 else 1.0
        ylab = "Counts (10³)" if scale == 1000.0 else "Counts"
        ax.bar(left_x, n_neg[::-1] / scale, width=1.0, color="#4c78a8", edgecolor="none")
        ax.bar(right_x, n_pos / scale, width=1.0, color="#e45756", edgecolor="none")
        ax.axvline(0, color="0.3", lw=0.8)
        ax.set_xlabel("Age Association P-value")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        mid = len(n_neg)
        ax.set_xticks([-mid + 1, -mid / 4, 0, mid / 4, mid - 1])
        ax.set_xticklabels(["<*", r"$10^{-1}$", r"$10^{0}$", r"$10^{-1}$", ">*"], fontsize=8)
        _style_ax(ax)

    if assoc is not None and len(assoc):
        _signed_hist(ax_c, assoc["beta_signed_p"], "C  methylation fraction")
        _signed_hist(ax_e, assoc["dev_signed_p"], "E  deviance")
    else:
        _signed_hist(ax_c, pd.Series(dtype=float), "C  methylation fraction")
        _signed_hist(ax_e, pd.Series(dtype=float), "E  deviance")

    fig.suptitle(
        "Hannum 2013 Fig 5–style panels on GSE40279 "
        "(age+sex F-tests; GEO has no BMI/diabetes)",
        fontsize=11, y=1.01,
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140, bbox_inches="tight")
    return fig


def run_example_panels(
    gse: str = "GSE40279",
    cpg_id: str = EXAMPLE_CPG,
    assoc_csv: Path | None = None,
    out_fig: Path | None = None,
    scan_max_cpgs: int | None = None,
    do_genome_wide: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Build fit for example CpG; optionally load/run genome-wide associations."""
    out_root = Path(OUT) if Path(OUT).exists() else (ROOT / "results" / "eval")
    out_root.mkdir(parents=True, exist_ok=True)
    if out_fig is None:
        out_fig = out_root / f"hannum_fig5_{gse}_{cpg_id}.png"
    if assoc_csv is None:
        assoc_csv = out_root / f"hannum_fig5_assoc_{gse}.csv"

    meta = load_geo_sample_meta(gse)
    # Prefer streaming one CpG (fast); full matrix only if needed for scan.
    try:
        beta = extract_cpg_from_series(cpg_id, gse)
    except Exception:
        cpg, meta2 = load_beta_and_meta(gse)
        meta = meta2
        beta = cpg.loc[cpg_id]

    fit = fit_mean_and_deviance(beta, meta["age"])
    print(
        f"{cpg_id}: n={len(fit)}, young/old n="
        f"{int(young_old_masks(fit['age'])[0].sum())}/"
        f"{int(young_old_masks(fit['age'])[1].sum())}"
    )

    assoc = None
    if do_genome_wide:
        if assoc_csv.exists() and scan_max_cpgs is None:
            assoc = pd.read_csv(assoc_csv)
            print(f"loaded associations: {assoc_csv} ({len(assoc)} CpGs)")
        else:
            print("genome-wide scan (streamed); needs scipy for p-values…")
            assoc = genome_wide_from_series_stream(
                meta, gse=gse, out_csv=assoc_csv, max_cpgs=scan_max_cpgs,
            )
            print(f"wrote {assoc_csv}")

    plot_fig5(fit, assoc, example_cpg=cpg_id, out_path=out_fig)
    print(f"wrote figure {out_fig}")
    return fit, assoc


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gse", default="GSE40279")
    p.add_argument("--cpg", default=EXAMPLE_CPG)
    p.add_argument("--max-cpgs", type=int, default=None,
                   help="Cap genome-wide scan (smoke test). Default: all.")
    p.add_argument("--skip-genome-wide", action="store_true")
    args = p.parse_args()
    run_example_panels(
        gse=args.gse,
        cpg_id=args.cpg,
        scan_max_cpgs=args.max_cpgs,
        do_genome_wide=not args.skip_genome_wide,
    )
