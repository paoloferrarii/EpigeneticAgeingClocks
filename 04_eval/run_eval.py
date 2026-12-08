#!/usr/bin/env python3
"""Minimal clock eval: coverage, gold/sanity, missingness policies, one disease assoc."""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

SHARED = Path("/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry")
DATA = SHARED / "data"
FEAT = DATA / "clocks" / "clock_features.csv"
STD = DATA / "02_standardized"
# Prefer shared project results so notebook / CLI / teammates see the same CSVs.
OUT = SHARED / "results" / "eval"

# Metadata columns passed to pyaging separately; never treat as methylation probes.
_META_FEATURES = {"age", "female", "sex", "gender", "bmi"}


def clock_probe_features(clock: str | None = None, feat: pd.DataFrame | None = None) -> list[str]:
    """All methylation probe IDs for a clock (cg* and Illumina ch.*), from clock_features.csv.

    Does not filter to cg* only: Hannum includes ch.2.30415474F and ch.13.39564907R.
    Non-methylation covariates (age/sex/BMI) are excluded if present in the table.
    """
    table = feat if feat is not None else pd.read_csv(FEAT)
    if clock is not None:
        table = table.loc[table["clock"] == clock]
    out = []
    for x in table["feature"].astype(str):
        key = x.strip()
        if not key or key.lower() in _META_FEATURES:
            continue
        out.append(key)
    return out

OK, WARN = 0.02, 0.10
CLOCKS_DEFAULT = ["horvath2013", "hannum", "dnamphenoage", "grimage2", "dunedinpace"]


def trust(frac: float) -> str:
    if frac <= OK:
        return "ok"
    if frac <= WARN:
        return "warn"
    return "do_not_claim"


def load_mat(gse: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CpG×sample betas + std_meta indexed by ID."""
    with open(STD / gse / "methylation.pkl", "rb") as f:
        cpg = pickle.load(f)["CpG"]
    meta = pd.read_csv(STD / gse / "std_meta.csv").set_index("ID")
    meta["age"] = pd.to_numeric(meta["age"], errors="coerce")
    return cpg, meta


def coverage(gses: list[str], clocks: list[str]) -> pd.DataFrame:
    feat = pd.read_csv(FEAT)
    feat = feat[feat["clock"].isin(clocks)]
    rows = []
    for gse in gses:
        present = set(load_mat(gse)[0].index.astype(str))
        for clock, sub in feat.groupby("clock"):
            # All clock probes (cg* + Illumina ch.*); exclude metadata if listed.
            cgs = clock_probe_features(clock, feat=sub)
            miss = [x for x in cgs if x not in present]
            frac = len(miss) / len(cgs) if cgs else 1.0
            rows.append({
                "gse": gse, "clock": clock, "n_cpgs": len(cgs),
                "n_missing": len(miss), "frac_missing": frac, "trust": trust(frac),
                "missing_examples": ";".join(miss[:8]),
            })
    return pd.DataFrame(rows)


def _prepare(cpg: pd.DataFrame, meta: pd.DataFrame, clock_cgs: list[str], policy: str):
    """Return samples×CpGs (+ age/female), or (None, reason) if policy refuses."""
    have = [c for c in clock_cgs if c in cpg.index]
    if policy == "fail" and len(have) < len(clock_cgs):
        return None, "missing_clock_cpgs"
    X = cpg.loc[have].T.join(meta[["age"]], how="inner")
    female = meta["sex"].astype(str).str.lower().eq("female").astype(float)
    X = X.join(female.rename("female"), how="left")
    cols = have
    if policy == "drop_samples":
        X = X.dropna(subset=cols)
    elif policy == "median_baseline":
        X[cols] = X[cols].fillna(X[cols].median())
    return X, None


def predict(gse: str, clocks: list[str], policy: str) -> pd.DataFrame:
    import pyaging as pya

    cpg, meta = load_mat(gse)
    feat = pd.read_csv(FEAT)
    preds = meta[["age"]].copy()
    preds["policy"], preds["gse"] = policy, gse
    for clock in clocks:
        cgs = clock_probe_features(clock, feat=feat)
        X, err = _prepare(cpg, meta, cgs, policy)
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


def compare(a: pd.Series, b: pd.Series) -> dict:
    d = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    err = d["a"] - d["b"]
    return {
        "n": len(d),
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "r": float(d["a"].corr(d["b"])),
        "bias": float(err.mean()),
    }


def ageaccel(pred: pd.Series, age: pd.Series) -> pd.Series:
    d = pd.concat([pred.rename("y"), age.rename("x")], axis=1).dropna()
    if len(d) < 3:
        return pred * np.nan
    b = np.polyfit(d["x"], d["y"], 1)
    return pred - (b[0] * age + b[1])


def disease_assoc(gse: str, clocks: list[str], policy: str) -> pd.DataFrame:
    from numpy.linalg import lstsq

    preds = predict(gse, clocks, policy)
    meta = pd.read_csv(STD / gse / "std_meta.csv").set_index("ID")
    s = meta["disease"].astype(str).str.lower().str.strip()
    y_dis = s.map({"rheumatoid arthritis": 1.0, "control": 0.0})

    rows = []
    for clock in clocks:
        aa = ageaccel(preds[clock], preds["age"])
        df = pd.DataFrame({"aa": aa, "dis": y_dis, "age": preds["age"]}).dropna()
        if df["dis"].nunique() < 2 or len(df) < 20:
            rows.append({"clock": clock, "n": len(df), "beta_dis": np.nan, "note": "skip"})
            continue
        # aa ~ dis + age
        A = np.column_stack([df["dis"], df["age"], np.ones(len(df))])
        coef, _, _, _ = lstsq(A, df["aa"].values, rcond=None)
        rows.append({"clock": clock, "n": len(df), "beta_dis": float(coef[0]), "policy": policy})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["coverage", "gold", "policies", "disease"])
    p.add_argument("--gse", nargs="+", default=["GSE40279", "GSE42861", "GSE157131"])
    p.add_argument("--clocks", nargs="+", default=CLOCKS_DEFAULT)
    p.add_argument(
        "--policy", default="knn",
        help="fail|drop_samples|knn|median_baseline. Note: policy name 'knn' on "
             "feature-absent EPIC still uses pyaging packaged medians for missing "
             "rows (cell imputer only fills NaN cells among present features).",
    )
    p.add_argument("--max-samples", type=int, default=0, help="optional subsample for dry runs")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.cmd == "coverage":
        df = coverage(args.gse, args.clocks)
        path = OUT / "coverage_clock_gse.csv"
        df.to_csv(path, index=False)
        print(df.to_string(index=False))
        print("wrote", path)
        return

    if args.cmd == "gold":
        # Implementation sanity: pyaging vs chrono age on GSE40279 (label clearly).
        # Author-calculator gold CSV optional: results/eval/gold/<gse>_<clock>_author.csv
        gse = args.gse[0]
        preds = predict(gse, args.clocks, "knn")
        preds.to_csv(OUT / f"preds_{gse}_knn.csv")
        rows = []
        for clock in args.clocks:
            rows.append({"clock": clock, "vs": "chronological_age", **compare(preds[clock], preds["age"])})
            gold = OUT / "gold" / f"{gse}_{clock}_author.csv"
            if gold.exists():
                g = pd.read_csv(gold).set_index("ID")["author_age"]
                rows.append({"clock": clock, "vs": "author_gold", **compare(preds[clock], g)})
        out = pd.DataFrame(rows)
        out.to_csv(OUT / f"gold_compare_{gse}.csv", index=False)
        print(out.to_string(index=False))
        print("NOTE: vs chronological_age is sanity, not author gold, unless author CSV present.")
        return

    if args.cmd == "policies":
        policies = ["fail", "drop_samples", "knn", "median_baseline"]
        summaries = []
        for gse in args.gse:
            for pol in policies:
                try:
                    pred = predict(gse, args.clocks, pol)
                except Exception as exc:  # keep going; report failure
                    summaries.append({"gse": gse, "policy": pol, "error": str(exc)})
                    continue
                pred.to_csv(OUT / f"preds_{gse}_{pol}.csv")
                for clock in args.clocks:
                    if clock not in pred or pred[clock].isna().all():
                        summaries.append({"gse": gse, "policy": pol, "clock": clock, "n": 0})
                        continue
                    m = compare(pred[clock], pred["age"])
                    summaries.append({"gse": gse, "policy": pol, "clock": clock, **m})
        sdf = pd.DataFrame(summaries)
        sdf.to_csv(OUT / "policy_compare_summary.csv", index=False)
        print(sdf.to_string(index=False))
        return

    if args.cmd == "disease":
        gse = args.gse[0]
        cov = coverage([gse], args.clocks)
        use = cov.loc[cov["trust"].isin(["ok", "warn"]), "clock"].tolist()
        if not use:
            sys.exit("no trusted clocks for disease run")
        df = disease_assoc(gse, use, args.policy)
        path = OUT / f"disease_{gse}_{args.policy}.csv"
        df.to_csv(path, index=False)
        print(df.to_string(index=False))
        print("wrote", path)


if __name__ == "__main__":
    main()
