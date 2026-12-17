#!/usr/bin/env python3
"""Initial experiments (appendix of the report): do the pyaging clocks work on public blood
cohorts, and what happens to the age when an array does not measure some of their CpGs?

    1. coverage   how many CpGs of each clock are missing from each cohort
    2. accuracy   clock age against chronological age on a cohort where no CpG is missing
    3. fills      the same error on a cohort where some are missing, for three values put in
                  their place:
                      pyaging_median   the reference median that pyaging has for every CpG
                      donor_median     the median of the CpG in the complete cohort
                      zero             0

In experiment 3 a CpG is missing for every sample, because the array does not measure it: nothing
in the cohort can be used to estimate it, so the value has to come from outside.

Every experiment is a function that returns its table. Written in results/eval/:
    coverage.csv             one row per cohort and clock
    accuracy.csv             one row per clock
    fills.csv                one row per clock and fill, with the 95% interval of the MAE
    ages_<cohort>.csv        the ages behind accuracy.csv and fills.csv, one row per sample

Usage (compute node):
    python 03_initial_experiments/initial_experiments.py
"""
from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# SETTINGS
# --------------------------------------------------------------------------
DATA = Path(os.environ.get(
    "EPICLOCK_DATA", "/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data"))
STANDARDIZED = DATA / "02_standardized"                   # written by 01_data_download
CLOCK_FEATURES = DATA / "clocks" / "clock_features.csv"   # written by 02_clocks
OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "eval"

CLOCKS = ["hannum", "horvath2013"]
COHORTS = ["GSE40279", "GSE42861", "GSE157131"]           # 450K, 450K, EPIC
COMPLETE = "GSE40279"                                     # every clock CpG is measured
INCOMPLETE = "GSE157131"                                  # EPIC does not measure some of them
FILLS = ["pyaging_median", "donor_median", "zero"]
N_BOOT = 500                                              # resamples of the 95% interval


# --------------------------------------------------------------------------
# DATA
# --------------------------------------------------------------------------
def clock_cpgs(clock: str) -> list[str]:
    """The CpGs of a clock (also the two Hannum probes whose name starts with "ch.")."""
    table = pd.read_csv(CLOCK_FEATURES)
    cpgs = table.loc[table["clock"] == clock, "feature"].astype(str)
    return [c for c in cpgs if c not in ("age", "female")]


def load_cohort(gse: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(betas, metadata) of a cohort. betas: samples x CpGs, only the measured CpGs of CLOCKS;
    metadata: age in years and female (1 / 0), same samples."""
    with open(STANDARDIZED / gse / "methylation.pkl", "rb") as f:
        beta = pickle.load(f)["CpG"]                      # CpGs x samples
    used = sorted({c for clock in CLOCKS for c in clock_cpgs(clock)})
    beta = beta.loc[beta.index.intersection(used)].T
    table = pd.read_csv(STANDARDIZED / gse / "std_meta.csv").set_index("ID")
    meta = pd.DataFrame({"age": pd.to_numeric(table["age"], errors="coerce"),
                         "female": table["sex"].astype(str).str.lower().eq("female").astype(float)})
    samples = beta.index.intersection(meta.index)
    return beta.loc[samples], meta.loc[samples]


# --------------------------------------------------------------------------
# CLOCK AGES
# --------------------------------------------------------------------------
def clock_age(beta: pd.DataFrame, meta: pd.DataFrame, clock: str, fill: str = "pyaging_median",
              donor: pd.DataFrame | None = None) -> pd.Series:
    """Age of every sample according to a clock. `fill` is the value of the clock CpGs that are
    not in beta; donor: betas of the cohort that gives the medians of donor_median."""
    os.environ.setdefault("HF_HUB_CACHE", str(DATA / "clocks"))
    import pyaging as pya

    cpgs = clock_cpgs(clock)
    missing = [c for c in cpgs if c not in beta.columns]
    x = beta[[c for c in cpgs if c in beta.columns]].copy()
    if fill == "zero":
        x[missing] = 0.0
    elif fill == "donor_median":
        x[missing] = donor[missing].median().to_numpy()
    elif fill != "pyaging_median":                        # pyaging_median: left to the package
        raise ValueError(f"fill {fill!r}: expected one of {FILLS}")
    adata = pya.pp.df_to_adata(x.join(meta), metadata_cols=["age", "female"],
                               imputer_strategy="median", verbose=False)
    pya.pred.predict_age(adata, [clock], verbose=False)
    return adata.obs.loc[x.index, clock].astype(float)


# --------------------------------------------------------------------------
# ERRORS
# --------------------------------------------------------------------------
def age_error(pred: pd.Series, age: pd.Series) -> dict[str, float]:
    """Error of the clock age against the chronological age, in years (samples of known age)."""
    known = pred.notna() & age.notna()
    pred, age = pred[known], age[known]
    err = pred - age
    return {"n": len(err), "mae": err.abs().mean(), "rmse": np.sqrt((err ** 2).mean()),
            "median_error": err.abs().median(), "bias": err.mean(), "r": pred.corr(age)}


def mae_interval(pred: pd.Series, age: pd.Series, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of the MAE, resampling the samples N_BOOT times."""
    err = (pred - age).dropna().abs().to_numpy()
    rng = np.random.default_rng(seed)
    maes = [err[rng.integers(0, len(err), len(err))].mean() for _ in range(N_BOOT)]
    return tuple(np.percentile(maes, [2.5, 97.5]))


# --------------------------------------------------------------------------
# EXPERIMENTS
# --------------------------------------------------------------------------
def coverage(cohorts: list[str] = COHORTS) -> pd.DataFrame:
    """1. CpGs of each clock that are missing from each cohort."""
    rows = []
    for gse in cohorts:
        measured = load_cohort(gse)[0].columns
        for clock in CLOCKS:
            cpgs = clock_cpgs(clock)
            n_missing = len(set(cpgs) - set(measured))
            rows.append({"cohort": gse, "clock": clock, "n_cpgs": len(cpgs),
                         "n_missing": n_missing, "frac_missing": n_missing / len(cpgs)})
    return pd.DataFrame(rows)


def accuracy(gse: str = COMPLETE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2. Error of each clock on a complete cohort. Returns (errors, ages per sample)."""
    beta, meta = load_cohort(gse)
    ages = meta[["age"]].copy()
    for clock in CLOCKS:
        ages[clock] = clock_age(beta, meta, clock)
    errors = [{"cohort": gse, "clock": c, **age_error(ages[c], ages["age"])} for c in CLOCKS]
    return pd.DataFrame(errors), ages


def fills(gse: str = INCOMPLETE, donor_gse: str = COMPLETE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """3. Error of each clock for every value given to the missing CpGs. Returns (errors, ages
    per sample, one column <clock>_<fill>)."""
    beta, meta = load_cohort(gse)
    donor, _ = load_cohort(donor_gse)
    ages, rows = meta[["age"]].copy(), []
    for clock in CLOCKS:
        for fill in FILLS:
            pred = ages[f"{clock}_{fill}"] = clock_age(beta, meta, clock, fill, donor)
            low, high = mae_interval(pred, ages["age"])
            rows.append({"cohort": gse, "clock": clock, "fill": fill,
                         **age_error(pred, ages["age"]), "mae_low": low, "mae_high": high})
    return pd.DataFrame(rows), ages


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tables = {"coverage": coverage()}
    tables["accuracy"], ages = accuracy()
    ages.to_csv(args.out_dir / f"ages_{COMPLETE}.csv")
    tables["fills"], ages = fills()
    ages.to_csv(args.out_dir / f"ages_{INCOMPLETE}.csv")
    for name, table in tables.items():
        table.to_csv(args.out_dir / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}", flush=True)


if __name__ == "__main__":
    main()
