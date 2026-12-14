#!/usr/bin/env python3
"""Align the standardized datasets on the 450K CpG universe and split the samples.

Reads, for every GSE in config.DATASETS + config.REAL_CASE:
    STD_DIR/<GSE>/methylation.pkl   {"CpG": CpG x sample betas}
    STD_DIR/<GSE>/std_meta.csv      ID, age, sex, smoking, disease, ...
and the CpG table from download_annotation.py.

Writes to config.WORK_DIR:
    X/<GSE>.npy     samples x universe betas, float16, NaN where the CpG was not measured
    samples.tsv     one row per sample: gse, id, row (in X/<GSE>.npy), split, age, sex, smoking,
                    disease, tissue. split = train / val / test / heldout / real
    cpg.tsv.gz      the annotation table + train statistics per CpG:
                    mean, sd, median, n_obs (train samples where the CpG is measured)
    build_info.json datasets, sample counts, coverage of the universe per dataset

CpGs a dataset does not measure (QC drop, other platform) stay NaN: the model sees them as
[MASK] and never uses them as targets.

Usage (compute node, ~64 GB RAM):
    python 05_imputation/build_dataset.py
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    ANNOT_TABLE, DATASETS, HELDOUT, REAL_CASE, SEED, SEX, SMOKING, STD_DIR, TEST_FRAC,
    VAL_FRAC, WORK_DIR,
)

CHUNK = 20_000   # CpG columns per chunk when computing medians


def split_labels(gse: str, n: int, ds_index: int) -> np.ndarray:
    if gse in REAL_CASE:
        return np.array(["real"] * n)
    if gse == HELDOUT:
        return np.array(["heldout"] * n)
    rng = np.random.default_rng([SEED, ds_index])
    order = rng.permutation(n)
    n_test = int(round(TEST_FRAC * n))
    n_val = int(round(VAL_FRAC * n))
    labels = np.array(["train"] * n, dtype=object)
    labels[order[:n_test]] = "test"
    labels[order[n_test:n_test + n_val]] = "val"
    return labels.astype(str)


def encode(values: pd.Series, names: list[str]) -> np.ndarray:
    """Category -> code (1..len(names)), anything else -> 0 (unknown)."""
    codes = {name: i + 1 for i, name in enumerate(names)}
    return values.astype(str).str.strip().str.lower().map(codes).fillna(0).astype(np.int8).to_numpy()


def load_dataset(gse: str, universe: pd.Index) -> tuple[np.ndarray, pd.DataFrame]:
    with open(STD_DIR / gse / "methylation.pkl", "rb") as f:
        cpg = pickle.load(f)["CpG"]
    cpg = cpg.loc[~cpg.index.duplicated()]
    ids = cpg.columns.astype(str)
    x = np.array(cpg.reindex(universe).to_numpy(dtype=np.float32).T, order="C")  # samples x universe
    del cpg
    np.clip(x, 0.0, 1.0, out=x)

    meta_path = STD_DIR / gse / "std_meta.csv"
    meta = pd.read_csv(meta_path).set_index("ID") if meta_path.exists() else pd.DataFrame()
    meta.index = meta.index.astype(str)
    meta = meta.reindex(ids)
    col = lambda c: meta[c] if c in meta else pd.Series(np.nan, index=ids)  # noqa: E731
    samples = pd.DataFrame({
        "gse": gse,
        "id": ids,
        "row": np.arange(len(ids)),
        "age": pd.to_numeric(col("age"), errors="coerce").to_numpy(),
        "sex": encode(col("sex"), SEX),
        "smoking": encode(col("smoking"), SMOKING),
        "disease": col("disease").to_numpy(),
        "tissue": col("tissue").to_numpy(),
    })
    return x, samples


def main() -> None:
    cpg_tab = pd.read_csv(ANNOT_TABLE, sep="\t")
    universe = pd.Index(cpg_tab["probe"])
    n_cpg = len(universe)
    (WORK_DIR / "X").mkdir(parents=True, exist_ok=True)

    s1 = np.zeros(n_cpg)
    s2 = np.zeros(n_cpg)
    cnt = np.zeros(n_cpg, dtype=np.int64)
    all_samples, info = [], {"datasets": {}}

    for i, gse in enumerate(DATASETS + REAL_CASE):
        print(f"[{gse}]")
        x, samples = load_dataset(gse, universe)
        samples["split"] = split_labels(gse, len(samples), i)
        coverage = float(np.mean(~np.isnan(x).all(axis=0))) if len(x) else 0.0
        print(f"  {len(samples)} samples, universe coverage {coverage:.3f}, "
              f"splits {samples['split'].value_counts().to_dict()}")
        if coverage < 0.5:
            print("  WARNING: less than half of the 450K universe: is this a 450K/EPIC dataset?")

        train = samples["split"].to_numpy() == "train"
        xt = x[train].astype(np.float64)
        obs = ~np.isnan(xt)
        s1 += np.where(obs, xt, 0).sum(0)
        s2 += np.where(obs, xt * xt, 0).sum(0)
        cnt += obs.sum(0)
        del xt, obs

        np.save(WORK_DIR / "X" / f"{gse}.npy", x.astype(np.float16))
        all_samples.append(samples)
        info["datasets"][gse] = {"n": len(samples), "coverage": coverage,
                                 "splits": samples["split"].value_counts().to_dict()}
        del x

    samples = pd.concat(all_samples, ignore_index=True)
    samples.to_csv(WORK_DIR / "samples.tsv", sep="\t", index=False)

    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / cnt
        sd = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 0.0))
    median = train_median(samples, n_cpg)

    cpg_tab["mean"] = mean.astype(np.float32)
    cpg_tab["sd"] = sd.astype(np.float32)
    cpg_tab["median"] = median.astype(np.float32)
    cpg_tab["n_obs"] = cnt
    cpg_tab.to_csv(WORK_DIR / "cpg.tsv.gz", sep="\t", index=False, compression="gzip")

    info["n_cpg"] = n_cpg
    info["n_cpg_never_observed_in_train"] = int((cnt == 0).sum())
    info["split_counts"] = samples["split"].value_counts().to_dict()
    (WORK_DIR / "build_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "datasets"}, indent=2))
    print("wrote", WORK_DIR)


def train_median(samples: pd.DataFrame, n_cpg: int) -> np.ndarray:
    """Per-CpG median over the train samples of all datasets (NaN ignored)."""
    parts = []
    for gse, sub in samples.groupby("gse", sort=False):
        rows = sub.loc[sub["split"] == "train", "row"].to_numpy()
        if len(rows):
            parts.append(np.load(WORK_DIR / "X" / f"{gse}.npy", mmap_mode="r")[rows])
    if not parts:
        return np.full(n_cpg, np.nan)
    xt = np.concatenate(parts)
    out = np.empty(n_cpg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns -> NaN median
        for a in range(0, n_cpg, CHUNK):
            out[a:a + CHUNK] = np.nanmedian(xt[:, a:a + CHUNK].astype(np.float32), axis=0)
    return out


if __name__ == "__main__":
    main()
