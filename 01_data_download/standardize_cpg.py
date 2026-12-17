#!/usr/bin/env python3
"""
standardize_cpg.py

Reads the raw matrices already downloaded (RAW_DIR/<GSE>/<GSE>_series_matrix.txt.gz),
converts M-values to betas, drops the CpGs and the samples with too many missing values, fills
the remaining ones with the median of the CpG and saves STANDARDIZED_DIR/<GSE>/methylation.pkl:
{"meta": raw metadata from the header, "CpG": CpGs x samples matrix in float32}.

Usage:
    python standardize_cpg.py                             # all GSE in GSE_LIST
    python standardize_cpg.py GSE197674                   # only the given GSE
    python standardize_cpg.py GSE40279 --out-dir ~/test   # write to another folder
"""
import argparse
import gzip
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from config import GSE_LIST, RAW_DIR, SERIES_MATRIX_NAME, STANDARDIZED_DIR

# --------------------------------------------------------------------------
# CONSTANTS
# --------------------------------------------------------------------------
PICKLE_NAME = "methylation.pkl"

PRESENCE_THRESHOLD = 0.9   # minimum fraction of measured values to keep a CpG or a sample
DTYPE = np.float32         # half the memory of float64; pyaging computes in float32 anyway


# --------------------------------------------------------------------------
# FUNCTIONS
# --------------------------------------------------------------------------
def load_metadata(path: Path) -> pd.DataFrame:
    """Sample metadata from the header of the Series Matrix: one row per sample.

    Each "field: value" cell of the !Sample_characteristics_ch1 lines becomes a column "field".
    """
    meta = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if not line.startswith("!Sample_"):
                continue
            key, *values = line.rstrip("\n").split("\t")
            values = [v.strip('"') for v in values]
            if key == "!Sample_geo_accession":
                meta["ID"] = values
            elif key == "!Sample_title":
                meta["title"] = values
            elif key == "!Sample_source_name_ch1":
                meta["source"] = values
            elif key.startswith("!Sample_characteristics"):
                for i, cell in enumerate(values):
                    if ":" in cell:
                        field, value = cell.split(":", 1)
                        meta.setdefault(field.strip(), [None] * len(values))[i] = value.strip()
    return pd.DataFrame(meta)


def load_series_matrix(path: Path) -> pd.DataFrame:
    """CpGs x samples table of the Series Matrix .gz (the header lines start with '!').

    The values are read directly as DTYPE: reading float64 and converting afterwards would
    still reach the memory peak of float64.
    """
    columns = pd.read_csv(path, sep="\t", comment="!", compression="gzip", nrows=0).columns
    dtypes = {col: DTYPE for col in columns[1:]}     # every column except ID_REF
    return pd.read_csv(path, sep="\t", comment="!", index_col=0,
                       compression="gzip", dtype=dtypes)


def mvalue_to_beta(cpg: pd.DataFrame) -> pd.DataFrame:
    """M-values to betas: beta = 2^M / (1 + 2^M)."""
    m = np.exp2(cpg)
    return m / (1 + m)


def remove_below_threshold(cpg: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Drops the CpGs (rows), then the samples (columns), with a fraction of measured values < threshold."""
    cpg = cpg.loc[cpg.notna().mean(axis=1) >= threshold]
    cpg = cpg.loc[:, cpg.notna().mean(axis=0) >= threshold]
    return cpg


def impute_median(cpg: pd.DataFrame) -> pd.DataFrame:
    """Replaces the missing values with the median of the same CpG over all the samples."""
    values = cpg.to_numpy(dtype=DTYPE, copy=True)
    missing = np.isnan(values)
    rows = missing.any(axis=1)                   # median only for CpGs with missing values
    if rows.any():
        sub = values[rows]
        medians = np.nanmedian(sub, axis=1)
        values[rows] = np.where(missing[rows], medians[:, None], sub)
    return pd.DataFrame(values, index=cpg.index, columns=cpg.columns, copy=False)


def save_atomic(obj, path: Path) -> None:
    """Writes the pickle to a .tmp file and renames it only once it is complete.

    If the job dies while writing (out of memory, timeout, scancel) an incomplete .tmp is left,
    but the previous methylation.pkl is not touched.
    """
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standardize the CpG matrices of the GSE.")
    parser.add_argument("gse", nargs="*", default=GSE_LIST,
                        help="GSE to process (default: all in GSE_LIST)")
    parser.add_argument("--out-dir", type=Path, default=STANDARDIZED_DIR,
                        help="output folder (default: STANDARDIZED_DIR)")
    return parser.parse_args()


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    for gse in args.gse:
        path = RAW_DIR / gse / SERIES_MATRIX_NAME.format(gse=gse)
        cpg = load_series_matrix(path)
        meta = load_metadata(path)

        # M-values if the values leave [0, 1] (betas are never negative)
        if np.nanpercentile(cpg.values, 1) < -0.5:
            cpg = mvalue_to_beta(cpg)

        cpg = remove_below_threshold(cpg, PRESENCE_THRESHOLD)
        cpg = impute_median(cpg)
        meta = meta[meta["ID"].isin(cpg.columns)]       # only the samples kept

        out_path = args.out_dir.expanduser() / gse / PICKLE_NAME
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_atomic({"meta": meta, "CpG": cpg}, out_path)
        print(f"{gse}: {cpg.shape[0]} CpGs x {cpg.shape[1]} samples -> {out_path}", flush=True)


if __name__ == "__main__":
    main()