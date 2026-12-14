#!/usr/bin/env python3
"""Convert the EWAS Data Hub zips (download_ewas.py) into a fast-to-load format, blood samples only.

Input (EWAS_DIR):
    <bundle>_methylation_v1.zip          <bundle>_methylation_v1.txt: tab-separated, CpGs in rows,
                                         samples (GSM ids) in columns, line 2 = one metadata row
                                         (skipped), missing values = "NA"
    sample_<bundle>_methylation_v1.zip   sample information table (space-separated, quoted)

Output (EWAS_BLOOD):
    beta.npy      float16, (N + 1) x 485,505. Rows 0..N-1: one blood sample each, columns = the CpG
                  universe (annotation order), NaN = not measured. Last row: fraction of NA per CpG
                  over the N samples.
    samples.tsv   one row per sample, same order as beta.npy: sample_id, project_id, tissue, age,
                  sex, smoking, disease, sample_type, bundle, na_frac (fraction of NA of the sample
                  over the universe). Metadata are kept raw, as in EWAS Data Hub.
    cpgs.txt      CpG ids, order of the columns of beta.npy

Blood = tissue matching BLOOD_PATTERN (whole blood, leukocytes, PBMC, cord blood, sorted blood
cells, ...). A sample present in several bundles is read from the first bundle of BUNDLES.

Usage:
    python 05_imputation/build_ewas.py
Load:
    from build_ewas import load_ewas
    data, na_cpg = load_ewas()       # data.beta (N x U memmap), data.meta, data.cpgs
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ANNOT_TABLE, EWAS_BLOOD, EWAS_DIR  # noqa: E402

BUNDLES = ["ancestry_category", "blood", "age", "disease"]      # smallest first
BLOOD_PATTERN = ("blood|leukocyte|PBMC|lymphocyte|monocyte|T cell|B cell|neutrophil|granulocyte"
                 "|CD4|CD8")
META_COLS = ["sample_id", "project_id", "tissue", "age", "sex", "smoking", "disease", "sample_type"]
CHUNK_ROWS = 20_000      # CpG rows read at a time
WRITE_ROWS = 256         # sample rows written / scanned at a time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ewas-dir", type=Path, default=EWAS_DIR)
    p.add_argument("--out", type=Path, default=EWAS_BLOOD)
    return p.parse_args()


def read_sample_tables(ewas_dir: Path) -> pd.DataFrame:
    """Sample information of all bundles, one row per sample (first non-missing value per column)."""
    tabs = []
    for b in BUNDLES:
        z = zipfile.ZipFile(ewas_dir / f"sample_{b}_methylation_v1.zip")
        name = [n for n in z.namelist() if n.endswith(".txt")][0]
        t = pd.read_csv(z.open(name), sep=" ", quotechar='"', dtype=str, low_memory=False)
        tabs.append(t[[c for c in META_COLS if c in t.columns]])
    return pd.concat(tabs).groupby("sample_id", sort=False).first().reset_index()


def matrix_header(ewas_dir: Path, b: str) -> list[str]:
    with zipfile.ZipFile(ewas_dir / f"{b}_methylation_v1.zip").open(f"{b}_methylation_v1.txt") as f:
        return f.readline().decode().rstrip("\r\n").split("\t")


def read_bundle(ewas_dir: Path, b: str, samples: list[str], universe: pd.Index) -> np.ndarray:
    """Betas of the given samples of one bundle: (len(samples), len(universe)) float16, NaN = NA."""
    arr = np.full((len(samples), len(universe)), np.nan, dtype=np.float16)
    z = zipfile.ZipFile(ewas_dir / f"{b}_methylation_v1.zip")
    # metadata rows (age, tissue, disease, ...) between the header and the first CpG: their
    # number differs between bundles
    n_meta, names = 0, []
    with z.open(f"{b}_methylation_v1.txt") as f:
        f.readline()
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError(f"{b}: no CpG of the universe found in the matrix")
            first = line.split(b"\t", 1)[0].decode()
            if first in universe:
                break
            names.append(first)
            n_meta += 1
    print(f"    {b}: skipping {n_meta} metadata rows {names}", flush=True)
    reader = pd.read_csv(z.open(f"{b}_methylation_v1.txt"), sep="\t",
                         skiprows=range(1, 1 + n_meta), index_col=0,
                         usecols=["sample_id", *samples], dtype={s: np.float32 for s in samples},
                         na_values=["NA"], chunksize=CHUNK_ROWS)
    t0, n_rows, n_in = time.time(), 0, 0
    for chunk in reader:
        cols = universe.get_indexer(chunk.index)
        keep = cols >= 0                                   # CpGs outside the universe are dropped
        vals = chunk[samples].to_numpy(dtype=np.float32)[keep]
        arr[:, cols[keep]] = vals.T.astype(np.float16)
        n_rows += len(chunk)
        n_in += int(keep.sum())
        print(f"    {b}: {n_rows:,} CpG rows read ({n_in:,} in the universe), "
              f"{time.time() - t0:.0f}s", flush=True)
    return arr


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    universe = pd.Index(pd.read_csv(ANNOT_TABLE, sep="\t", usecols=["probe"])["probe"])
    n_cpg = len(universe)

    meta = read_sample_tables(args.ewas_dir)
    blood = meta["tissue"].fillna("").str.contains(BLOOD_PATTERN, case=False, regex=True)
    meta = meta[blood]
    print(f"{len(meta)} blood samples in the sample tables, tissues:")
    print(meta["tissue"].value_counts().to_string(), flush=True)

    # each sample is read from the first bundle (BUNDLES order) whose matrix contains it
    assigned, parts = set(), []
    for b in BUNDLES:
        header = set(matrix_header(args.ewas_dir, b)[1:])
        sel = [s for s in meta["sample_id"] if s in header and s not in assigned]
        assigned.update(sel)
        parts.append((b, sel))
        print(f"{b}: {len(header)} samples in the matrix, {len(sel)} blood samples taken", flush=True)
    missing = len(meta) - len(assigned)
    if missing:
        print(f"WARNING: {missing} blood samples are in no matrix, dropped", flush=True)

    order = [s for _, sel in parts for s in sel]
    bundle_of = {s: b for b, sel in parts for s in sel}
    meta = meta.set_index("sample_id").loc[order].reset_index()
    meta["bundle"] = meta["sample_id"].map(bundle_of)
    n = len(meta)
    print(f"{n} samples x {n_cpg} CpGs -> {(n + 1) * n_cpg * 2 / 2**30:.1f} GB", flush=True)

    tmp = args.out / "beta.tmp.npy"
    beta = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n + 1, n_cpg))
    na_cpg = np.zeros(n_cpg, dtype=np.int64)
    na_frac = np.zeros(n, dtype=np.float32)
    r0 = 0
    for b, sel in parts:
        if not sel:
            continue
        print(f"reading {b} ({len(sel)} samples)", flush=True)
        arr = read_bundle(args.ewas_dir, b, sel, universe)
        for i in range(0, len(sel), WRITE_ROWS):
            block = arr[i:i + WRITE_ROWS]
            beta[r0 + i:r0 + i + len(block)] = block
            nan = np.isnan(block)
            na_cpg += nan.sum(0)
            na_frac[r0 + i:r0 + i + len(block)] = nan.mean(1)
        r0 += len(sel)
        del arr
    beta[n] = (na_cpg / n).astype(np.float16)
    beta.flush()
    del beta
    tmp.replace(args.out / "beta.npy")

    meta["na_frac"] = na_frac
    meta[META_COLS + ["bundle", "na_frac"]].to_csv(args.out / "samples.tsv", sep="\t", index=False)
    (args.out / "cpgs.txt").write_text("\n".join(universe) + "\n")
    print(f"done: {args.out}  ({n} samples, median NA per sample {np.median(na_frac):.3f}, "
          f"CpGs never measured {(na_cpg == n).sum()})", flush=True)


@dataclass
class EwasData:
    beta: np.ndarray         # N x U float16 memmap, NaN = not measured
    meta: pd.DataFrame       # samples.tsv, row i = beta row i
    cpgs: list[str]          # CpG ids, column j = beta column j


def load_ewas(path: Path = EWAS_BLOOD, mmap: bool = True) -> tuple[EwasData, np.ndarray]:
    """Returns (data, na_cpg): na_cpg = fraction of NA per CpG (the last row of beta.npy)."""
    full = np.load(path / "beta.npy", mmap_mode="r" if mmap else None)
    meta = pd.read_csv(path / "samples.tsv", sep="\t", low_memory=False)
    cpgs = (path / "cpgs.txt").read_text().split()
    return EwasData(full[:-1], meta, cpgs), np.asarray(full[-1], dtype=np.float32)


if __name__ == "__main__":
    main()
